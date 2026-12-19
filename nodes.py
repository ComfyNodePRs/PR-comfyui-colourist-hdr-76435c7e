"""ComfyUI custom node client for 10-bit BT.2020 HDR10 cloud mastering via api.colourist.cloud.

Thin zero-dependency HTTP client using Python's standard library (`urllib`).
All HDR10 colorimetry and encoding execute remotely on Colourist Cloud servers.

Install into ComfyUI:
    mkdir -p ComfyUI/custom_nodes/comfyui_colourist_hdr
    curl -fsSL https://colourist.dev/integrations/comfyui_colourist_hdr.py \
      -o ComfyUI/custom_nodes/comfyui_colourist_hdr/__init__.py
"""

from __future__ import annotations

import json
import mimetypes
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_API_BASE = "https://api.colourist.cloud"
DIRECT_CONVERT_FALLBACK_MAX_BYTES = 10 * 1024 * 1024
RESUMABLE_UPLOAD_THRESHOLD_BYTES = 64 * 1024 * 1024
DEFAULT_RESUMABLE_CHUNK_BYTES = 32 * 1024 * 1024
RESUMABLE_MAX_RETRIES = 4
ALLOWED_PRESETS = ("studio", "radiance")
ALLOWED_ASPECTS = ("original", "9:16", "1:1", "4:5", "16:9")
ALLOWED_DEBAND = ("auto", "strong", "off")
ALLOWED_DELIVERY = ("stream", "mezzanine_100m")
LOCALHOST_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})


def validate_api_base(raw_base: Optional[str]) -> str:
    """Validate that api_base uses HTTPS (or localhost HTTP for local testing) without embedded credentials."""
    candidate = (raw_base or os.environ.get("COLOURIST_API_BASE") or os.environ.get("COLOURIST_BASE_URL") or DEFAULT_API_BASE).strip()
    if not candidate:
        candidate = DEFAULT_API_BASE
    parsed = urllib.parse.urlparse(candidate)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or parsed.username or parsed.password:
        raise ValueError("api_base must be a valid URL without embedded credentials.")
    if scheme == "https":
        return candidate.rstrip("/")
    if scheme == "http" and host in LOCALHOST_HTTP_HOSTS:
        return candidate.rstrip("/")
    raise ValueError("api_base must use https:// (http:// is permitted only for localhost).")


def _resolve_comfy_output_dir() -> pathlib.Path:
    override = os.environ.get("COLOURIST_COMFY_OUTPUT_DIR", "").strip()
    if override:
        out = pathlib.Path(override)
        out.mkdir(parents=True, exist_ok=True)
        return out
    try:
        import folder_paths  # type: ignore[import-not-found]

        out = pathlib.Path(folder_paths.get_output_directory())
        out.mkdir(parents=True, exist_ok=True)
        return out
    except Exception:
        out = pathlib.Path.cwd() / "output"
        out.mkdir(parents=True, exist_ok=True)
        return out


def _make_comfy_progress_bar(total: int = 100) -> Any:
    try:
        from comfy.utils import ProgressBar  # type: ignore[import-not-found]

        return ProgressBar(total)
    except Exception:
        return None


def _update_progress_bar(pbar: Any, current_pct: float, prev_step: int) -> int:
    target = max(prev_step, min(100, int(round(current_pct))))
    delta = target - prev_step
    if pbar is not None and delta > 0:
        try:
            if hasattr(pbar, "update_absolute"):
                pbar.update_absolute(target, 100)
            else:
                pbar.update(delta)
        except Exception:
            pass
    return target


def _images_batch_to_rgb24_bytes(images: Any) -> Tuple[int, int, int, bytes]:
    """Convert a ComfyUI IMAGE batch `[N, H, W, 3]` float32 `0..1` to raw 8-bit RGB24 source bytes for transport."""
    arr: Any = images
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()

    import numpy as np

    np_arr = np.asarray(arr, dtype=np.float32)
    if np_arr.ndim == 3:
        np_arr = np_arr[np.newaxis, ...]
    if np_arr.ndim != 4 or np_arr.shape[-1] < 3:
        raise ValueError(f"Expected ComfyUI IMAGE tensor of shape [N, H, W, 3], got {np_arr.shape}")

    rgb = np.clip(np_arr[..., :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    n_frames, height, width, _ = rgb.shape
    if n_frames <= 0 or height < 2 or width < 2:
        raise ValueError(f"Invalid IMAGE batch dimensions: {rgb.shape}")

    even_h = height & ~1
    even_w = width & ~1
    if even_h != height or even_w != width:
        rgb = rgb[:, :even_h, :even_w, :]
        height, width = even_h, even_w
    return int(n_frames), int(width), int(height), rgb.tobytes()


def encode_images_to_temp_mp4(images: Any, fps: float, dst_mp4: pathlib.Path) -> pathlib.Path:
    """Package a ComfyUI `[N, H, W, 3]` SDR frame batch into an intermediate H.264 MP4 via ffmpeg for upload."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required on PATH to encode ComfyUI IMAGE batches for upload.")

    n_frames, width, height, raw_rgb = _images_batch_to_rgb24_bytes(images)
    safe_fps = max(1.0, min(120.0, float(fps or 24.0)))
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{safe_fps:.4f}",
        "-i",
        "-",
        "-frames:v",
        str(n_frames),
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    proc = subprocess.run(cmd, input=raw_rgb, capture_output=True, check=False)
    if proc.returncode != 0 or not dst_mp4.exists() or dst_mp4.stat().st_size == 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"ffmpeg failed to encode ComfyUI IMAGE batch (rc={proc.returncode}): {err}")
    return dst_mp4


def _encode_multipart(fields: Dict[str, Any], file_path: pathlib.Path, content_type: str) -> Tuple[bytes, str]:
    boundary = f"----ComfyColourist{uuid.uuid4().hex}"
    parts: List[bytes] = []
    for key, val in fields.items():
        if val is None:
            continue
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n'.encode("utf-8"))
    safe_name = file_path.name.replace('"', "_")
    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        err_raw = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(err_raw)
        if isinstance(parsed, dict) and parsed.get("detail"):
            return str(parsed["detail"])
        return err_raw.strip() or str(exc)
    except Exception:
        return str(exc)


def _parse_committed_range_offset(range_header: Optional[str], total_bytes: int) -> Optional[int]:
    if not range_header:
        return None
    match = re.search(r"bytes\s*=\s*\d+\s*-\s*(\d+)", str(range_header), flags=re.IGNORECASE)
    if not match:
        return None
    return max(0, min(total_bytes, int(match.group(1)) + 1))


class ColouristHDR10Master:
    """Upload an SDR clip (up to 250 GB via resumable chunks) or ComfyUI IMAGE batch to Colourist Cloud and download the 10-bit HDR10 MP4."""

    CATEGORY = "video/colourist"
    FUNCTION = "master_hdr10"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("hdr10_mp4_path", "job_telemetry_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "preset": (list(ALLOWED_PRESETS), {"default": "studio"}),
                "dial_shadows": ("INT", {"default": 0, "min": -50, "max": 50, "step": 1}),
                "dial_midtones": ("INT", {"default": 0, "min": -50, "max": 50, "step": 1}),
                "dial_glow": ("INT", {"default": 100, "min": 0, "max": 150, "step": 1}),
                "dial_color": ("INT", {"default": 0, "min": -50, "max": 50, "step": 1}),
                "dial_shield": ("INT", {"default": 75, "min": 0, "max": 100, "step": 1}),
                "aspect": (list(ALLOWED_ASPECTS), {"default": "original"}),
                "deband": (list(ALLOWED_DEBAND), {"default": "auto"}),
                "delivery": (list(ALLOWED_DELIVERY), {"default": "stream"}),
            },
            "optional": {
                "images": ("IMAGE",),
                "video_path": ("STRING", {"default": "", "multiline": False}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "look_token": ("STRING", {"default": "", "multiline": False}),
                "api_base": ("STRING", {"default": DEFAULT_API_BASE, "multiline": False}),
            },
        }

    def __init__(
        self,
        opener: Optional[Callable[..., Any]] = None,
        base_url: Optional[str] = None,
        retry_backoff_sec: float = 0.25,
    ) -> None:
        self._urlopen = opener or urllib.request.urlopen
        self._default_base_url = validate_api_base(base_url) if base_url else None
        self._retry_backoff_sec = max(0.0, float(retry_backoff_sec))

    def _request_json(
        self,
        method: str,
        base_url: str,
        path_or_url: str,
        api_key: str,
        body: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"{base_url}{path_or_url}"
        hdrs = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "comfyui-colourist-hdr/1.2",
        }
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Colourist Cloud API HTTP {exc.code}: {_extract_http_error_detail(exc)}") from exc

    def _send_resumable_put(
        self,
        req: urllib.request.Request,
        timeout: float = 600.0,
    ) -> Tuple[int, Dict[str, str]]:
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                status = int(
                    getattr(resp, "status", None)
                    or (resp.getcode() if hasattr(resp, "getcode") else 200)
                )
                raw_hdrs = getattr(resp, "headers", None)
                hdrs = (
                    {str(k).lower(): str(v) for k, v in raw_hdrs.items()}
                    if (raw_hdrs is not None and hasattr(raw_hdrs, "items"))
                    else {}
                )
                return status, hdrs
        except urllib.error.HTTPError as exc:
            hdrs = (
                {str(k).lower(): str(v) for k, v in exc.headers.items()}
                if (exc.headers is not None and hasattr(exc.headers, "items"))
                else {}
            )
            try:
                exc.close()
            except Exception:
                pass
            if exc.code == 308:
                return 308, hdrs
            raise

    def _put_resumable_file(
        self,
        resumable_url: str,
        src_file: pathlib.Path,
        content_type: str,
        total_bytes: int,
        chunk_size_bytes: int = DEFAULT_RESUMABLE_CHUNK_BYTES,
        max_retries: int = RESUMABLE_MAX_RETRIES,
        pbar: Any = None,
        prog_step: int = 3,
    ) -> int:
        """Stream file from disk in 32 MiB slices with HTTP 308 Range auto-recovery."""
        chunk_bytes = max(256 * 1024, int(chunk_size_bytes or DEFAULT_RESUMABLE_CHUNK_BYTES))
        offset = 0
        max_confirmed_offset = 0
        retries = 0

        with src_file.open("rb") as fh:
            while offset < total_bytes:
                to_read = min(chunk_bytes, total_bytes - offset)
                fh.seek(offset)
                chunk_data = fh.read(to_read)
                if not chunk_data:
                    raise RuntimeError(
                        f"Unexpected EOF at byte {offset}/{total_bytes} while uploading {src_file.name}"
                    )
                end = offset + len(chunk_data)
                req = urllib.request.Request(
                    resumable_url,
                    data=chunk_data,
                    headers={
                        "Content-Type": content_type,
                        "Content-Length": str(len(chunk_data)),
                        "Content-Range": f"bytes {offset}-{end - 1}/{total_bytes}",
                        "User-Agent": "comfyui-colourist-hdr/1.2",
                    },
                    method="PUT",
                )
                try:
                    status, resp_hdrs = self._send_resumable_put(req, timeout=600.0)
                    if 200 <= status < 300:
                        offset = end
                        if offset > max_confirmed_offset:
                            max_confirmed_offset = offset
                            retries = 0
                        prog_step = _update_progress_bar(pbar, 3.0 + 12.0 * (offset / total_bytes), prog_step)
                        if offset >= total_bytes:
                            return prog_step
                        continue
                    if status == 308:
                        acked = _parse_committed_range_offset(resp_hdrs.get("range"), total_bytes)
                        offset = acked if (acked is not None and acked > offset) else end
                        if offset > max_confirmed_offset:
                            max_confirmed_offset = offset
                            retries = 0
                        prog_step = _update_progress_bar(pbar, 3.0 + 12.0 * (offset / total_bytes), prog_step)
                        continue
                    if status not in {408, 429} and status < 500:
                        raise RuntimeError(f"Colourist Cloud resumable upload HTTP {status}")
                    last_err_label = f"HTTP {status}"
                except urllib.error.HTTPError as exc:
                    if exc.code not in {408, 429} and exc.code < 500:
                        raise RuntimeError(
                            f"Colourist Cloud resumable upload HTTP {exc.code}: {_extract_http_error_detail(exc)}"
                        ) from exc
                    last_err_label = f"HTTP {exc.code}"
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_err_label = str(exc)

                while True:
                    if retries >= max_retries:
                        raise RuntimeError(
                            f"Colourist Cloud resumable upload failed after {max_retries} retries ({last_err_label})"
                        )
                    retries += 1
                    if self._retry_backoff_sec > 0:
                        time.sleep(min(2.0, self._retry_backoff_sec * (2 ** (retries - 1))))

                    probe_req = urllib.request.Request(
                        resumable_url,
                        data=b"",
                        headers={
                            "Content-Length": "0",
                            "Content-Range": f"bytes */{total_bytes}",
                            "User-Agent": "comfyui-colourist-hdr/1.2",
                        },
                        method="PUT",
                    )
                    try:
                        p_status, p_hdrs = self._send_resumable_put(probe_req, timeout=600.0)
                    except urllib.error.HTTPError as p_exc:
                        if p_exc.code not in {408, 429} and p_exc.code < 500:
                            raise RuntimeError(
                                f"Colourist Cloud resumable status HTTP {p_exc.code}: {_extract_http_error_detail(p_exc)}"
                            ) from p_exc
                        last_err_label = f"HTTP {p_exc.code}"
                        continue
                    except (urllib.error.URLError, TimeoutError, OSError) as p_exc:
                        last_err_label = str(p_exc)
                        continue

                    if 200 <= p_status < 300:
                        return _update_progress_bar(pbar, 15.0, prog_step)
                    if p_status == 308:
                        committed = _parse_committed_range_offset(p_hdrs.get("range"), total_bytes)
                        offset = committed if committed is not None else 0
                        if offset > max_confirmed_offset:
                            max_confirmed_offset = offset
                            retries = 0
                        prog_step = _update_progress_bar(pbar, 3.0 + 12.0 * (offset / total_bytes), prog_step)
                        break
                    if p_status not in {408, 429} and p_status < 500:
                        raise RuntimeError(f"Colourist Cloud resumable status HTTP {p_status}")
                    last_err_label = f"HTTP {p_status}"
        return prog_step

    def _fallback_direct_convert(
        self,
        base_url: str,
        api_key: str,
        params: Dict[str, Any],
        src_file: pathlib.Path,
        content_type: str,
        out_dir: pathlib.Path,
    ) -> Tuple[pathlib.Path, Dict[str, Any]]:
        mp_body, mp_ct = _encode_multipart(params, src_file, content_type)
        req = urllib.request.Request(
            f"{base_url}/v1/convert",
            data=mp_body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": mp_ct,
                "User-Agent": "comfyui-colourist-hdr/1.2",
            },
            method="POST",
        )
        short_id = uuid.uuid4().hex[:8]
        out_path = out_dir / f"colourist_hdr10_{short_id}.mp4"
        part_path = out_dir / f".{out_path.name}.part"
        resp_headers: Dict[str, str] = {}
        try:
            with self._urlopen(req, timeout=600.0) as resp, part_path.open("wb") as out_fh:
                raw_hdrs = getattr(resp, "headers", None)
                if raw_hdrs is not None and hasattr(raw_hdrs, "items"):
                    resp_headers = {str(k).lower(): str(v) for k, v in raw_hdrs.items()}
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
            if not part_path.exists() or part_path.stat().st_size == 0:
                raise RuntimeError("Direct /v1/convert response from Colourist Cloud was empty.")
            part_path.replace(out_path)
        except urllib.error.HTTPError as exc:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"Colourist Cloud API HTTP {exc.code}: {_extract_http_error_detail(exc)}") from exc
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

        telemetry: Dict[str, Any] = {
            "mode": "direct_convert",
            "preset": params.get("preset"),
            "output_video_path": str(out_path),
            "output_size_bytes": out_path.stat().st_size,
        }
        if "x-sdr2hdr-max-cll" in resp_headers:
            telemetry["max_cll"] = int(float(resp_headers["x-sdr2hdr-max-cll"]))
        if "x-sdr2hdr-max-fall" in resp_headers:
            telemetry["max_fall"] = int(float(resp_headers["x-sdr2hdr-max-fall"]))
        if "x-sdr2hdr-credits-used" in resp_headers:
            telemetry["credits_used"] = int(float(resp_headers["x-sdr2hdr-credits-used"]))
        if "x-sdr2hdr-credits-remaining" in resp_headers:
            telemetry["credits_remaining"] = int(float(resp_headers["x-sdr2hdr-credits-remaining"]))
        return out_path, telemetry

    def master_hdr10(
        self,
        preset: str = "studio",
        dial_shadows: int = 0,
        dial_midtones: int = 0,
        dial_glow: int = 100,
        dial_color: int = 0,
        dial_shield: int = 75,
        aspect: str = "original",
        deband: str = "auto",
        delivery: str = "stream",
        images: Any = None,
        video_path: str = "",
        fps: float = 24.0,
        api_key: str = "",
        look_token: str = "",
        api_base: str = DEFAULT_API_BASE,
        poll_interval_sec: float = 0.8,
    ) -> Tuple[str, str]:
        resolved_base = (
            self._default_base_url
            if (self._default_base_url and (not api_base or api_base == DEFAULT_API_BASE))
            else validate_api_base(api_base)
        )
        resolved_key = (api_key or os.environ.get("COLOURIST_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError(
                "Missing Colourist Cloud API key. Provide `sdr2hdr_key_...` in api_key or set COLOURIST_API_KEY."
            )

        preset_clean = str(preset or "studio").strip().lower()
        if preset_clean not in ALLOWED_PRESETS:
            raise ValueError(f"Unsupported preset '{preset}'. Allowed: {list(ALLOWED_PRESETS)}")
        aspect_clean = str(aspect or "original").strip().lower()
        if aspect_clean not in ALLOWED_ASPECTS:
            raise ValueError(f"Unsupported aspect '{aspect}'. Allowed: {list(ALLOWED_ASPECTS)}")
        deband_clean = str(deband or "auto").strip().lower()
        if deband_clean not in ALLOWED_DEBAND:
            raise ValueError(f"Unsupported deband '{deband}'. Allowed: {list(ALLOWED_DEBAND)}")
        delivery_clean = str(delivery or "stream").strip().lower()
        if delivery_clean not in ALLOWED_DELIVERY:
            raise ValueError(f"Unsupported delivery '{delivery}'. Allowed: {list(ALLOWED_DELIVERY)}")

        clean_video_path = (video_path or "").strip()
        if not clean_video_path and images is None:
            raise ValueError("Provide either `video_path` or connect an `IMAGE` tensor batch to ColouristHDR10Master.")

        temp_dir: Optional[pathlib.Path] = None
        try:
            if clean_video_path:
                src_file = pathlib.Path(clean_video_path)
                if not src_file.is_file():
                    raise FileNotFoundError(f"Input video_path not found: {src_file}")
            else:
                temp_dir = pathlib.Path(tempfile.mkdtemp(prefix="comfy_colourist_"))
                src_file = encode_images_to_temp_mp4(images, fps=fps, dst_mp4=temp_dir / "comfy_batch_sdr.mp4")

            size_bytes = src_file.stat().st_size
            if size_bytes <= 0:
                raise ValueError(f"Input video file is empty: {src_file}")
            guessed_ct, _ = mimetypes.guess_type(str(src_file))
            content_type = (
                "video/mp4"
                if src_file.suffix.lower() in {".mp4", ".m4v"}
                else (guessed_ct or "application/octet-stream")
            )

            params: Dict[str, Any] = {
                "preset": preset_clean,
                "codec": "hevc",
                "transfer": "pq",
                "container": "mp4",
                "dial_shadows": int(round(float(dial_shadows))),
                "dial_midtones": int(round(float(dial_midtones))),
                "dial_glow": int(round(float(dial_glow))),
                "dial_color": int(round(float(dial_color))),
                "dial_shield": int(round(float(dial_shield))),
                "aspect": aspect_clean,
                "deband": deband_clean,
            }
            if delivery_clean == "mezzanine_100m":
                params["bitrate_mbps"] = 100.0
            clean_token = (look_token or "").strip()
            if clean_token:
                params["recipe"] = clean_token

            out_dir = _resolve_comfy_output_dir()
            pbar = _make_comfy_progress_bar(100)
            prog_step = _update_progress_bar(pbar, 3.0, 0)

            use_resumable = size_bytes >= RESUMABLE_UPLOAD_THRESHOLD_BYTES
            presign: Optional[Dict[str, Any]] = None
            try:
                presign = self._request_json(
                    "POST",
                    resolved_base,
                    "/v1/uploads/presign",
                    api_key=resolved_key,
                    body=json.dumps(
                        {
                            "filename": src_file.name,
                            "size_bytes": size_bytes,
                            "content_type": content_type,
                            "resumable": use_resumable,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
            except RuntimeError as presign_err:
                if "HTTP 401" in str(presign_err) or "HTTP 402" in str(presign_err) or "HTTP 403" in str(presign_err):
                    raise
                if size_bytes < DIRECT_CONVERT_FALLBACK_MAX_BYTES:
                    out_path, telemetry = self._fallback_direct_convert(
                        base_url=resolved_base,
                        api_key=resolved_key,
                        params=params,
                        src_file=src_file,
                        content_type=content_type,
                        out_dir=out_dir,
                    )
                    _update_progress_bar(pbar, 100.0, prog_step)
                    return (str(out_path), json.dumps(telemetry))
                raise

            if (
                presign
                and presign.get("mode") == "gcs"
                and presign.get("object_name")
                and (presign.get("upload_url") or presign.get("resumable_upload_url"))
            ):
                put_ct = str(presign.get("content_type") or content_type)
                resumable_url = str(presign.get("resumable_upload_url") or "").strip()
                if use_resumable and resumable_url:
                    prog_step = self._put_resumable_file(
                        resumable_url=resumable_url,
                        src_file=src_file,
                        content_type=put_ct,
                        total_bytes=size_bytes,
                        chunk_size_bytes=int(presign.get("chunk_size_bytes") or DEFAULT_RESUMABLE_CHUNK_BYTES),
                        pbar=pbar,
                        prog_step=prog_step,
                    )
                else:
                    with src_file.open("rb") as fh:
                        put_req = urllib.request.Request(
                            str(presign["upload_url"]),
                            data=fh,
                            headers={
                                "Content-Type": put_ct,
                                "Content-Length": str(size_bytes),
                                "User-Agent": "comfyui-colourist-hdr/1.2",
                            },
                            method="PUT",
                        )
                        with self._urlopen(put_req, timeout=600.0):
                            pass
                prog_step = _update_progress_bar(pbar, 15.0, prog_step)
                job_payload = dict(params)
                job_payload["gcs_object"] = presign["object_name"]
                created = self._request_json(
                    "POST",
                    resolved_base,
                    "/v1/jobs",
                    api_key=resolved_key,
                    body=json.dumps(job_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
            else:
                try:
                    mp_body, mp_ct = _encode_multipart(params, src_file, content_type)
                    created = self._request_json(
                        "POST",
                        resolved_base,
                        "/v1/jobs",
                        api_key=resolved_key,
                        body=mp_body,
                        headers={"Content-Type": mp_ct},
                        timeout=600.0,
                    )
                    prog_step = _update_progress_bar(pbar, 15.0, prog_step)
                except RuntimeError as jobs_err:
                    if "HTTP 401" in str(jobs_err) or "HTTP 402" in str(jobs_err) or "HTTP 403" in str(jobs_err):
                        raise
                    if size_bytes < DIRECT_CONVERT_FALLBACK_MAX_BYTES:
                        out_path, telemetry = self._fallback_direct_convert(
                            base_url=resolved_base,
                            api_key=resolved_key,
                            params=params,
                            src_file=src_file,
                            content_type=content_type,
                            out_dir=out_dir,
                        )
                        _update_progress_bar(pbar, 100.0, prog_step)
                        return (str(out_path), json.dumps(telemetry))
                    raise

            job_id = str(created.get("job_id") or "").strip()
            if not job_id:
                raise RuntimeError(f"Missing job_id from Colourist Cloud API: {created}")

            deadline = time.monotonic() + 43200.0
            final_status: Dict[str, Any] = {}
            while True:
                st_data = self._request_json("GET", resolved_base, f"/v1/jobs/{job_id}", api_key=resolved_key)
                job_pct = float(st_data.get("percent") or 0.0)
                prog_step = _update_progress_bar(pbar, 15.0 + 0.80 * job_pct, prog_step)
                state = str(st_data.get("status") or "").lower()
                if state == "completed":
                    final_status = st_data
                    break
                if state == "failed":
                    raise RuntimeError(f"Colourist HDR10 job failed: {st_data.get('error') or 'unknown error'}")
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Colourist HDR10 job {job_id} timed out.")
                time.sleep(max(0.05, float(poll_interval_sec)))

            out_path = out_dir / f"colourist_hdr10_{job_id[:8]}.mp4"
            part_path = out_dir / f".{out_path.name}.part"

            dl_target = str(
                final_status.get("download_url")
                or final_status.get("download_path")
                or f"/v1/jobs/{job_id}/download"
            )
            full_dl = dl_target if dl_target.startswith(("http://", "https://")) else f"{resolved_base}{dl_target}"
            dl_headers = {"User-Agent": "comfyui-colourist-hdr/1.2"}
            if full_dl.startswith(resolved_base):
                dl_headers["Authorization"] = f"Bearer {resolved_key}"

            try:
                dl_req = urllib.request.Request(full_dl, headers=dl_headers, method="GET")
                with self._urlopen(dl_req, timeout=600.0) as resp, part_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                if not part_path.exists() or part_path.stat().st_size == 0:
                    raise RuntimeError("Downloaded HDR10 MP4 from Colourist Cloud was empty.")
                part_path.replace(out_path)
            except Exception:
                part_path.unlink(missing_ok=True)
                raise

            _update_progress_bar(pbar, 100.0, prog_step)

            telemetry = dict(final_status.get("result") or {})
            telemetry["job_id"] = job_id
            telemetry["preset"] = preset_clean
            telemetry["delivery"] = delivery_clean
            telemetry["hdr10_mp4_path"] = str(out_path)
            return (str(out_path), json.dumps(telemetry))
        finally:
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    execute = master_hdr10


NODE_CLASS_MAPPINGS = {
    "ColouristHDR10Master": ColouristHDR10Master,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ColouristHDR10Master": "Colourist Cloud 10-Bit HDR10 Master",
}

__all__ = [
    "ColouristHDR10Master",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
