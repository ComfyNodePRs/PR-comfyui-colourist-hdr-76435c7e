# Colourist Cloud — 10-Bit HDR10 Master for ComfyUI (`comfyui-colourist-hdr`)

Upgrade 8-bit SDR generative video clips and ComfyUI `IMAGE` frame batches into standards-compliant **10-bit BT.2020 HDR10 (`hvc1` ST.2084 PQ)** `.mp4` masters via [Colourist Cloud](https://colourist.cloud) (`1¢/s` up to 1080p, `4¢/s` at 4K).

## Features

- **Dual Input Modes:** Pass an existing `video_path` (`STRING`) **or** connect a ComfyUI `IMAGE` (`[N, H, W, 3]` float32 `0..1`) tensor batch + `fps` directly into `ColouristHDR10Master`.
- **Two Mastering Profiles (`preset`):**
  - **`studio` (default):** Faithful SDR-to-HDR10 reconstruction that matches human studio grades without re-coloring footage or lifting dark night scenes.
  - **`radiance`:** Bright-display and generative video grade with open midtone visibility and full specular highlight pop.
- **5 Primary Grade Controls:** `dial_shadows` (`-50..50`), `dial_midtones` (`-50..50`), `dial_glow` (`0..150`, neutral `100`), `dial_color` (`-50..50`), and `dial_shield` (`0..100`, neutral `75` skin-tone & caption protection).
- **Framing, Debanding & 250 GB Resumable Uploads:** Single-pass `aspect` crop (`original`, `9:16`, `1:1`, `4:5`, `16:9`), 8-bit gradient `deband` (`auto`, `strong`, `off`), `delivery` (`stream` or `mezzanine_100m` 100 Mbps editing master at zero surcharge), optional `look_token` (`sdr2hdr_look_v1_...`), and automatic `32 MiB` resumable uploads up to `250 GB` / `12 hours` per file.

## Installation

Install from **ComfyUI Manager** (*Search: `Colourist Cloud`*), or clone into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/t0sborn/comfyui-colourist-hdr.git
```

## Authentication & Pricing

Get an instant API key (`sdr2hdr_key_...`) with a prepaid **$20 Credit Block** (`2,000` non-expiring credits = `2,000s` of 1080p at `1¢/s` or `500s` of 4K at `4¢/s`) at [colourist.cloud](https://colourist.cloud) or [colourist.dev](https://colourist.dev).

Set `COLOURIST_API_KEY="sdr2hdr_key_..."` in your environment or paste it into the node's `api_key` input.

## Node Outputs

1. **`hdr10_mp4_path` (`STRING`):** Local file path to the downloaded 10-bit `hvc1` BT.2020 HDR10 `.mp4` inside ComfyUI's `output/` directory.
2. **`job_telemetry_json` (`STRING`):** JSON telemetry with `job_id`, `preset`, `delivery`, `max_cll`, `max_fall`, `credits_used`, and `credits_remaining`.
