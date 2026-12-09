# MAGNeT extension for TTS WebUI

License - the source code within this repository is licensed under the MIT license.

MAGNeT generates music and sound from text with Facebook's Audiocraft non-autoregressive models. It was split out of [tts_webui_extension.audiocraft](https://github.com/rsxdalv/tts_webui_extension.audiocraft), so MAGNeT runs in its own process and has its own page. The models are Facebook's [Audiocraft](https://github.com/facebookresearch/audiocraft) (https://github.com/facebookresearch/audiocraft/blob/main/docs/MAGNET.md).

## Features

- Generate music and audio from text descriptions
- Several model sizes and durations
- Configurable decoding steps for each stage

## Pages

- The Gradio tab (`magnet_tab.py`, API name `/magnet`).
- A React page in the page format, shipped as package data in `tts_webui_extension/magnet/ui/` (the source is `ui-src/page.tsx`), shown as the engine page's Bundled view.

## Safetensors weights

Audiocraft's checkpoints (`state_dict.bin`, `compression_state_dict.bin`) are pickles. The extension prefers a safetensors copy: for `facebook/magnet-small-10secs` it first tries `rsxdalv/magnet-small-10secs-safetensors` and rebuilds the exact checkpoint dict audiocraft expects from it, with no pickle involved. If that repo does not exist, is unreachable or is damaged, the original `.bin` is loaded as before. Local files and directories, URLs and offline use are unchanged (a local directory holding `state_dict.safetensors` + `state_dict.json` is preferred). Set `TTS_WEBUI_MAGNET_PICKLE_ONLY=1` to skip the preference. The repo naming lives in `tts_webui_extension/magnet/safetensors_format.py`.

Converting any audiocraft repo (needs `torch`, `safetensors`, `huggingface_hub`):

```bash
python scripts/convert_to_safetensors.py facebook/magnet-small-10secs
```

This writes `safetensors_out/magnet-small-10secs-safetensors/` and verifies every tensor is bit-identical after reloading. Add `--upload rsxdalv/magnet-small-10secs-safetensors` (or `--upload-to-owner rsxdalv` for several repos) with `HF_TOKEN` set to publish; the generated README carries the CC-BY-NC-4.0 licence and attribution. Tests: `pytest tests`.
