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
