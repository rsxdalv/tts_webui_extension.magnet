import gradio as gr
from .magnet_tab import magnet_tab


def ui():
    magnet_tab()


def extension__tts_generation_webui():
    ui()

    return {
        "package_name": "tts_webui_extension.magnet",
        "name": "MAGNeT",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.magnet@main",
        "description": "MAGNeT generates music and sound from text with Facebook's Audiocraft non-autoregressive models",
        "extension_type": "interface",
        "extension_class": "audio-music-generation",
        "author": "Facebook",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/facebookresearch/audiocraft",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.magnet",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    if "demo" in locals():
        demo.close()  # type: ignore
    with gr.Blocks() as demo:
        ui()

    demo.launch(
        server_port=7771,
    )
