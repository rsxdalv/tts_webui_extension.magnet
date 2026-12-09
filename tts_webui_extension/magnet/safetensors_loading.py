"""Prefer safetensors checkpoints over audiocraft's pickled `.bin` files, without forking audiocraft.

audiocraft ends every model load in `loaders.load_lm_model_ckpt` / `loaders.load_compression_model_ckpt`, which
`torch.load` a pickle. `install_safetensors_loading()` wraps those two functions. For a Hugging Face id such as
`facebook/magnet-small-10secs` the wrapper first looks for `rsxdalv/magnet-small-10secs-safetensors` (see
`safetensors_format` for the naming constants) and rebuilds the exact dict audiocraft expects from it. Whenever
that repo is missing, unreachable or unreadable, it calls the original function, so behaviour is then unchanged.

Local files, local directories, `https://` URLs and offline use all keep working:
 - a local file or an URL goes straight to audiocraft;
 - a local directory uses `<dir>/state_dict.safetensors` + `.json` when both are present, else audiocraft;
 - with `HF_HUB_OFFLINE=1`, or no network, a previously cached safetensors repo is still used, and anything not cached falls back;
 - `TTS_WEBUI_MAGNET_PICKLE_ONLY=1` turns the preference off.
"""

import os
import re
from typing import Callable, Optional, Set

from .safetensors_format import CHECKPOINT_FILES, load_checkpoint, safetensors_repo_id

DISABLE_ENV_VAR = "TTS_WEBUI_MAGNET_PICKLE_ONLY"

_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_unavailable: Set[str] = set()  # repo ids that failed once in this process; not asked again


def _download(repo_id: str, filename: str, cache_dir: Optional[str]) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir, library_name="tts_webui_extension.magnet")


def _load_from_hub(repo_id: str, bin_name: str, cache_dir: Optional[str]):
    st_name, json_name = CHECKPOINT_FILES[bin_name]
    st_path = _download(repo_id, st_name, cache_dir)
    json_path = _download(repo_id, json_name, cache_dir)
    return load_checkpoint(st_path, json_path)


def make_safetensors_preferring(original: Callable, bin_name: str) -> Callable:
    """Wraps an audiocraft `*_ckpt(file_or_url_or_id, cache_dir=None)` loader that reads `bin_name`."""
    st_name, json_name = CHECKPOINT_FILES[bin_name]

    def load_ckpt(file_or_url_or_id, cache_dir: Optional[str] = None):
        if os.environ.get(DISABLE_ENV_VAR):
            return original(file_or_url_or_id, cache_dir=cache_dir)
        where = str(file_or_url_or_id)

        if os.path.isfile(where) or where.startswith("https://"):
            return original(file_or_url_or_id, cache_dir=cache_dir)

        if os.path.isdir(where):
            st_path, json_path = os.path.join(where, st_name), os.path.join(where, json_name)
            if os.path.isfile(st_path) and os.path.isfile(json_path):
                try:
                    return load_checkpoint(st_path, json_path)
                except Exception as e:  # noqa: BLE001 - any failure means "use the original"
                    print(f"NOTICE: could not read {st_path} ({e}); using {bin_name}.")
            return original(file_or_url_or_id, cache_dir=cache_dir)

        repo_id = where
        if _REPO_ID.match(repo_id) and repo_id not in _unavailable:
            st_repo = safetensors_repo_id(repo_id)
            try:
                pkg = _load_from_hub(st_repo, bin_name, cache_dir or os.environ.get("AUDIOCRAFT_CACHE_DIR"))
                print(f"Loaded {bin_name} of {repo_id} from {st_repo} (safetensors).")
                return pkg
            except Exception as e:  # noqa: BLE001 - missing repo, no network, damaged file: all mean "use the original"
                _unavailable.add(repo_id)
                print(f"NOTICE: no usable safetensors for {repo_id} ({type(e).__name__}); falling back to {bin_name}.")
        return original(file_or_url_or_id, cache_dir=cache_dir)

    load_ckpt._tts_webui_safetensors = True  # type: ignore[attr-defined]
    return load_ckpt


def install_safetensors_loading() -> bool:
    """Patches audiocraft's loaders in place (once). Returns True when the patch is active."""
    from audiocraft.models import loaders

    for fn_name, bin_name in (
        ("load_lm_model_ckpt", "state_dict.bin"),
        ("load_compression_model_ckpt", "compression_state_dict.bin"),
    ):
        fn = getattr(loaders, fn_name)
        if not getattr(fn, "_tts_webui_safetensors", False):
            setattr(loaders, fn_name, make_safetensors_preferring(fn, bin_name))
    return True
