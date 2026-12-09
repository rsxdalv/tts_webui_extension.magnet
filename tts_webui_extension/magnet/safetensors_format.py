"""On-disk safetensors layout for audiocraft checkpoints, and every constant that names it.

An audiocraft checkpoint (`state_dict.bin`, `compression_state_dict.bin`) is a pickled dict::

    {"best_state": {name: tensor, ...}, "xp.cfg": "<yaml text>", "version": "...", "exported": True}

It is stored here without pickle as two files next to each other::

    state_dict.safetensors   the tensors of "best_state", bit for bit
    state_dict.json          every other top-level entry ("xp.cfg", "version", ...), under "entries"

`load_checkpoint` puts the dict back together, so audiocraft cannot tell it from the original.
This module needs only torch and safetensors, so the conversion script can use it without audiocraft.
"""

import json
import os
from typing import Any, Dict, Optional

# ---- Constants: the one place that decides where the converted weights live and what they are called. ----

SAFETENSORS_OWNER = "rsxdalv"  # Hugging Face account that hosts the converted repos
SAFETENSORS_REPO_SUFFIX = "-safetensors"  # facebook/magnet-small-10secs -> rsxdalv/magnet-small-10secs-safetensors

# audiocraft's pickle file name -> (safetensors file, JSON file) that replace it
CHECKPOINT_FILES = {
    "state_dict.bin": ("state_dict.safetensors", "state_dict.json"),
    "compression_state_dict.bin": ("compression_state_dict.safetensors", "compression_state_dict.json"),
}

STATE_KEY = "best_state"  # the checkpoint entry that holds the tensors
FORMAT_NAME = "audiocraft-safetensors"
FORMAT_VERSION = 1


def safetensors_repo_id(original_repo_id: str, owner: str = SAFETENSORS_OWNER) -> str:
    """`facebook/magnet-small-10secs` -> `rsxdalv/magnet-small-10secs-safetensors`."""
    return f"{owner}/{original_repo_id.split('/')[-1]}{SAFETENSORS_REPO_SUFFIX}"


# ---- Splitting a checkpoint into tensors and JSON-able entries ----


def _strict_equal(a: Any, b: Any) -> bool:
    """Equality that also demands equal types, so a tuple or a bool-vs-int mix-up cannot pass as a JSON round trip."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def split_checkpoint(pkg: Dict[str, Any]):
    """Returns `(tensors, entries)`. Raises ValueError when the checkpoint holds anything that would not survive."""
    import torch

    if not isinstance(pkg, dict):
        raise ValueError(f"expected a dict checkpoint, got {type(pkg).__name__}")

    tensors: Dict[str, "torch.Tensor"] = {}
    state = pkg.get(STATE_KEY)
    if state is not None:
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError(f"'{STATE_KEY}' is not a flat dict of tensors")
        # clone: safetensors refuses tensors that share memory, and the copy is what gets compared later
        tensors = {k: v.detach().contiguous().clone() for k, v in state.items()}

    entries = {k: v for k, v in pkg.items() if k != STATE_KEY}
    try:
        round_trip = json.loads(json.dumps(entries))
    except TypeError as e:
        raise ValueError(f"checkpoint entries are not JSON-serialisable ({e}); refusing a lossy conversion") from e
    if not _strict_equal(entries, round_trip):
        raise ValueError("checkpoint entries do not survive a JSON round trip unchanged; refusing a lossy conversion")
    return tensors, entries


# ---- Writing ----


def save_checkpoint(pkg: Dict[str, Any], safetensors_path: str, json_path: str, source: Optional[dict] = None):
    from safetensors.torch import save_file

    tensors, entries = split_checkpoint(pkg)
    os.makedirs(os.path.dirname(os.path.abspath(safetensors_path)), exist_ok=True)
    save_file(tensors, safetensors_path, metadata={"format": "pt", "audiocraft_format": f"{FORMAT_NAME}/{FORMAT_VERSION}"})
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "format": FORMAT_NAME,
                "format_version": FORMAT_VERSION,
                "has_state": bool(tensors) or STATE_KEY in pkg,
                "source": source or {},
                "entries": entries,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
        f.write("\n")


# ---- Reading (no pickle anywhere) ----


def load_checkpoint(safetensors_path: str, json_path: str, device: str = "cpu") -> Dict[str, Any]:
    """Rebuilds the dict that `torch.load` of the original file returned. Raises ValueError on a file it does not understand."""
    from safetensors.torch import load_file

    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise ValueError(f"{json_path} is not an {FORMAT_NAME} file")
    if doc.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{json_path}: unsupported format_version {doc.get('format_version')!r}")
    entries = doc.get("entries")
    if not isinstance(entries, dict):
        raise ValueError(f"{json_path}: 'entries' is missing")

    pkg = dict(entries)
    if doc.get("has_state"):
        pkg[STATE_KEY] = load_file(safetensors_path, device=device)
    return pkg


# ---- Verification ----


def _raw_bytes(t):
    import torch

    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def verify_roundtrip(original: Dict[str, Any], safetensors_path: str, json_path: str) -> dict:
    """Reloads the files from disk and compares them with `original`. Tensors are compared as raw bytes (NaNs and -0.0 included).

    Returns a summary; raises AssertionError on the first difference.
    """
    import torch

    reloaded = load_checkpoint(safetensors_path, json_path)
    assert reloaded.keys() == original.keys(), f"top-level keys differ: {sorted(reloaded)} vs {sorted(original)}"

    n_tensors = n_bytes = 0
    if STATE_KEY in original:
        a, b = original[STATE_KEY], reloaded[STATE_KEY]
        assert a.keys() == b.keys(), "tensor names differ"
        for name in a:
            x, y = a[name], b[name]
            assert x.dtype == y.dtype, f"{name}: dtype {x.dtype} vs {y.dtype}"
            assert x.shape == y.shape, f"{name}: shape {tuple(x.shape)} vs {tuple(y.shape)}"
            assert torch.equal(_raw_bytes(x), _raw_bytes(y)), f"{name}: bytes differ"
            n_tensors += 1
            n_bytes += x.numel() * x.element_size()

    for k in original:
        if k != STATE_KEY:
            assert _strict_equal(original[k], reloaded[k]), f"entry {k!r} differs"
    return {"tensors": n_tensors, "tensor_bytes": n_bytes, "entries": [k for k in original if k != STATE_KEY]}
