#!/usr/bin/env python
"""Convert audiocraft checkpoints (state_dict.bin, compression_state_dict.bin) to safetensors + JSON, optionally upload.

    python scripts/convert_to_safetensors.py facebook/magnet-small-10secs
    python scripts/convert_to_safetensors.py facebook/magnet-small-10secs facebook/magnet-medium-10secs --upload-to-owner rsxdalv
    python scripts/convert_to_safetensors.py facebook/magnet-small-10secs --upload rsxdalv/magnet-small-10secs-safetensors
    python scripts/convert_to_safetensors.py --src-dir ./some/local/dir --name facebook/magnet-small-10secs

For each source it writes `<out>/<name>-safetensors/` holding `state_dict.safetensors`, `state_dict.json`,
`compression_state_dict.safetensors`, `compression_state_dict.json` and a README.md, then re-reads the written files and checks
every tensor is bit-identical to the original and every non-tensor entry (`xp.cfg`, `version`, ...) is equal. The pickles are
opened with `torch.load(weights_only=True)`; a file that needs full unpickling is refused unless --allow-pickle is given
(only for checkpoints you trust). Nothing is uploaded unless --upload / --upload-to-owner is passed; the token is read from
the HF_TOKEN environment variable only.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Imported by path-free name so this works from a checkout without installing the package or audiocraft.
import importlib.util  # noqa: E402


def _load_format_module():
    path = os.path.join(REPO_ROOT, "tts_webui_extension", "magnet", "safetensors_format.py")
    spec = importlib.util.spec_from_file_location("magnet_safetensors_format", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fmt = _load_format_module()

README_TEMPLATE = """---
license: cc-by-nc-4.0
library_name: audiocraft
base_model: {source}
tags:
- audiocraft
- safetensors
- music-generation
---

# {name} (safetensors)

A lossless safetensors re-export of **[{source}](https://huggingface.co/{source})** by Meta AI (Facebook Research),
made for [tts_webui_extension.magnet](https://github.com/rsxdalv/tts_webui_extension.magnet) so the weights load without pickle.

- **Original model and authors:** [{source}](https://huggingface.co/{source}) by Meta AI / FAIR (Facebook AI Research), part of
  [Audiocraft](https://github.com/facebookresearch/audiocraft). All credit for the model belongs to them.
- **License:** [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/), the same licence as the original weights.
  This repository adds no further restrictions.
- **Adaptation notice:** these files are an ADAPTATION of the original weights: converted from pickle
  (`state_dict.bin` / `compression_state_dict.bin`) to safetensors plus a JSON config; weights not retrained.
  Every tensor was verified byte-for-byte identical to the original after reloading. The training config (`xp.cfg`),
  `version` and `exported` entries are carried unchanged in the `.json` files.
- **Non-commercial use only:** the weights may be used for non-commercial purposes only, with attribution to the original
  authors, as the licence requires.
- **No warranty:** the files are provided "as is", without warranty of any kind, express or implied, and the converter's
  author is not liable for any use of them. See the original model card for intended use and limitations.

## Files

| file | replaces | holds |
| --- | --- | --- |
{rows}

## Loading

`safetensors.torch.load_file("state_dict.safetensors")` gives the `best_state` tensors; the JSON's `entries` are the other
keys of the original checkpoint dict. `tts_webui_extension.magnet` puts them back together
(`safetensors_format.load_checkpoint`) and falls back to the original `.bin` when this repo is not available.

Please cite the original work: *Masked Audio Generation using a Single Non-Autoregressive Transformer*
(Ziv et al., 2024), and see the original model card for intended use and limitations.
"""


def make_readme(source: str, converted: list) -> str:
    rows = []
    for bin_name in converted:
        st, js = fmt.CHECKPOINT_FILES[bin_name]
        what = "compression model (EnCodec) weights" if "compression" in bin_name else "language model weights"
        rows.append(f"| `{st}` + `{js}` | `{bin_name}` | {what} + config |")
    return README_TEMPLATE.format(source=source, name=source.split("/")[-1], rows="\n".join(rows))


def load_pickle(path: str, allow_pickle: bool):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        if not allow_pickle:
            raise SystemExit(
                f"{path} could not be loaded with weights_only=True ({type(e).__name__}: {str(e)[:200]}).\n"
                "It needs full unpickling, which can run arbitrary code. Re-run with --allow-pickle only if you trust the file."
            )
        return torch.load(path, map_location="cpu", weights_only=False)


def fetch_original(source: str, bin_name: str, src_dir):
    """Returns a local path to the original pickle, or None when the source does not have it."""
    if src_dir:
        p = os.path.join(src_dir, bin_name)
        return p if os.path.isfile(p) else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return hf_hub_download(repo_id=source, filename=bin_name)
    except EntryNotFoundError:
        return None


def convert_one(source: str, src_dir, out_root: str, allow_pickle: bool) -> str:
    out_dir = os.path.join(out_root, fmt.safetensors_repo_id(source).split("/")[-1])
    os.makedirs(out_dir, exist_ok=True)
    converted = []
    for bin_name, (st_name, js_name) in fmt.CHECKPOINT_FILES.items():
        path = fetch_original(source, bin_name, src_dir)
        if path is None:
            print(f"[{source}] {bin_name}: not present, skipped")
            continue
        print(f"[{source}] {bin_name}: reading {path}")
        original = load_pickle(path, allow_pickle)
        st_path, js_path = os.path.join(out_dir, st_name), os.path.join(out_dir, js_name)
        fmt.save_checkpoint(original, st_path, js_path, source={"repo": source, "file": bin_name})
        summary = fmt.verify_roundtrip(original, st_path, js_path)
        print(
            f"[{source}] {bin_name}: OK, {summary['tensors']} tensors ({summary['tensor_bytes'] / 1e6:.1f} MB) bit-identical; "
            f"entries {summary['entries']} equal -> {st_name}, {js_name}"
        )
        converted.append(bin_name)
        del original
    if not converted:
        raise SystemExit(f"[{source}] none of {list(fmt.CHECKPOINT_FILES)} found; nothing to convert")
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(make_readme(source, converted))
    print(f"[{source}] wrote {out_dir}")
    return out_dir


def upload(out_dir: str, repo_id: str, private: bool):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("--upload needs the HF_TOKEN environment variable (a write token). It is never read from anywhere else.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=out_dir,
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=["*.safetensors", "*.json", "README.md"],
        commit_message="Add safetensors conversion",
    )
    print(f"uploaded {out_dir} -> https://huggingface.co/{repo_id} ({info})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="*", help="audiocraft Hugging Face repo ids, e.g. facebook/magnet-small-10secs")
    ap.add_argument("--src-dir", help="read state_dict.bin / compression_state_dict.bin from this local directory instead of the Hub")
    ap.add_argument("--name", help="with --src-dir: the original repo id, used for naming and the README")
    ap.add_argument("--out", default="safetensors_out", help="output root directory (default: ./safetensors_out)")
    ap.add_argument("--upload", metavar="HF_REPO_ID", help="upload the (single) converted repo to this Hub repo; needs HF_TOKEN")
    ap.add_argument("--upload-to-owner", metavar="OWNER", help="upload every converted repo to OWNER/<name>-safetensors; needs HF_TOKEN")
    ap.add_argument("--private", action="store_true", help="create the Hub repo as private (default: public)")
    ap.add_argument("--allow-pickle", action="store_true", help="permit full unpickling of a trusted checkpoint (default: weights_only)")
    args = ap.parse_args(argv)

    sources = [args.name] if args.src_dir else args.repos
    if args.src_dir and not args.name:
        ap.error("--src-dir needs --name")
    if not sources or (args.src_dir and args.repos):
        ap.error("give one or more repo ids, or --src-dir with --name")
    if args.upload and (len(sources) != 1 or args.upload_to_owner):
        ap.error("--upload takes exactly one source and excludes --upload-to-owner")
    if (args.upload or args.upload_to_owner) and not os.environ.get("HF_TOKEN"):
        ap.error("uploading needs the HF_TOKEN environment variable (checked before converting anything)")

    for source in sources:
        out_dir = convert_one(source, args.src_dir, args.out, args.allow_pickle)
        if args.upload:
            upload(out_dir, args.upload, args.private)
        elif args.upload_to_owner:
            upload(out_dir, fmt.safetensors_repo_id(source, owner=args.upload_to_owner), args.private)


if __name__ == "__main__":
    main()
