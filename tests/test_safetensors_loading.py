"""Tests for the safetensors format and the prefer-safetensors-else-pickle loader. Synthetic checkpoints only: no audiocraft, no network."""

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tts_webui_extension.magnet import safetensors_format as fmt  # noqa: E402
from tts_webui_extension.magnet import safetensors_loading as sl  # noqa: E402

BIN = "state_dict.bin"


def make_pkg():
    g = torch.Generator().manual_seed(0)
    shared = torch.randn(4, 3, generator=g)
    return {
        "best_state": {
            "a.weight": torch.randn(5, 7, generator=g).half(),
            "b.weight": torch.randn(2, generator=g),
            "scalar": torch.tensor(3.5),
            "nan_and_negzero": torch.tensor([float("nan"), -0.0, float("inf")]),
            "view_a": shared,  # shares memory with view_b: safetensors alone would refuse this
            "view_b": shared[:2],
            "ints": torch.arange(6, dtype=torch.int64),
        },
        "xp.cfg": "device: cuda\nlr: 0.001\nnested:\n  list: [1, 2]\n",
        "version": "1.2.0a2",
        "exported": True,
    }


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    sl._unavailable.clear()
    monkeypatch.delenv(sl.DISABLE_ENV_VAR, raising=False)
    yield
    sl._unavailable.clear()


def write(pkg, directory, bin_name=BIN):
    st, js = fmt.CHECKPOINT_FILES[bin_name]
    fmt.save_checkpoint(pkg, str(directory / st), str(directory / js))
    return str(directory / st), str(directory / js)


# ---- format ----


def test_repo_id_naming():
    assert fmt.safetensors_repo_id("facebook/magnet-small-10secs") == "rsxdalv/magnet-small-10secs-safetensors"
    assert fmt.safetensors_repo_id("facebook/audio-magnet-medium") == "rsxdalv/audio-magnet-medium-safetensors"


def test_roundtrip_is_bit_identical(tmp_path):
    pkg = make_pkg()
    st, js = write(pkg, tmp_path)
    summary = fmt.verify_roundtrip(pkg, st, js)
    assert summary["tensors"] == len(pkg["best_state"])
    again = fmt.load_checkpoint(st, js)
    assert set(again) == set(pkg)
    assert again["xp.cfg"] == pkg["xp.cfg"] and again["exported"] is True


def test_verify_detects_a_changed_tensor(tmp_path):
    pkg = make_pkg()
    st, js = write(pkg, tmp_path)
    pkg["best_state"]["b.weight"] = pkg["best_state"]["b.weight"] + 1e-7
    with pytest.raises(AssertionError):
        fmt.verify_roundtrip(pkg, st, js)


def test_lossy_entries_are_refused():
    with pytest.raises(ValueError):
        fmt.split_checkpoint({"best_state": {}, "cfg": (1, 2)})  # a tuple would come back as a list
    with pytest.raises(ValueError):
        fmt.split_checkpoint({"best_state": {}, "cfg": object()})
    with pytest.raises(ValueError):
        fmt.split_checkpoint({"best_state": {"x": {"nested": torch.zeros(1)}}})


def test_loader_rejects_foreign_json(tmp_path):
    st, js = write(make_pkg(), tmp_path)
    open(js, "w").write('{"hello": 1}')
    with pytest.raises(ValueError):
        fmt.load_checkpoint(st, js)


# ---- loader preference and fallback ----


class Fake:
    """Stands in for audiocraft's original loader and for the Hub."""

    def __init__(self, hub_dir=None, hub_error=None):
        self.original_calls = []
        self.downloads = []
        self.hub_dir, self.hub_error = hub_dir, hub_error

    def original(self, file_or_url_or_id, cache_dir=None):
        self.original_calls.append((str(file_or_url_or_id), cache_dir))
        return {"from": "original"}

    def download(self, repo_id, filename, cache_dir):
        self.downloads.append((repo_id, filename, cache_dir))
        if self.hub_error:
            raise self.hub_error
        return os.path.join(self.hub_dir, filename)


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(sl, "_download", f.download)
    return f


def wrapped(fake):
    return sl.make_safetensors_preferring(fake.original, BIN)


def test_hub_id_prefers_safetensors(tmp_path, fake):
    pkg = make_pkg()
    write(pkg, tmp_path)
    fake.hub_dir = str(tmp_path)
    out = wrapped(fake)("facebook/magnet-small-10secs", cache_dir="/cache")
    assert fake.original_calls == []
    assert {d[0] for d in fake.downloads} == {"rsxdalv/magnet-small-10secs-safetensors"}
    assert {d[2] for d in fake.downloads} == {"/cache"}
    assert set(out) == set(pkg)
    fmt.verify_roundtrip(pkg, *[str(tmp_path / n) for n in fmt.CHECKPOINT_FILES[BIN]])


@pytest.mark.parametrize("error", [ConnectionError("offline"), FileNotFoundError("404"), RuntimeError("repo missing")])
def test_missing_or_unreachable_repo_falls_back(fake, error):
    fake.hub_error = error
    w = wrapped(fake)
    assert w("facebook/magnet-small-10secs") == {"from": "original"}
    assert w("facebook/magnet-small-10secs") == {"from": "original"}
    assert len(fake.original_calls) == 2
    assert len(fake.downloads) == 1, "a failed repo is not asked again in the same process"


def test_damaged_safetensors_repo_falls_back(tmp_path, fake):
    st, js = write(make_pkg(), tmp_path)
    open(st, "wb").write(b"not a safetensors file")
    fake.hub_dir = str(tmp_path)
    assert wrapped(fake)("facebook/x") == {"from": "original"}


def test_local_file_and_url_go_straight_to_original(tmp_path, fake):
    f = tmp_path / "state_dict.bin"
    f.write_bytes(b"x")
    w = wrapped(fake)
    assert w(str(f)) == {"from": "original"}
    assert w("https://example.com/state_dict.bin") == {"from": "original"}
    assert fake.downloads == []


def test_local_dir_uses_safetensors_when_present_else_original(tmp_path, fake):
    empty = tmp_path / "empty"
    empty.mkdir()
    w = wrapped(fake)
    assert w(str(empty)) == {"from": "original"}
    full = tmp_path / "full"
    full.mkdir()
    pkg = make_pkg()
    write(pkg, full)
    assert set(w(str(full))) == set(pkg)
    assert fake.downloads == [], "a local directory never touches the network"


def test_kill_switch(fake):
    os.environ[sl.DISABLE_ENV_VAR] = "1"
    try:
        assert wrapped(fake)("facebook/magnet-small-10secs") == {"from": "original"}
    finally:
        del os.environ[sl.DISABLE_ENV_VAR]
    assert fake.downloads == []


def test_install_patches_audiocraft_loaders_once(monkeypatch):
    loaders = types.ModuleType("audiocraft.models.loaders")
    loaders.load_lm_model_ckpt = lambda x, cache_dir=None: {"lm": x}
    loaders.load_compression_model_ckpt = lambda x, cache_dir=None: {"cm": x}
    monkeypatch.setitem(sys.modules, "audiocraft", types.ModuleType("audiocraft"))
    models = types.ModuleType("audiocraft.models")
    models.loaders = loaders
    monkeypatch.setitem(sys.modules, "audiocraft.models", models)
    monkeypatch.setitem(sys.modules, "audiocraft.models.loaders", loaders)

    sl.install_safetensors_loading()
    first = (loaders.load_lm_model_ckpt, loaders.load_compression_model_ckpt)
    sl.install_safetensors_loading()
    assert (loaders.load_lm_model_ckpt, loaders.load_compression_model_ckpt) == first, "must not wrap twice"
    assert first[0]._tts_webui_safetensors and first[1]._tts_webui_safetensors
    monkeypatch.setattr(sl, "_download", lambda *a: (_ for _ in ()).throw(ConnectionError()))
    assert loaders.load_lm_model_ckpt("facebook/m") == {"lm": "facebook/m"}
    assert loaders.load_compression_model_ckpt("facebook/m") == {"cm": "facebook/m"}
