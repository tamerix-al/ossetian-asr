import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ossetian_asr import hf_release
from ossetian_asr.hub_inference import sha256, validate_release


@pytest.fixture
def staged(tmp_path, monkeypatch):
    root = tmp_path / "source"
    checkpoint = root / "results/e3.3/best_checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.oss.safetensors").write_bytes(b"fixture adapter; no actual model")
    (checkpoint / "selection.json").write_text(json.dumps({"epoch": 7}))
    run = {"experiment": "e3.3", "model": "facebook/mms-1b-all", "adapter": "oss",
           "revision": "a" * 40, "trainable_parameter_count": 2198565, "archive_sha256": "fixture"}
    (checkpoint.parent / "run_config.json").write_text(json.dumps(run))
    processor = root / "results/e3_final/processor"
    processor.mkdir(parents=True)
    values = {"vocab.json": {"oss": {"<pad>": 0, "a": 1, "|": 2, "<unk>": 3}},
              "tokenizer_config.json": {"pad_token": "<pad>", "unk_token": "<unk>", "word_delimiter_token": "|"},
              "preprocessor_config.json": {"sampling_rate": 16000}, "special_tokens_map.json": {}}
    for name, value in values.items():
        (processor / name).write_text(json.dumps(value))
    base_config = tmp_path / "base-config.json"
    base_config.write_text(json.dumps({"model_type": "wav2vec2", "vocab_size": 154}))
    def download(model, name, **kwargs):
        assert model == run["model"] and kwargs["revision"] == run["revision"]
        assert name == "config.json"
        return str(base_config)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    folder = hf_release.build(root, tmp_path / "release", "example/mms-ossetian-asr-e33")
    return folder


def test_build_contains_only_release_assets_and_correct_config(staged):
    manifest = validate_release(staged)
    assert manifest["lm_included"] is False
    assert set(p.name for p in staged.iterdir()) <= hf_release.PUBLIC_FILES
    config = json.loads((staged / "config.json").read_text())
    assert config["vocab_size"] == 4 and config["target_lang"] == "oss" and config["pad_token_id"] == 0
    assert "example/mms-ossetian-asr-e33" in (staged / "README.md").read_text(encoding="utf-8")
    assert (staged / "inference.py").is_file() and (staged / "mms.py").is_file()
    assert not list(staged.glob("*.binary"))


def test_release_hash_and_revision_validation(staged):
    path = staged / "release.json"
    manifest = json.loads(path.read_text())
    manifest["base_revision"] = "main"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        validate_release(staged)
    manifest["base_revision"] = "a" * 40
    path.write_text(json.dumps(manifest))
    (staged / "adapter.oss.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        validate_release(staged)


def test_hub_download_includes_every_file_checked_by_manifest(staged, tmp_path, monkeypatch):
    import shutil
    from ossetian_asr.hub_inference import release_folder
    target = tmp_path / "downloaded"
    class Api:
        def model_info(self, repo, revision):
            assert repo == "example/mms-ossetian-asr-e33" and revision == "main"
            return SimpleNamespace(sha="b" * 40)
    def snapshot(repo, revision, allow_patterns):
        assert revision == "b" * 40
        target.mkdir()
        for name in allow_patterns:
            if (staged / name).is_file():
                shutil.copyfile(staged / name, target / name)
        return str(target)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Api, snapshot_download=snapshot))
    downloaded = release_folder("example/mms-ossetian-asr-e33")
    assert validate_release(downloaded) == validate_release(staged)
    assert (downloaded / "DATA_PROVENANCE.md").is_file()


@pytest.mark.parametrize("remote_failure", [False, True])
def test_publication_requires_local_and_hub_smoke(staged, tmp_path, monkeypatch, remote_failure):
    record = {"inference_succeeded": True, "adapter_sha256": sha256(staged / "adapter.oss.safetensors"),
              "release_manifest_sha256": sha256(staged / "release.json")}
    (staged / "smoke_test.json").write_text(json.dumps(record))
    audio = tmp_path / "smoke.wav"
    audio.write_bytes(b"fixture")
    calls = []
    class Api:
        def whoami(self):
            return {"name": "example"}
        def create_repo(self, *args, **kwargs):
            assert kwargs["private"] is True
            calls.append("private")
        def upload_folder(self, **kwargs):
            assert set(kwargs["allow_patterns"]) == hf_release.PUBLIC_FILES
            calls.append("upload")
            return SimpleNamespace(oid="b" * 40)
        def update_repo_visibility(self, **kwargs):
            assert kwargs["private"] is False
            calls.append("public")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Api))
    def smoke(model, path, device, **kwargs):
        assert model == "example/mms-ossetian-asr-e33" and kwargs["repo_revision"] == "b" * 40
        calls.append("hub-smoke")
        if remote_failure:
            raise RuntimeError("network/model failure")
    monkeypatch.setattr(hf_release, "smoke", smoke)
    if remote_failure:
        with pytest.raises(RuntimeError):
            hf_release.publish(staged, public=True, audio=audio)
        assert calls == ["private", "upload", "hub-smoke"]
    else:
        assert hf_release.publish(staged, public=True, audio=audio)[1] == "b" * 40
        assert calls == ["private", "upload", "hub-smoke", "public"]


def test_publication_refuses_unexpected_or_untested_files(staged, monkeypatch):
    (staged / "secret.env").write_text("fixture")
    with pytest.raises(ValueError, match="Unexpected"):
        hf_release.publish(staged)
    (staged / "secret.env").unlink()
    with pytest.raises(FileNotFoundError):
        hf_release.publish(staged)


def test_release_audio_preprocessing_matches_existing_evaluation(tmp_path):
    import numpy as np
    import soundfile
    from ossetian_asr.evaluate import decode_audio
    from ossetian_asr.hub_inference import read_audio
    path = tmp_path / "stereo.wav"
    soundfile.write(path, np.tile([.1, -.02], (1200, 1)), 24000)
    expected, _ = decode_audio(path.read_bytes())
    np.testing.assert_array_equal(read_audio(path), expected)


@pytest.mark.parametrize("cached_valid", [False, True])
def test_notebook_auth_propagates_token_without_printing_it(monkeypatch, capsys, cached_valid):
    import getpass
    good = "private-test-credential-never-print"
    class Api:
        def __init__(self, token):
            self.token = token
        def whoami(self):
            if self.token != good:
                raise RuntimeError("Invalid cached credentials")
            return {"name": "release-user"}
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=Api, get_token=lambda: good if cached_valid else "expired"))
    monkeypatch.setattr(getpass, "getpass", lambda prompt: good)
    env = {"HF_TOKEN": "stale-child-token"}
    calls = []
    def stream(command, **kwargs):
        assert kwargs["env"]["HF_TOKEN"] == good
        calls.append(command)
        return "release-user\n"
    notebook = json.loads(Path("notebooks/hf_release.ipynb").read_text(encoding="utf-8"))
    namespace = {"ENV": env, "PYTHON": "isolated-python", "WORK": Path("."), "stream": stream}
    exec(compile("".join(notebook["cells"][3]["source"]), "auth-cell", "exec"), namespace)
    assert namespace["ACCOUNT"] == "release-user" and len(calls) == 1
    assert good not in capsys.readouterr().out
    assert "token" not in namespace
