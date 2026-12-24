"""Load the native E3.3 MMS adapter from a release folder or Hugging Face."""

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path

try:
    from .mms import MMSRecognizer, MODEL_ID, ADAPTER, SAMPLE_RATE
except ImportError:  # Standalone HF snapshot: inference.py and mms.py are siblings.
    from mms import MMSRecognizer, MODEL_ID, ADAPTER, SAMPLE_RATE


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_folder(model, revision=None):
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import HfApi, snapshot_download
    commit = HfApi().model_info(str(model), revision=revision or "main").sha
    return Path(snapshot_download(str(model), revision=commit, allow_patterns=[
        "release.json", "adapter.oss.safetensors", "config.json", "preprocessor_config.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
        "README.md", "LICENSE", "LICENSE-CODE", "DATA_PROVENANCE.md", "requirements.txt",
        "inference.py", "mms.py", "smoke_test.json"]))


def validate_release(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "release.json").read_text(encoding="utf-8-sig"))
    revision = manifest["base_revision"]
    if (manifest["base_model"] != MODEL_ID or manifest["adapter"] != ADAPTER
            or manifest["format"] != "mms-native-adapter-v1" or manifest["sample_rate"] != SAMPLE_RATE
            or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)):
        raise ValueError("Invalid model identity or unpinned base revision")
    required = {"adapter.oss.safetensors", "config.json", "preprocessor_config.json",
                "tokenizer_config.json", "special_tokens_map.json", "vocab.json"}
    if not required <= manifest["files"].keys():
        raise ValueError("Incomplete HF package")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Unsafe manifest path")
        if sha256(folder / name) != digest:
            raise ValueError(f"Release file changed: {name}")
    return manifest


def read_audio(path):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not samples.size or rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("Empty or invalid audio")
    samples = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    if not np.isfinite(samples).all():
        raise ValueError("Invalid resampled audio")
    return samples.astype(np.float32, copy=False)


class ReleasedRecognizer:
    def __init__(self, model, *, revision=None, device="cpu", baseline=False):
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        import torch
        self.folder = release_folder(model, revision)
        self.manifest = validate_release(self.folder)
        self.baseline = baseline
        self.recognizer = MMSRecognizer(device, self.manifest["base_revision"])
        packaged = AutoProcessor.from_pretrained(self.folder, target_lang=ADAPTER, local_files_only=True)
        original = self.recognizer.processor
        if (packaged.tokenizer.encoder != original.tokenizer.encoder
                or packaged.tokenizer.pad_token_id != original.tokenizer.pad_token_id
                or packaged.tokenizer.unk_token_id != original.tokenizer.unk_token_id
                or packaged.tokenizer.word_delimiter_token != original.tokenizer.word_delimiter_token
                or packaged.feature_extractor.sampling_rate != SAMPLE_RATE):
            raise ValueError("Packaged processor differs from the pinned MMS oss vocabulary")
        self.recognizer.processor = packaged
        if not baseline:
            saved = load_file(self.folder / "adapter.oss.safetensors")
            expected = self.recognizer.model._get_adapters()
            if saved.keys() != expected.keys() or any(saved[k].shape != expected[k].shape for k in saved):
                raise ValueError("Adapter/CTC head keys or shapes do not match MMS")
            self.recognizer.model.load_state_dict(saved, strict=False)
            if not all(torch.equal(value.detach().cpu(), saved[name]) for name, value in expected.items()):
                raise ValueError("Adapter reload did not preserve weights")
        self.recognizer.model.eval()

    def transcribe(self, waveform):
        return self.recognizer.transcribe(waveform)

    def transcribe_file(self, path, *, chunk_seconds=20):
        if not 0 < chunk_seconds <= 60:
            raise ValueError("chunk_seconds must be in (0, 60]")
        waveform = read_audio(path)
        width = int(chunk_seconds * SAMPLE_RATE)
        if width < 1:
            raise ValueError("chunk_seconds is too short")
        return " ".join(self.transcribe(waveform[start:start + width])
                        for start in range(0, len(waveform), width)).strip()


def load_model(model, *, revision=None, device="cpu", baseline=False):
    return ReleasedRecognizer(model, revision=revision, device=device, baseline=baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF repo_id or local release directory")
    parser.add_argument("--revision", help="Pin the HF release commit")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--baseline", action="store_true", help="Use original pinned MMS oss (E0), Greedy")
    parser.add_argument("--chunk-seconds", type=float, default=20)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    model = load_model(args.model, revision=args.revision, device=args.device, baseline=args.baseline)
    print(json.dumps({"prediction": model.transcribe_file(args.audio, chunk_seconds=args.chunk_seconds),
                      "acoustic": "e0" if args.baseline else "e3.3", "decoder": "greedy",
                      "base_revision": model.manifest["base_revision"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
