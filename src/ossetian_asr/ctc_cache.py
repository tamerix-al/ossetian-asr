"""Read and populate the D1-compatible per-checkpoint CTC logits cache."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .common_voice import clip_path, open_common_voice
from .evaluate import decode_audio, prediction_row
from .mms import ADAPTER, MODEL_ID, SAMPLE_RATE
from .oral_review import file_hash, write_atomic


class MissingLogitsCache(FileNotFoundError):
    """The expected identity has no cache; distinct from missing input files."""


def read_logits(cache_dir, archive, run, split, *, recognizer=None, records=None, device="cuda",
                cache_only=False, processor_dir=None, baseline=False):
    from .finetune import ADAPTER_FILE

    checkpoint = run / "best_checkpoint" / ADAPTER_FILE
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    revision = config["revision"]
    if baseline:
        # Hash the published oss adapter, never a fine-tuned checkpoint.
        from huggingface_hub import hf_hub_download

        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Baseline cache requires a pinned MMS commit")
        checkpoint = Path(hf_hub_download(
            MODEL_ID, ADAPTER_FILE, revision=revision))
    if recognizer is None:
        from transformers import AutoProcessor

        if processor_dir is None:
            processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision, target_lang=ADAPTER)
        else:
            processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True, target_lang=ADAPTER)
    else:
        processor = recognizer.processor
    tokenizer = processor.tokenizer
    vocab = tokenizer.encoder
    tokens = sorted(vocab, key=vocab.get)
    blank = tokenizer.pad_token_id
    if list(map(vocab.get, tokens)) != list(range(len(tokens))):
        raise ValueError("Noncontiguous MMS vocabulary")
    with open_common_voice(archive, (split,)) as (metadata, clips, open_file):
        rows = metadata[split]
        clip_ids = [row["path"] for row in rows]
        if len(clip_ids) != len(set(clip_ids)):
            raise ValueError(f"{split}: duplicate clip IDs")
        identity = {
            "format": 1, "model": MODEL_ID, "revision": revision, "adapter": ADAPTER,
            "checkpoint_sha256": file_hash(checkpoint), "archive_sha256": file_hash(archive),
            "clip_ids": clip_ids, "tokens": tokens, "blank_id": blank,
            "sample_rate": SAMPLE_RATE, "dtype": "float32",
        }
        identity_json = json.dumps(identity, ensure_ascii=False, sort_keys=True)
        cache_path = cache_dir / (hashlib.sha256(identity_json.encode()).hexdigest() + ".npz")
        keys = [f"clip_{index:03d}" for index in range(len(rows))]
        cached = cache_path.is_file()
        if cached:
            print(f"Validating saved {split} logits: {cache_path}", flush=True)
            with np.load(cache_path, allow_pickle=False) as data:
                if data["identity"].item() != identity_json:
                    raise ValueError(f"Wrong logits cache identity: {cache_path}")
                logits = [data[key] for key in keys]
                durations = data["durations"].tolist()
        else:
            if cache_only:
                raise MissingLogitsCache(f"Missing validated {split} logits: {cache_path}")
            print(f"No matching {split} cache; generating logits on {device}: {cache_path}", flush=True)
            import torch

            if recognizer is None:
                from safetensors.torch import load_file

                from .mms import MMSRecognizer

                recognizer = MMSRecognizer(device, revision)
                model = recognizer.model
                saved = load_file(checkpoint)
                expected = model._get_adapters()
                if saved.keys() != expected.keys():
                    raise ValueError(f"Incompatible checkpoint: {checkpoint}")
                if not baseline:
                    model.load_state_dict(saved, strict=False)
                if not all(torch.equal(value.detach().cpu(), saved[name]) for name, value in expected.items()):
                    raise ValueError(f"Checkpoint reload mismatch: {checkpoint}")
            if recognizer.processor.tokenizer.encoder != vocab:
                raise ValueError("Inference vocabulary differs from cache vocabulary")
            recognizer.model.eval()
            if records is None:
                positions = {path: index for index, path in enumerate(clips)}
                audio = {}
                for name in sorted(clip_ids, key=lambda name: positions[clip_path(name)]):
                    with open_file(clips[clip_path(name)]) as stream:
                        audio[name] = decode_audio(stream.read())
            else:
                audio = {row["path"]: (waveform, duration) for row, waveform, duration in records}
            logits, durations = [], []
            with torch.inference_mode():
                for index, name in enumerate(clip_ids, 1):
                    waveform, duration = audio[name]
                    inputs = processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                    logits.append(recognizer.model(**inputs.to(recognizer.device)).logits[0].cpu().numpy())
                    durations.append(duration)
                    if index == 1 or index % 25 == 0 or index == len(clip_ids):
                        print(f"{split} inference: {index}/{len(clip_ids)}", flush=True)
        for array, duration in zip(logits, durations, strict=True):
            if (array.dtype != np.float32 or array.ndim != 2 or not array.shape[0]
                    or array.shape[1] != len(tokens) or not np.isfinite(array).all()
                    or not np.isfinite(duration) or duration <= 0):
                raise ValueError(f"Invalid cached logits or duration: {cache_path}")
        if len(durations) != len(rows):
            raise ValueError(f"Incomplete logits cache: {cache_path}")
        if not cached:
            def save(path):
                with path.open("wb") as stream:
                    np.savez_compressed(stream, identity=identity_json, durations=durations,
                                        **dict(zip(keys, logits, strict=True)))
            write_atomic(cache_path, save)
    return rows, logits, durations, processor, cache_path, identity


def greedy_rows(cache):
    rows, logits, durations, processor, _, _ = cache
    return [prediction_row(i, row, duration, processor.decode(frames.argmax(axis=-1).tolist()))
            for i, (row, frames, duration) in enumerate(zip(rows, logits, durations, strict=True), 1)]
