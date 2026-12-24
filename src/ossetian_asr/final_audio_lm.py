"""Frozen D3-clean follow-up on an existing, completed final-audio Greedy run."""

import argparse
import gc
import json
import shutil
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .ctc_cache import greedy_rows
from .cv_controls import D3, paired_bootstrap
from .d2_decode import BEAM_OPTIONS, beam_rows, lm_inputs
from .e3_decode import lm_metadata
from .evaluate import prediction_row, write_results
from .experiment_report import aggregate
from .hub_inference import load_model, read_audio, release_folder, sha256, validate_release
from .mms import ADAPTER, MODEL_ID, SAMPLE_RATE
from .new_audio_eval import log_results, read_manifest
from .oral_review import fingerprint, read_csv, read_json, write_atomic, write_csv, write_json


def verify_complete(folder):
    for name, digest in read_json(folder / "complete.json").items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or sha256(path) != digest:
            raise ValueError(f"Completed evaluation changed: {name}")


def cached_frames(directory, identity, produce):
    """Identity-addressed, atomic, non-pickle cache with an integrity sidecar."""
    path = Path(directory) / (fingerprint(identity) + ".npz")
    digest_path = path.with_suffix(".json")
    count = len(identity["chunks"])
    keys = [f"chunk_{i:04d}" for i in range(count)]
    cached = path.is_file()
    if cached:
        if read_json(digest_path) != {"sha256": sha256(path)}:
            raise ValueError(f"Logits cache integrity failure: {path}")
        with np.load(path, allow_pickle=False) as data:
            if (json.loads(data["identity"].item()) != identity
                    or set(data.files) != {"identity", *keys}):
                raise ValueError(f"Logits cache identity/contents differ: {path}")
            frames = [data[key] for key in keys]
        print("Reusing validated logits:", path, flush=True)
    else:
        print("Generating missing logits:", path, flush=True)
        frames = produce()
    if len(frames) != count or any(
        a.dtype != np.float32 or a.ndim != 2 or not a.shape[0]
        or a.shape[1] != len(identity["tokens"]) or not np.isfinite(a).all() for a in frames
    ):
        raise ValueError("Invalid CTC frames, vocabulary dimension or chunk count")
    if not cached:
        def save(temp):
            with temp.open("wb") as handle:
                np.savez_compressed(handle, identity=json.dumps(identity, ensure_ascii=False),
                                    **dict(zip(keys, frames, strict=True)))
        write_atomic(path, save)
        write_json(digest_path, {"sha256": sha256(path)})
    return frames, path


def acoustic_cache(folder, rows, directory, acoustic, config, device):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(folder, target_lang=ADAPTER, local_files_only=True)
    manifest = validate_release(folder)
    tokenizer = processor.tokenizer
    tokens = sorted(tokenizer.encoder, key=tokenizer.encoder.get)
    if ([tokenizer.encoder[t] for t in tokens] != list(range(len(tokens)))
            or tokenizer.pad_token_id not in range(len(tokens))
            or processor.feature_extractor.sampling_rate != SAMPLE_RATE):
        raise ValueError("Noncontiguous vocabulary, invalid blank or sampling rate")
    checkpoint = folder / "adapter.oss.safetensors"
    if acoustic == "e0":
        from huggingface_hub import hf_hub_download
        checkpoint = Path(hf_hub_download(MODEL_ID, checkpoint.name, revision=manifest["base_revision"]))
    chunks, waveforms, durations = [], [], []
    for index, row in enumerate(rows):
        waveform = read_audio(row["resolved_audio"])
        for start in range(0, len(waveform), 20 * SAMPLE_RATE):
            segment = waveform[start:start + 20 * SAMPLE_RATE]
            chunks.append({"record": index, "start": start, "samples": len(segment)})
            waveforms.append(segment)
            durations.append(len(segment) / SAMPLE_RATE)
    identity = {"format": "final-audio-chunks-v1", "acoustic": acoustic,
                "model": MODEL_ID, "revision": manifest["base_revision"], "adapter": ADAPTER,
                "checkpoint_sha256": sha256(checkpoint), "release_manifest_sha256": sha256(folder / "release.json"),
                "manifest_sha256": config["reference_manifest_sha256"], "audio_sha256": config["audio_sha256"],
                "tokens": tokens, "blank_id": tokenizer.pad_token_id, "sample_rate": SAMPLE_RATE,
                "chunk_seconds": 20, "dtype": "float32", "chunks": chunks}

    def produce():
        import torch
        asr = load_model(str(folder), device=device, baseline=acoustic == "e0")
        recognizer = asr.recognizer
        if recognizer.processor.tokenizer.encoder != tokenizer.encoder:
            raise ValueError("Inference and cached vocabulary differ")
        frames = []
        with torch.inference_mode():
            for index, waveform in enumerate(waveforms, 1):
                inputs = recognizer.processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                inputs = {k: v.to(device=recognizer.device, dtype=recognizer.model.dtype)
                          if v.is_floating_point() else v.to(recognizer.device) for k, v in inputs.items()}
                frames.append(recognizer.model(**inputs).logits[0].cpu().numpy())
                if index == 1 or index % 25 == 0 or index == len(waveforms):
                    print(f"{acoustic}: {index}/{len(waveforms)} chunks", flush=True)
        del asr, recognizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return frames

    frames, path = cached_frames(directory, identity, produce)
    # Existing Greedy/beam implementations operate on chunks. Final metrics below
    # are computed once per original recording after the identical chunk joins.
    records = [{"path": f"chunk_{i:04d}", "client_id": rows[c["record"]]["speaker_id"],
                "sentence": rows[c["record"]]["reference"]} for i, c in enumerate(chunks)]
    return (records, frames, durations, processor, path, identity)


def join_chunks(cache, decoded, rows):
    grouped = defaultdict(list)
    for chunk, prediction in zip(cache[-1]["chunks"], decoded, strict=True):
        grouped[chunk["record"]].append(prediction["prediction"])
    results = []
    for index, row in enumerate(rows):
        duration = sum(c["samples"] for c in cache[-1]["chunks"] if c["record"] == index) / SAMPLE_RATE
        prediction = prediction_row(index + 1, {"path": row["clip_id"], "client_id": row["speaker_id"],
                                               "sentence": row["reference"]}, duration,
                                    " ".join(grouped[index]).strip())
        for key in ("group", "cohort", "reference_status", "reference_source", "historical_text_overlap"):
            if key in row:
                prediction[key] = row[key]
        results.append(prediction)
    return results


def run(model, revision, previous, output, cache_dir, lm_directory, device="cuda"):
    previous, output = Path(previous), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory; previous results are immutable")
    verify_complete(previous)
    config = read_json(previous / "config.json")
    if config["decoder"] != "greedy" or config["chunk_seconds"] != 20:
        raise ValueError("Expected the frozen 20-second Greedy predecessor")
    manifest_path = previous.parent / "prepared/manifest.csv"
    rows = read_manifest(manifest_path)
    if (sha256(manifest_path) != config["reference_manifest_sha256"]
            or {r["clip_id"]: sha256(r["resolved_audio"]) for r in rows} != config["audio_sha256"]):
        raise ValueError("Audio or references changed after the Greedy evaluation")
    folder = release_folder(model, revision)
    validate_release(folder)
    if sha256(folder / "release.json") != config["release_manifest_sha256"]:
        raise ValueError("Release differs from the Greedy evaluation")
    lm_directory = Path(lm_directory)
    prepared = lm_inputs(lm_directory, D3["lm"])
    metadata = lm_metadata(lm_directory, D3)
    frozen = read_json(lm_directory / "test/d3_clean_5/run_config.json")
    if (frozen["setting"] != D3 or frozen["beam_options"] != BEAM_OPTIONS
            or any(frozen[key] != value for key, value in metadata.items())):
        raise ValueError("D3-clean differs from the frozen historical evaluation")
    config = {**config, "decoder": "greedy + D3-clean", "setting": D3, "beam_options": BEAM_OPTIONS,
              "lm": metadata, "previous_complete_sha256": sha256(previous / "complete.json"),
              "lm_prompt_overlap_not_excluded": True, "cache": {}}
    config["versions"] = {name: version(name) for name in (
        "torch", "transformers", "numpy", "pyctcdecode", "kenlm-ex", "huggingface-hub", "mlflow")}
    output.mkdir(parents=True, exist_ok=False)
    if (previous / "preparation.json").is_file():
        shutil.copyfile(previous / "preparation.json", output / "preparation.json")
    variants, summary, speakers, cohorts = {}, [], [], []
    for acoustic in ("e0", "e3.3"):
        cache = acoustic_cache(folder, rows, cache_dir, acoustic, config, device)
        config["cache"][acoustic] = {"path": str(cache[-2]), "sha256": sha256(cache[-2]), "identity": cache[-1]}
        greedy = join_chunks(cache, greedy_rows(cache), rows)
        historical = read_csv(previous / acoustic / "new_test_predictions.csv")
        fields = ("clip_id", "client_id", "reference", "prediction")
        if [[r[k] for k in fields] for r in greedy] != [[r[k] for k in fields] for r in historical]:
            raise ValueError(f"{acoustic}: Greedy replay differs from the completed run")
        lm = join_chunks(cache, beam_rows(cache, D3, lm_directory, prepared_lm=prepared), rows)
        for method, predictions in (("greedy", greedy), ("d3_clean", lm)):
            label = f"{acoustic}_{method}"
            write_results(output / label, {"new_test": predictions},
                          {**config, "acoustic": acoustic, "decoder": method,
                           "setting": D3 if method == "d3_clean" else None})
            variants[label] = predictions
            summary.append({"variant": label, **aggregate(predictions)[0]})
            for field in ("client_id", "group", "cohort"):
                groups = defaultdict(list)
                for prediction in predictions:
                    groups[prediction.get(field, "unspecified")].append(prediction)
                for group, items in sorted(groups.items()):
                    stats = aggregate(items)[0]
                    if field == "client_id":
                        speakers.append({"variant": label, "speaker_id": group, **stats})
                    else:
                        cohorts.append({"variant": label, "field": field, "group": group, **stats})
            print(label, summary[-1], flush=True)
    write_csv(output / "summary.csv", summary, list(summary[0]))
    write_csv(output / "per_speaker.csv", speakers, list(speakers[0]))
    write_csv(output / "by_group.csv", cohorts, list(cohorts[0]))
    write_json(output / "bootstrap.json", paired_bootstrap(variants) if len({r["speaker_id"] for r in rows}) > 1
               else {"not_estimated": "Only one speaker; report descriptive metrics"})
    write_json(output / "config.json", config)
    write_json(output / "complete.json", {str(p.relative_to(output)): sha256(p)
               for p in sorted(output.rglob("*")) if p.is_file()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tamerix/mms-ossetian-asr-e33")
    parser.add_argument("--revision", default="b05b0c8537fd370a476d4cb8a427a61d75c5ecca")
    for name in ("previous", "output", "cache-dir", "lm-directory", "mlflow-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.model, args.revision, args.previous, args.output, args.cache_dir, args.lm_directory, args.device)
    print("MLflow:", log_results(args.mlflow_root, args.output))


if __name__ == "__main__":
    main()
