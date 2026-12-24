"""Frozen E0/E3.3 Greedy comparison on user-provided manually transcribed WAVs."""

import argparse
import csv
import gc
import json
from collections import defaultdict
from pathlib import Path

from .cv_controls import paired_bootstrap
from .evaluate import prediction_row, write_results
from .experiment_report import aggregate
from .hub_inference import load_model, release_folder, sha256
from .normalization import normalize_text
from .oral_review import write_csv, write_json


def read_manifest(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"clip_id", "speaker_id", "audio_path", "reference"}
    if not rows or not required <= rows[0].keys():
        raise ValueError("CSV requires clip_id,speaker_id,audio_path,reference")
    if len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate clip IDs")
    for row in rows:
        if not row["clip_id"].strip() or not row["speaker_id"].strip() or not normalize_text(row["reference"]):
            raise ValueError("Clip ID, speaker ID and manually checked reference must be nonempty")
        audio = Path(row["audio_path"])
        if not audio.is_absolute():
            audio = path.parent / audio
        if not audio.is_file():
            raise FileNotFoundError(audio)
        row["resolved_audio"] = audio
    return rows


def run(model, manifest, output, *, revision=None, device="cpu", chunk_seconds=20):
    import soundfile
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new evaluation folder")
    rows = read_manifest(manifest)
    # Resolve the HF revision once so both systems use the same release snapshot.
    folder = release_folder(model, revision)
    output.mkdir(parents=True, exist_ok=False)
    config = {"decoder": "greedy", "chunk_seconds": chunk_seconds,
              "reference_manifest_sha256": sha256(manifest),
              "release_manifest_sha256": sha256(folder / "release.json"),
              "audio_sha256": {r["clip_id"]: sha256(r["resolved_audio"]) for r in rows},
              "scope": "new manually transcribed holdout; no tuning or training"}
    variants, summary, speakers = {}, [], []
    for name in ("e0", "e3.3"):
        asr = load_model(str(folder), device=device, baseline=name == "e0")
        predictions = []
        for index, row in enumerate(rows, 1):
            audio = row["resolved_audio"]
            hypothesis = asr.transcribe_file(audio, chunk_seconds=chunk_seconds)
            duration = soundfile.info(audio).duration
            predictions.append(prediction_row(index, {"path": row["clip_id"], "client_id": row["speaker_id"],
                                                       "sentence": row["reference"]}, duration, hypothesis))
        write_results(output / name, {"new_test": predictions}, {**config, "acoustic": name})
        variants[name] = predictions
        summary.append({"variant": name, **aggregate(predictions)[0]})
        grouped = defaultdict(list)
        for row in predictions:
            grouped[row["client_id"]].append(row)
        for speaker, group in sorted(grouped.items()):
            speakers.append({"variant": name, "speaker_id": speaker, **aggregate(group)[0]})
        del asr
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(output / "summary.csv", summary, list(summary[0]))
    write_csv(output / "per_speaker.csv", speakers, list(speakers[0]))
    if len({r["speaker_id"] for r in rows}) > 1:
        write_json(output / "bootstrap.json", paired_bootstrap(variants))
    else:
        write_json(output / "bootstrap.json", {"not_estimated": "Only one speaker; report descriptive metrics"})
    write_json(output / "config.json", config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-seconds", type=float, default=20)
    args = parser.parse_args()
    run(args.model, args.manifest, args.output, revision=args.revision, device=args.device,
        chunk_seconds=args.chunk_seconds)


if __name__ == "__main__":
    main()
