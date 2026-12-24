"""Frozen E0/E3.3 Greedy comparison on user-provided manually transcribed WAVs."""

import argparse
import csv
import gc
import json
import shutil
from collections import Counter, defaultdict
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
    unverified = any(r.get("reference_status") == "prompt_unverified" for r in rows)
    config = {"decoder": "greedy", "chunk_seconds": chunk_seconds,
              "reference_manifest_sha256": sha256(manifest),
              "release_manifest_sha256": sha256(folder / "release.json"),
              "audio_sha256": {r["clip_id"]: sha256(r["resolved_audio"]) for r in rows},
              "reference_statuses": dict(Counter(r.get("reference_status", "manual_declared") for r in rows)),
              "scope": "diagnostic prompt-based; references not audio-verified" if unverified else
                       "user-provided manually transcribed holdout; no tuning or training"}
    preparation = Path(manifest).parent / "preparation.json"
    if preparation.is_file():
        shutil.copyfile(preparation, output / "preparation.json")
        config["preparation_sha256"] = sha256(preparation)
    variants, summary, speakers, cohorts = {}, [], [], []
    for name in ("e0", "e3.3"):
        asr = load_model(str(folder), device=device, baseline=name == "e0")
        predictions = []
        for index, row in enumerate(rows, 1):
            audio = row["resolved_audio"]
            hypothesis = asr.transcribe_file(audio, chunk_seconds=chunk_seconds)
            duration = soundfile.info(audio).duration
            prediction = prediction_row(index, {"path": row["clip_id"], "client_id": row["speaker_id"],
                                                "sentence": row["reference"]}, duration, hypothesis)
            for key in ("group", "reference_status", "reference_source", "cohort", "historical_text_overlap"):
                if key in row:
                    prediction[key] = row[key]
            predictions.append(prediction)
        write_results(output / name, {"new_test": predictions}, {**config, "acoustic": name})
        variants[name] = predictions
        summary.append({"variant": name, **aggregate(predictions)[0]})
        grouped = defaultdict(list)
        for row in predictions:
            grouped[row["client_id"]].append(row)
        for speaker, group in sorted(grouped.items()):
            speakers.append({"variant": name, "speaker_id": speaker, **aggregate(group)[0]})
        for field in ("group", "cohort"):
            groups = defaultdict(list)
            for row in predictions:
                groups[row.get(field, "unspecified")].append(row)
            for group_name, group in sorted(groups.items()):
                cohorts.append({"variant": name, "field": field, "group": group_name, **aggregate(group)[0]})
        del asr
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(output / "summary.csv", summary, list(summary[0]))
    write_csv(output / "per_speaker.csv", speakers, list(speakers[0]))
    write_csv(output / "by_group.csv", cohorts, list(cohorts[0]))
    if len({r["speaker_id"] for r in rows}) > 1:
        write_json(output / "bootstrap.json", paired_bootstrap(variants))
    else:
        write_json(output / "bootstrap.json", {"not_estimated": "Only one speaker; report descriptive metrics"})
    write_json(output / "config.json", config)
    write_json(output / "complete.json", {str(p.relative_to(output)): sha256(p)
               for p in sorted(output.rglob("*")) if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def log_results(root, output):
    from .tracking import tracking_client
    output = Path(output)
    complete = json.loads((output / "complete.json").read_text())
    for name, digest in complete.items():
        if sha256(output / name) != digest:
            raise ValueError(f"Evaluation artifact changed: {name}")
    key = sha256(output / "complete.json")
    with tracking_client(Path(root) / "results/mlflow/tracking.db") as client:
        name = "Ossetian ASR Final Audio Diagnostics"
        experiment = client.get_experiment_by_name(name)
        exp_id = experiment.experiment_id if experiment else client.create_experiment(name,
            artifact_location=(Path(root) / "results/mlflow/artifacts/final_audio").as_uri())
        existing = client.search_runs([exp_id], f"tags.source_digest = '{key}' AND attributes.status = 'FINISHED'")
        if existing:
            return existing[0].info.run_id
        rid = client.create_run(exp_id, tags={"source_digest": key, "mlflow.runName": output.parent.name}).info.run_id
        try:
            config = json.loads((output / "config.json").read_text())
            client.log_param(rid, "decoder", config["decoder"])
            if "setting" in config:
                for key, value in config["setting"].items():
                    client.log_param(rid, key, value)
                for key, value in config["lm"].items():
                    client.log_param(rid, key, value)
            client.log_param(rid, "scope", config["scope"])
            client.log_param(rid, "release_manifest_sha256", config["release_manifest_sha256"])
            with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    for metric, value in row.items():
                        if metric != "variant":
                            client.log_metric(rid, row["variant"] + "." + metric, float(value))
            client.log_artifacts(rid, str(output))
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
        client.set_terminated(rid)
        return rid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-seconds", type=float, default=20)
    parser.add_argument("--mlflow-root", type=Path)
    args = parser.parse_args()
    run(args.model, args.manifest, args.output, revision=args.revision, device=args.device,
        chunk_seconds=args.chunk_seconds)
    if args.mlflow_root:
        print("MLflow:", log_results(args.mlflow_root, args.output))


if __name__ == "__main__":
    main()
