"""Frozen historical CV Test controls. No training or Test parameter selection."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np

from .ctc_cache import greedy_rows, read_logits
from .d2_decode import BEAM_OPTIONS, beam_rows, lm_inputs, save_variant
from .e3_decode import fixed_d2, lm_metadata
from .experiment_report import aggregate
from .final_decode import logits as e33_logits, paths
from .mms import ADAPTER, MODEL_ID
from .oral_review import file_hash, read_csv, read_json, write_csv, write_json
from .tracking import E0, code_version, tracking_client

D3 = {"lm": "d3_clean_5", "width": 50, "alpha": .6, "beta": 1.}
BEAM = {"lm": None, "width": 50, "alpha": 0., "beta": 0.}


def paired_bootstrap(variants, repeats=10000, seed=42):
    """Paired speaker-cluster percentile CI; deltas are right minus left rates."""
    if repeats < 1:
        raise ValueError("Bootstrap repeats must be positive")
    first = next(iter(variants.values()))
    signature = [(r["clip_id"], r["client_id"], r["reference"]) for r in first]
    if len({r[0] for r in signature}) != len(signature) or any(not r[1] for r in signature):
        raise ValueError("Unique clip IDs and nonempty speaker IDs are required")
    speakers = sorted({r["client_id"] for r in first})
    if len(speakers) < 2:
        raise ValueError("Speaker bootstrap requires at least two speakers")
    counts, estimates = {}, {}
    for name, rows in variants.items():
        if [(r["clip_id"], r["client_id"], r["reference"]) for r in rows] != signature:
            raise ValueError("Paired predictions differ in clip order, speaker or reference")
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["client_id"]].append(row)
        values = []
        for speaker in speakers:
            stats, _ = aggregate(grouped[speaker])
            values.append([stats["substitution"] + stats["deletion"] + stats["insertion"],
                           stats["reference_words"], stats["cer"] * stats["reference_characters"],
                           stats["reference_characters"]])
        counts[name] = np.asarray(values)
        estimates[name] = aggregate(rows)[0]
    draws = np.random.default_rng(seed).integers(0, len(speakers), (repeats, len(speakers)))
    sampled = {}
    for name, values in counts.items():
        totals = values[draws].sum(axis=1)
        sampled[name] = {"wer": totals[:, 0] / totals[:, 1], "cer": totals[:, 2] / totals[:, 3]}
    comparisons = []
    for left, right in combinations(variants, 2):
        for metric in ("wer", "cer"):
            low, high = np.quantile(sampled[right][metric] - sampled[left][metric], [.025, .975])
            comparisons.append({"left": left, "right": right, "metric": metric,
                                "delta": estimates[right][metric] - estimates[left][metric],
                                "ci_low": float(low), "ci_high": float(high)})
    return {"seed": seed, "repeats": repeats, "clusters": len(speakers),
            "method": "paired speaker-cluster percentile 95%; right minus left; rate units",
            "comparisons": comparisons}


def prepare(root, device="cuda", generate=False):
    results, _, _, archive = paths(root)
    # This call cannot generate E3.3 logits, even when generate=True.
    e33 = e33_logits(root, "test", generate=False, device="cpu")
    run = results / E0
    config = read_json(run / "run_config.json")
    if config["revision"] != e33[-1]["revision"]:
        raise ValueError("E0 and E3.3 must use the same pinned MMS revision")
    if config.get("model") != MODEL_ID or config.get("adapter") != ADAPTER:
        raise ValueError("Historical E0 must be the published MMS oss model")
    if config.get("archive_sha256", file_hash(archive)) != file_hash(archive):
        raise ValueError("E0 archive differs from historical CV")
    e0 = read_logits(results / "d1/cache", archive, run, "test", baseline=True,
                     processor_dir=results / "e3_final/processor", cache_only=not generate, device=device)
    for key in ("archive_sha256", "revision", "clip_ids", "tokens", "blank_id", "sample_rate"):
        if e0[-1][key] != e33[-1][key]:
            raise ValueError(f"Acoustic caches differ: {key}")
    if e0[-1]["checkpoint_sha256"] == e33[-1]["checkpoint_sha256"]:
        raise ValueError("E0 and E3.3 unexpectedly use the same adapter")
    for name, cache in (("e0", e0), ("e3.3", e33)):
        print(name, cache[-2], file_hash(cache[-2]), flush=True)
    return {"e0": e0, "e3.3": e33}


def evaluate(root, output, repeats=10000, seed=42, *, generate=False, device="cpu"):
    if output.exists():
        raise FileExistsError(f"Use a new output directory; historical results are immutable: {output}")
    caches = prepare(root, device=device, generate=generate)
    results, _, _, archive = paths(root)
    clean, d2 = results / "d3_clean", results / "d2_lm"
    selection = results / "e2_d2/selection.json"
    if not selection.is_file():
        selection = results / "e3_fixed_d2/selection.json"
    fixed = fixed_d2(d2, selection, archive)
    if read_json(clean / "texts.json")["archive_sha256"] != file_hash(archive):
        raise ValueError("D3-clean belongs to another archive")
    prepared = {"clean": lm_inputs(clean, D3["lm"]), "d2": lm_inputs(d2, fixed["lm"])}
    manifest = {
        "historical_test": True, "settings": {"greedy": None, "beam": BEAM, "d3_clean": D3, "fixed_d2": fixed},
        "beam_options": BEAM_OPTIONS, "seed": seed, "bootstrap_repeats": repeats,
        "code_sha256": code_version(), "d2_selection_sha256": file_hash(selection),
        "versions": {name: version(name) for name in ("numpy", "transformers", "pyctcdecode", "kenlm-ex",
                     "torch", "huggingface-hub", "safetensors", "soundfile", "scipy", "mlflow")},
        "caches": {name: {"identity": cache[-1], "path": str(cache[-2]), "sha256": file_hash(cache[-2])}
                   for name, cache in caches.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    variants, summary, speakers = {}, [], []
    for acoustic, cache in caches.items():
        methods = [("greedy", None, None, None), ("beam", BEAM, None, None),
                   ("d3_clean", D3, clean, prepared["clean"])]
        if acoustic == "e3.3":
            methods.append(("fixed_d2", fixed, d2, prepared["d2"]))
        for method, setting, directory, lm in methods:
            label = f"{acoustic}_{method}"
            rows = greedy_rows(cache) if setting is None else beam_rows(cache, setting, directory, prepared_lm=lm)
            metadata = lm_metadata(directory, setting) if directory else {}
            metadata.update(logits_sha256=manifest["caches"][acoustic]["sha256"])
            save_variant(output, "test", label, rows, setting, cache, metadata, acoustic)
            variants[label] = rows
            stats, _ = aggregate(rows)
            summary.append({"variant": label, **stats})
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["client_id"]].append(row)
            for speaker, group in sorted(grouped.items()):
                speakers.append({"variant": label, "client_id": speaker, **aggregate(group)[0]})
            print(label, stats, flush=True)
    # Replay is a control: require exact agreement with historical clean predictions.
    historical = read_csv(clean / "test/d3_clean_5/test_predictions.csv")
    fields = ("clip_id", "reference", "prediction")
    if [[r[k] for k in fields] for r in historical] != [[r[k] for k in fields] for r in variants["e3.3_d3_clean"]]:
        raise ValueError("D3-clean replay differs from history; inspect environment, do not publish")
    write_csv(output / "summary.csv", summary, list(summary[0]))
    write_csv(output / "per_speaker.csv", speakers, list(speakers[0]))
    write_json(output / "bootstrap.json", paired_bootstrap(variants, repeats, seed))
    # Completion marker binds all published results, including per-clip hypotheses.
    write_json(output / "complete.json", {str(p.relative_to(output)): file_hash(p)
               for p in sorted(output.rglob("*")) if p.is_file()})


def log_results(root, output):
    complete = read_json(output / "complete.json")
    for name, digest in complete.items():
        if file_hash(output / name) != digest:
            raise ValueError(f"Control artifact changed: {name}")
    key = file_hash(output / "complete.json")
    results = root / "results"
    with tracking_client(results / "mlflow/tracking.db") as client:
        name = "Ossetian ASR Historical CV Controls"
        experiment = client.get_experiment_by_name(name)
        exp_id = experiment.experiment_id if experiment else client.create_experiment(
            name, artifact_location=(results / "mlflow/artifacts/cv_controls").as_uri())
        existing = client.search_runs([exp_id], f"tags.source_digest = '{key}' AND attributes.status = 'FINISHED'")
        if existing:
            return existing[0].info.run_id
        rid = client.create_run(exp_id, tags={"source_digest": key, "mlflow.runName": output.name,
                                             "evaluation_scope": "historical CV Test"}).info.run_id
        try:
            manifest = read_json(output / "manifest.json")
            for param in ("seed", "bootstrap_repeats", "code_sha256"):
                client.log_param(rid, param, manifest[param])
            for row in read_csv(output / "summary.csv"):
                for metric, value in row.items():
                    if metric != "variant":
                        client.log_metric(rid, f"test.{row['variant']}.{metric}", float(value))
            for row in read_json(output / "bootstrap.json")["comparisons"]:
                for metric in ("delta", "ci_low", "ci_high"):
                    client.log_metric(rid, f"paired.{row['left']}_to_{row['right']}.{row['metric']}.{metric}", row[metric])
            client.log_artifacts(rid, str(output))
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
        client.set_terminated(rid)
        return rid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "e0-logits", "evaluate", "mlflow", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage in ("check", "e0-logits"):
        prepare(args.root, args.device, generate=args.stage == "e0-logits")
    else:
        if args.output is None:
            parser.error("--output is required")
        if args.stage in ("evaluate", "run"):
            evaluate(args.root, args.output, args.repeats, args.seed,
                     generate=args.stage == "run", device=args.device if args.stage == "run" else "cpu")
            if args.stage == "run":
                print("MLflow run:", log_results(args.root, args.output))
        else:
            print("MLflow run:", log_results(args.root, args.output))


if __name__ == "__main__":
    main()
