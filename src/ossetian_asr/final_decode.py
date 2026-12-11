"""Use the completed E3.3 model for Dev selection and frozen Test evaluation."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path

from .ctc_cache import greedy_rows, read_logits
from .d2_decode import BEAM_OPTIONS, beam_rows, lm_inputs, save_variant
from .e3_decode import ALPHAS, BETAS, fixed_d2, lm_metadata, select_acoustic
from .finetune import ADAPTER_FILE, rates_for, verify_e0
from .oral_review import file_hash, fingerprint, read_csv, read_json, write_csv, write_json
from .tracking import code_version, tracking_client

ACOUSTIC = "e3.3"
D3_MODELS = ("d3_3", "d3_5")
VARIANTS = ("greedy", "fixed_d2", *D3_MODELS)
SETTING_KEYS = ("lm", "width", "alpha", "beta")


def paths(root):
    results = root / "results"
    return (results, results / "e3.3", results / "e3_final",
            root / "data/1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz")


def logits(root, split, *, generate=False, device="cuda"):
    results, run, output, archive = paths(root)
    select_acoustic(results, (ACOUSTIC,))
    processor = output / "processor"
    ready = output / "processor.json"
    processor_dir = processor if ready.is_file() else None
    if not generate and processor_dir is None:
        raise FileNotFoundError("Run the logits cell to save the E3.3 processor and cache.")
    if processor_dir and read_json(ready)["revision"] != read_json(run / "run_config.json")["revision"]:
        raise ValueError("Saved processor belongs to a different acoustic revision")
    cache = read_logits(results / "d1/cache", archive, run, split, device=device,
                        cache_only=not generate, processor_dir=processor_dir)
    if split == "dev":
        verify_e0(greedy_rows(cache), read_csv(run / "dev_predictions.csv"))
    if processor_dir is None:
        cache[3].save_pretrained(processor)
        write_json(ready, {"revision": cache[-1]["revision"]})
    return cache


def inputs(root):
    results, run, _, archive = paths(root)
    d2, d3 = results / "d2_lm", results / "d3_lm"
    selection = results / "e2_d2/selection.json"
    if not selection.is_file():
        selection = results / "e3_fixed_d2/selection.json"
    fixed = fixed_d2(d2, selection, archive)
    audit = read_json(d3 / "texts.json")
    models = read_json(d3 / "models.json")["models"]
    if (audit["archive_sha256"] != file_hash(archive) or audit["texts"]["d3"]["heldout_overlap"]
            or any(models.get(name, {}).get("order") != order
                   for name, order in zip(D3_MODELS, (3, 5), strict=True))):
        raise ValueError("Expected audited D3 models of orders 3 and 5 for this archive")
    return d2, d3, fixed, {
        "acoustic": ACOUSTIC, "checkpoint_sha256": file_hash(run / "best_checkpoint" / ADAPTER_FILE),
        "archive_sha256": audit["archive_sha256"], "fixed_d2_selection_sha256": file_hash(selection),
        "fixed_d2": fixed, "beam_options": BEAM_OPTIONS,
        "language_models": {"fixed_d2": lm_metadata(d2, fixed),
                            **{name: lm_metadata(d3, {"lm": name}) for name in D3_MODELS}},
        "grid": {"alpha": list(ALPHAS), "beta": list(BETAS), "initial_beam": 25, "extra_beams": [10, 50]},
        "decoder": {name: version(name) for name in ("pyctcdecode", "kenlm-ex", "numpy")},
    }


def dev_rank(trial):
    return tuple(trial[key] for key in ("wer", "cer", "width", "alpha", "beta", "lm"))


def tune_order(cache, d3, output, name, identity):
    prepared = lm_inputs(d3, name)
    trials = []

    def evaluate(width, alpha, beta):
        setting = dict(lm=name, width=width, alpha=alpha, beta=beta)
        path = output / "trials" / name / (fingerprint([identity, setting]) + ".json")
        if path.is_file():
            trial = read_json(path)
        else:
            score = rates_for(beam_rows(cache, setting, d3, prepared_lm=prepared))
            trial = {**setting, "wer": score.wer, "cer": score.cer}
            write_json(path, trial)
        trials.append(trial)
        print(f"{name} beam={width} alpha={alpha} beta={beta} WER={trial['wer']:.4%}", flush=True)
        return trial

    for alpha, beta in product(ALPHAS, BETAS):
        evaluate(25, alpha, beta)
    seed = min(trials, key=dev_rank)
    for width in (10, 50):
        evaluate(width, seed["alpha"], seed["beta"])
    winner = min(trials, key=dev_rank)
    setting = {key: winner[key] for key in SETTING_KEYS}
    rows = beam_rows(cache, setting, d3, prepared_lm=prepared)
    return trials, setting, rows


def select_dev(root):
    _, _, output, _ = paths(root)
    d2, d3, fixed, identity = inputs(root)
    cache = logits(root, "dev")
    identity.update(dev_logits_sha256=file_hash(cache[-2]), dev_cache_identity=cache[-1],
                    code_sha256=code_version())
    frozen_path = output / "selection.json"
    if frozen_path.is_file():
        frozen = read_json(frozen_path)
        if frozen["inputs"] != identity:
            raise ValueError("Existing Dev selection was frozen with different inputs")
        return frozen

    settings = {"greedy": None, "fixed_d2": fixed}
    scores = {
        "greedy": save_variant(output, "dev", "greedy", greedy_rows(cache), None, cache, {}, ACOUSTIC),
        "fixed_d2": save_variant(output, "dev", "fixed_d2", beam_rows(cache, fixed, d2), fixed,
                                 cache, identity["language_models"]["fixed_d2"], ACOUSTIC),
    }
    grid = []
    for name in D3_MODELS:
        trials, settings[name], rows = tune_order(cache, d3, output, name, fingerprint(identity))
        grid.extend(trials)
        scores[name] = save_variant(output, "dev", name, rows, settings[name], cache,
                                    identity["language_models"][name], ACOUSTIC)
    write_csv(output / "dev_grid.csv", grid, [*SETTING_KEYS, "wer", "cer"])
    summary = [{"variant": name, **{key: scores[name][key] for key in ("wer", "cer")}} for name in VARIANTS]
    write_csv(output / "dev_summary.csv", summary, ["variant", "wer", "cer"])
    selected = min(VARIANTS, key=lambda name: (scores[name]["wer"], scores[name]["cer"], VARIANTS.index(name)))
    frozen = {"inputs": identity, "dev": scores, "settings": settings,
              "selected": selected, "setting": settings[selected]}
    write_json(frozen_path, frozen)
    return frozen


def evaluate_test(root):
    _, _, output, _ = paths(root)
    frozen_path = output / "selection.json"
    frozen = read_json(frozen_path)
    d2, d3, _, identity = inputs(root)
    if (any(frozen["inputs"].get(key) != value for key, value in identity.items())
            or frozen["inputs"]["code_sha256"] != code_version()):
        raise ValueError("Test requires the same inputs and decoder as the frozen Dev selection")
    selected, setting = frozen["selected"], frozen["setting"]
    target = output / "test" / selected
    cache = logits(root, "test")
    metadata = {**identity["language_models"].get(selected, {}),
                "dev_selection_sha256": file_hash(frozen_path), "test_logits_sha256": file_hash(cache[-2])}
    marker = target / "complete.json"
    if marker.is_file() and read_json(marker) == metadata:
        return read_json(target / "metrics.json")["test"]
    rows = greedy_rows(cache) if setting is None else beam_rows(cache, setting, d2 if selected == "fixed_d2" else d3)
    metrics = save_variant(output, "test", selected, rows, setting, cache, metadata, ACOUSTIC)
    write_json(marker, metadata)
    return metrics


def log_final(root):
    results, _, output, _ = paths(root)
    frozen = read_json(output / "selection.json")
    selected = frozen["selected"]
    test = output / "test" / selected
    if read_json(test / "run_config.json")["dev_selection_sha256"] != file_hash(output / "selection.json"):
        raise ValueError("Test results are not linked to the frozen Dev selection")
    metrics = read_json(test / "metrics.json")["test"]
    key = fingerprint([file_hash(output / "selection.json"), file_hash(test / "run_config.json"), metrics])
    database = results / "mlflow/tracking.db"
    with tracking_client(database) as client:
        name = "Ossetian ASR Final E3.3"
        experiment = client.get_experiment_by_name(name)
        artifact_root = results / "mlflow/artifacts/e3_final"
        exp_id = experiment.experiment_id if experiment else client.create_experiment(
            name, artifact_location=artifact_root.as_uri())
        existing = client.search_runs([exp_id], f"tags.source_digest = '{key}' AND attributes.status = 'FINISHED'")
        if existing:
            return existing[0].info.run_id
        run = client.create_run(exp_id, tags={"source_digest": key, "mlflow.runName": f"E3.3 + {selected}"})
        run_id = run.info.run_id
        for param, value in {"acoustic": ACOUSTIC, "selected": selected, **(frozen["setting"] or {})}.items():
            client.log_param(run_id, param, value)
        for variant, scores in frozen["dev"].items():
            for metric in ("wer", "cer"):
                client.log_metric(run_id, f"dev.{variant}.{metric}", scores[metric])
        for metric in ("wer", "cer"):
            client.log_metric(run_id, f"test.{metric}", metrics[metric])
        for filename in ("selection.json", "dev_grid.csv", "dev_summary.csv"):
            client.log_artifact(run_id, str(output / filename))
        for variant in VARIANTS:
            client.log_artifacts(run_id, str(output / "dev" / variant), f"dev/{variant}")
        client.log_artifacts(run_id, str(test), f"test/{selected}")
        client.set_terminated(run_id)
        return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("logits", "dev", "test", "mlflow"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.stage == "logits":
        cache = logits(args.root, args.split, generate=True, device=args.device)
        print(f"{args.split}: {len(cache[0])} clips, {cache[-2]}")
    elif args.stage == "dev":
        result = select_dev(args.root)
        for name, metrics in result["dev"].items():
            print(f"{name}: WER={metrics['wer']:.3%}, CER={metrics['cer']:.3%}")
        print("Selected:", result["selected"], result["setting"])
    elif args.stage == "test":
        metrics = evaluate_test(args.root)
        print(f"Test: WER={metrics['wer']:.3%}, CER={metrics['cer']:.3%}")
    else:
        print("MLflow run:", log_final(args.root))


if __name__ == "__main__":
    main()
