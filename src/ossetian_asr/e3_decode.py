"""Compare acoustic checkpoints and tune D3 exclusively on Common Voice Dev."""

from itertools import product

from .ctc_cache import greedy_rows, read_logits
from .d2_decode import BEAM_OPTIONS, beam_rows, lm_inputs, save_variant
from .finetune import rates_for, verify_e0
from .oral_review import file_hash, read_csv, read_json, write_csv, write_json

ALPHAS = (.1, .3, .6)
BETAS = (-1., 0., 1.)
EXPERIMENTS = ("e3.1", "e3.2", "e3.3")


def select_acoustic(results, experiments=EXPERIMENTS):
    experiments = tuple(experiments)
    if not experiments or set(experiments) - set(EXPERIMENTS):
        raise ValueError("Select E3.1, E3.2 and/or E3.3")
    candidates = {}
    for model in experiments:
        run = results / model
        if not (run / "complete.json").is_file():
            raise FileNotFoundError(f"Incomplete E3 run: {run}")
        config = read_json(run / "run_config.json")
        if config["experiment"] != model:
            raise ValueError(f"Wrong acoustic checkpoint for {model}")
        candidates[model] = read_json(run / "metrics.json")["dev"]["wer"]
    return min(candidates, key=lambda model: (candidates[model], model)), candidates


def fixed_d2(directory, selection, archive):
    models = read_json(directory / "models.json")["models"]
    selected = read_json(selection)
    if (models != selected["lm_models"] or selected["beam_options"] != BEAM_OPTIONS
            or read_json(directory / "texts.json")["archive_sha256"] != file_hash(archive)):
        raise ValueError("D2 inputs differ from frozen Dev selection")
    return selected["d2"]


def lm_metadata(directory, setting):
    model = read_json(directory / "models.json")["models"][setting["lm"]]
    text = read_json(directory / "texts.json")["texts"][model["text"]]
    return {"kenlm_sha256": model["sha256"], "lm_text_sha256": text["sha256"]}


def acoustic_report(results, archive, cache_dir, d2, selection, *, experiments=EXPERIMENTS, device="cuda"):
    best, scores = select_acoustic(results, experiments)
    output = results / "e3_decode"
    setting = fixed_d2(d2, selection, archive)
    prepared = lm_inputs(d2, setting["lm"])
    rows = []
    for model, wer in scores.items():
        cache = read_logits(cache_dir, archive, results / model, "dev", device=device)
        verify_e0(greedy_rows(cache), read_csv(results / model / "dev_predictions.csv"))
        decoded = beam_rows(cache, setting, d2, prepared_lm=prepared)
        metrics = save_variant(output, "dev", f"{model}_d2", decoded, setting, cache,
                               lm_metadata(d2, setting), model)
        rows.append({"model": model, "greedy_wer": wer, "d2_wer": metrics["wer"]})
    write_csv(output / "summary.csv", rows, ["model", "greedy_wer", "d2_wer"])
    return {"best": best, "greedy_dev_wer": scores, "fixed_d2": setting}


def compare(results, archive, cache_dir, d2, selection, d3, *, experiments=EXPERIMENTS, device="cuda"):
    best, scores = select_acoustic(results, experiments)
    output = results / "d3_decode"
    output.mkdir(parents=True, exist_ok=True)
    fixed = fixed_d2(d2, selection, archive)
    audit = read_json(d3 / "texts.json")
    models = read_json(d3 / "models.json")["models"]
    if (audit["archive_sha256"] != file_hash(archive) or audit["texts"]["d3"]["heldout_overlap"]
            or not {"d3_3", "d3_5"} <= models.keys()):
        raise ValueError("D3 needs audited 3-gram and 5-gram models")
    cache = read_logits(cache_dir, archive, results / best, "dev", device=device)
    greedy = greedy_rows(cache)
    verify_e0(greedy, read_csv(results / best / "dev_predictions.csv"))
    save_variant(output, "dev", "greedy", greedy, None, cache, {}, best)
    decoded = beam_rows(cache, fixed, d2)
    save_variant(output, "dev", "fixed_d2", decoded, fixed, cache, lm_metadata(d2, fixed), best)
    def rank(trial):
        return tuple(trial[key] for key in ("wer", "cer", "width", "alpha", "beta", "lm"))

    trials = []
    for model in sorted(models):
        prepared = lm_inputs(d3, model)

        def evaluate(width, alpha, beta):
            setting = {"lm": model, "width": width, "alpha": alpha, "beta": beta}
            rows = beam_rows(cache, setting, d3, prepared_lm=prepared)
            score = rates_for(rows)
            trials.append({**setting, "wer": score.wer, "cer": score.cer})
            return trials[-1], rows

        candidates = [evaluate(25, alpha, beta)[0] for alpha, beta in product(ALPHAS, BETAS)]
        seed = min(candidates, key=rank)
        for width in (10, 50):
            candidates.append(evaluate(width, seed["alpha"], seed["beta"])[0])
        winner = min(candidates, key=rank)
        setting = {key: winner[key] for key in ("lm", "width", "alpha", "beta")}
        rows = beam_rows(cache, setting, d3, prepared_lm=prepared)
        save_variant(output, "dev", model, rows, setting, cache, lm_metadata(d3, setting), best)
    write_csv(output / "dev_grid.csv", trials, list(trials[0]))
    result = {"acoustic": best, "acoustic_greedy_dev_wer": scores, "d2": fixed,
              "fixed_d2_selection_sha256": file_hash(selection),
              "best_d3": min(trials, key=rank), "models": models, "cache_identity": cache[-1]}
    write_json(output / "selection.json", result)
    return result
