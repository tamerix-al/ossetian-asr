"""Select E1.2/E2 by greedy Dev WER, tune on Dev and evaluate frozen settings."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

from .ctc_cache import greedy_rows, read_logits
from .evaluate import prediction_row, write_results
from .finetune import rates_for, verify_e0
from .oral_review import file_hash, read_csv, read_json, write_csv, write_json
from .tracking import code_version

D1_WIDTHS = (5, 10, 25, 50)
LM_WIDTHS = (10, 25)
ALPHAS = (.3, .6, 1.)
BETAS = (0., 1., 2.)
BEAM_OPTIONS = {"beam_prune_logp": -10., "token_min_logp": -5., "prune_history": False}


def lm_inputs(lm_directory, lm_name):
    lm_config = read_json(lm_directory / "models.json")["models"][lm_name]
    model = lm_directory / f"{lm_name}.binary"
    if file_hash(model) != lm_config["sha256"]:
        raise ValueError(f"KenLM model changed: {model}")
    text = lm_directory / f'{lm_config["text"]}.txt'
    texts = read_json(lm_directory / "texts.json")["texts"]
    if file_hash(text) != texts[lm_config["text"]]["sha256"]:
        raise ValueError(f"KenLM text changed: {text}")
    with text.open(encoding="utf-8") as stream:
        unigrams = sorted({word for line in stream for word in line.split()})
    return {"kenlm_model_path": str(model), "unigrams": unigrams}


def beam_rows(cache, setting, lm_directory, *, prepared_lm=None):
    from pyctcdecode import build_ctcdecoder

    rows, logits, durations, processor, _, identity = cache
    tokenizer = processor.tokenizer
    labels = identity["tokens"].copy()
    labels[identity["blank_id"]] = ""
    labels[tokenizer.encoder[tokenizer.word_delimiter_token]] = " "
    lm_name = setting["lm"]
    lm_args = {}
    if lm_name:
        lm_args = {**(prepared_lm if prepared_lm is not None else lm_inputs(lm_directory, lm_name)),
                   "alpha": setting["alpha"], "beta": setting["beta"]}
    decoder = build_ctcdecoder(labels, **lm_args)
    labels[tokenizer.unk_token_id] = "⁇"
    if decoder._alphabet.is_bpe or decoder._alphabet.labels != labels:
        raise ValueError("Beam alphabet differs from MMS logits columns")
    results = []
    for index, (row, duration, frames) in enumerate(zip(rows, durations, logits, strict=True), 1):
        start = perf_counter()
        hypothesis = decoder.decode_beams(frames, beam_width=setting["width"], **BEAM_OPTIONS)[0][0]
        hypothesis = hypothesis.replace("⁇", tokenizer.unk_token)
        result = prediction_row(index, row, duration, hypothesis)
        result["decode_seconds"] = perf_counter() - start
        results.append(result)
    decoder.cleanup()
    return results


def save_variant(output, split, label, rows, setting, cache, lm_metadata, acoustic):
    config = {"variant": label, "acoustic": acoustic, "setting": setting,
              "archive_sha256": cache[-1]["archive_sha256"], "cache": str(cache[-2]),
              "checkpoint_sha256": cache[-1]["checkpoint_sha256"], "revision": cache[-1]["revision"],
              "code_sha256": code_version(), "beam_options": BEAM_OPTIONS, **lm_metadata}
    return write_results(output / split / label, {split: rows}, config)[split]


def run(archive, e12, e2, cache_dir, lm, output, device, *, test=False):
    runs = {"e1.2": e12, "e2": e2}
    for model, folder in runs.items():
        config = read_json(folder / "run_config.json")
        if config["experiment"] != model:
            raise ValueError(f"Wrong experiment in {folder}")
    acoustic = sorted(runs, key=lambda model: (read_json(runs[model] / "metrics.json")["dev"]["wer"], model))
    best, second = acoustic
    models = read_json(lm / "models.json")["models"]
    if set(models) != {"cv_3", "cv_5", "cv_tatoeba_3", "cv_tatoeba_5"}:
        raise ValueError("Expected complete D2 KenLM model set")
    lm_texts = read_json(lm / "texts.json")
    if (lm_texts["archive_sha256"] != file_hash(archive)
            or any(item["heldout_overlap"] for item in lm_texts["texts"].values())):
        raise ValueError("D2 LM text audit is incompatible with the evaluation corpus")
    selection_path = output / "selection.json"

    def lm_metadata(setting):
        if not setting or not setting["lm"]:
            return {}
        entry = models[setting["lm"]]
        metadata = {"kenlm_sha256": entry["sha256"],
                    "lm_text_sha256": lm_texts["texts"][entry["text"]]["sha256"]}
        if entry["text"] == "cv_tatoeba":
            metadata["tatoeba_sha256"] = lm_texts["tatoeba_sha256"]
        return metadata

    def evaluate(split, model, method, setting=None):
        cache = caches[model]
        if setting is None:
            rows = greedy_rows(cache)
            if split == "dev":
                verify_e0(rows, read_csv(runs[model] / "dev_predictions.csv"))
        else:
            rows = beam_rows(cache, setting, lm)
        return save_variant(output, split, f"{model}_{method}", rows, setting, cache,
                            lm_metadata(setting), model)

    if not test:
        if selection_path.is_file():
            raise FileExistsError(f"Dev selection already published: {selection_path}")
        caches = {model: read_logits(cache_dir, archive, runs[model], "dev", device=device)
                  for model in acoustic}
        for model in acoustic:
            evaluate("dev", model, "greedy")
        d1_trials = []
        for width in D1_WIDTHS:
            setting = {"lm": None, "width": width}
            metrics = evaluate("dev", best, f"d1_{width}", setting)
            d1_trials.append((metrics["wer"], metrics["cer"], width, setting))
        d1 = min(d1_trials)[-1]
        trials, candidates = [], {}
        for name, width, alpha, beta in product(sorted(models), LM_WIDTHS, ALPHAS, BETAS):
            setting = {"lm": name, "width": width, "alpha": alpha, "beta": beta}
            rows = beam_rows(caches[best], setting, lm)
            metric = rates_for(rows)
            key = (metric.wer, metric.cer, name, width, alpha, beta)
            if name not in candidates or key < candidates[name][0]:
                candidates[name] = (key, setting, rows)
            trials.append({**setting, "wer": metric.wer, "cer": metric.cer})
        _, d2, _ = min(candidates.values(), key=lambda item: item[0])
        for name, (_, setting, rows) in candidates.items():
            save_variant(output, "dev", f"{best}_d2_{name}", rows, setting, caches[best],
                         lm_metadata(setting), best)
        evaluate("dev", second, "d2_transfer", d2)
        write_csv(output / "dev_grid.csv", trials, list(trials[0]))
        write_json(selection_path, {"best": best, "second": second, "d1": d1, "d2": d2,
                                    "cache_identities": {name: cache[-1] for name, cache in caches.items()},
                                    "lm_models": models, "beam_options": BEAM_OPTIONS,
                                    "code_sha256": code_version()})
        return

    selection = read_json(selection_path)
    if (selection["best"], selection["second"], selection["lm_models"],
            selection["beam_options"], selection["code_sha256"]) != (best, second, models, BEAM_OPTIONS, code_version()):
        raise ValueError("Acoustic rank, KenLM models or decoding options changed after Dev selection")
    caches = {model: read_logits(cache_dir, archive, runs[model], "test", device=device) for model in acoustic}
    for model, cache in caches.items():
        for key in ("archive_sha256", "checkpoint_sha256", "tokens", "revision"):
            if cache[-1][key] != selection["cache_identities"][model][key]:
                raise ValueError(f"{model}: Test cache differs from frozen Dev selection ({key})")
        evaluate("test", model, "greedy")
    evaluate("test", best, "d1", selection["d1"])
    evaluate("test", best, "d2", selection["d2"])
    evaluate("test", second, "d2_transfer", selection["d2"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "e12", "e2", "cache-dir", "lm", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    run(args.archive, args.e12, args.e2, args.cache_dir, args.lm, args.output, args.device, test=args.test)


if __name__ == "__main__":
    main()
