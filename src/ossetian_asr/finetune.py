import argparse
import csv
import json
from collections import Counter
from importlib.metadata import version
from math import ceil, isfinite
from pathlib import Path
from platform import python_version
from time import perf_counter

from .common_voice import clip_path, open_common_voice
from .evaluate import decode_audio, prediction_row, write_results
from .metrics import corpus_error_rates
from .mms import ADAPTER, MODEL_ID, SAMPLE_RATE, MMSRecognizer
from .normalization import normalize_text

RATES = {"e1.1": 1e-4, "e1.2": 3e-4, "e2": 3e-4, "e3.1": 3e-4, "e3.2": 5e-4, "e3.3": 3e-4, "smoke": 1e-4}
SEED = 42
EPOCHS = 8
ACCUMULATION = 8
PATIENCE = 2
WARMUP = 0.1
SIZES = {"train": 414, "dev": 252}
ADAPTER_FILE = f"adapter.{ADAPTER}.safetensors"


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_audio_splits(archive):
    with open_common_voice(archive, tuple(SIZES)) as (metadata, clips, open_file):
        order = {path: index for index, path in enumerate(clips)}
        speakers = {}
        decoded = {}
        for split, rows in metadata.items():
            if len(rows) != SIZES[split]:
                raise ValueError(f"{split}: expected {SIZES[split]} rows, got {len(rows)}")
            speakers[split] = {row["client_id"].strip() for row in rows}
            paths = [clip_path(row["path"]) for row in rows]
            for index, path in enumerate(paths):
                if path not in clips:
                    raise ValueError(f"{split}: missing clip {rows[index]['path']!r}")
            if len(set(paths)) != len(paths):
                raise ValueError(f"{split}: duplicate clips")
            audio = {}
            for path in sorted(paths, key=order.__getitem__):
                try:
                    with open_file(clips[path]) as stream:
                        audio[path] = decode_audio(stream.read())
                except (OSError, EOFError, ValueError, RuntimeError) as error:
                    raise RuntimeError(f"{split} clip {path}: {error}") from error
            decoded[split] = [(row, *audio[path]) for row, path in zip(rows, paths, strict=True)]
        if (
            "" in speakers["train"] | speakers["dev"]
            or speakers["train"] & speakers["dev"]
            or (len(speakers["train"]), len(speakers["dev"])) != (1, 2)
        ):
            raise ValueError("Expected one Train speaker and two disjoint Dev speakers")
        if {row["path"] for row in metadata["train"]} & {row["path"] for row in metadata["dev"]}:
            raise ValueError("Train and Dev share clips")
        return decoded


def prepare_labels(tokenizer, records):
    """Map normalized text through the active vocabulary, including glyph aliases."""
    vocab = tokenizer.encoder
    aliases = {}
    for token, index in vocab.items():
        if len(token) == 1 and len(normalized := normalize_text(token)) == 1:
            aliases.setdefault(normalized, set()).add(index)
    if tokenizer.unk_token_id is None or tokenizer.unk_token_id == tokenizer.pad_token_id:
        raise ValueError("MMS requires a non-blank unknown token for uncovered characters")
    delimiter = vocab[tokenizer.word_delimiter_token]
    unknown = Counter()
    aliased = Counter()
    labels = []
    for row, _, _ in records:
        ids = []
        for char in normalize_text(row["sentence"]):
            if char == " ":
                token_id = delimiter
            elif char in vocab:
                token_id = vocab[char]
            elif len(aliases.get(char, ())) == 1:
                token_id = next(iter(aliases[char]))
                aliased[char] += 1
            else:
                token_id = tokenizer.unk_token_id
                unknown[char] += 1
            ids.append(token_id)
        if not ids or tokenizer.pad_token_id in ids or all(i == tokenizer.unk_token_id for i in ids):
            raise ValueError(f"Unusable CTC transcript for {row['path']!r}")
        labels.append(ids)
    return labels, {
        "target_tokens": sum(map(len, labels)), "unknown_characters": dict(unknown),
        "normalized_aliases": dict(aliased),
    }


def ctc_minimum_frames(ids):
    return len(ids) + sum(left == right for left, right in zip(ids, ids[1:]))


def collate(processor, waveforms, labels):
    inputs = processor(
        waveforms, sampling_rate=SAMPLE_RATE, padding=True,
        return_attention_mask=True, return_tensors="pt",
    )
    targets = processor.tokenizer.pad(
        [{"input_ids": ids} for ids in labels], padding=True, return_tensors="pt"
    )
    inputs["labels"] = targets["input_ids"].masked_fill(targets["attention_mask"].ne(1), -100)
    return inputs


def trainable_adapter(model):
    # This is the exact parameter map used by load_adapter in pinned Transformers.
    parameters = model._get_adapters()
    if not {"lm_head.weight", "lm_head.bias"} < parameters.keys():
        raise RuntimeError("The loaded MMS model must expose attention adapters and a CTC head")
    model.requires_grad_(False)
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    actual = {name for name, value in model.named_parameters() if value.requires_grad}
    if actual != parameters.keys():
        raise RuntimeError("Unexpected MMS trainable parameters")
    return parameters


def optimizer_groups(order, accumulation=ACCUMULATION):
    for start in range(0, len(order), accumulation):
        yield order[start:start + accumulation]


def predictions_for(recognizer, records):
    recognizer.model.eval()
    return [
        prediction_row(index, row, duration, recognizer.transcribe(waveform))
        for index, (row, waveform, duration) in enumerate(records, start=1)
    ]


def rates_for(rows):
    return corpus_error_rates(
        (row["reference"] for row in rows), (row["prediction"] for row in rows)
    )


def verify_e0(initial, baseline):
    expected = {row["clip_id"]: row for row in baseline}
    actual = {row["clip_id"]: row for row in initial}
    if len(expected) != len(baseline) or len(actual) != len(initial) or expected.keys() != actual.keys():
        raise ValueError("E0 and E1 must contain the same unique Dev clips")
    for clip, row in actual.items():
        for field in ("client_id", "reference", "prediction"):
            if row[field] != expected[clip][field]:
                raise ValueError(f"Initial MMS differs from E0 at {clip!r} ({field})")


def load_e0(folder):
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    if config["model"] != MODEL_ID or config["adapter"] != ADAPTER or config["limit"] is not None:
        raise ValueError("Provide the original full E0 MMS run")
    with (folder / "dev_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rates = rates_for(rows)
    if len(rows) != SIZES["dev"] or (round(rates.wer * 100, 2), round(rates.cer * 100, 2)) != (61.66, 14.19):
        raise ValueError("E0 Dev CSV does not reproduce the stated 61.66% WER and 14.19% CER")
    return config["revision"], rows, rates


def load_oral_training(archive, manifest, root):
    from .oral_review import file_hash, read_csv, read_json

    metadata = manifest.with_name("dataset.json")
    stats = read_json(metadata)
    if file_hash(archive) != stats["archive_sha256"] or file_hash(manifest) != stats["train_sha256"]:
        raise ValueError("E2 archive or training manifest differs from the audited data")
    records = []
    for row in read_csv(manifest):
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != row["audio_sha256"]:
            raise ValueError(f"Invalid oral audio: {row['path']}")
        audio, seconds = decode_audio(path.read_bytes())
        records.append((row, audio, seconds))
    if len(records) != stats["oral_train"]["segments"] or not records:
        raise ValueError("Unexpected oral training sample count")
    return records, {
        "oral_release_sha256": stats["oral_release_sha256"], "oral_train_sha256": stats["train_sha256"],
        "archive_sha256": stats["archive_sha256"], "oral_metadata_sha256": file_hash(metadata),
        "oral_train_segments": len(records), "oral_usage_rights": stats["usage_rights"],
    }


def run_experiment(archive, e0_dir, output, experiment, device, *,
                   oral_manifest=None, oral_root=None, cache_dir=None, e2_config=None):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import get_linear_schedule_with_warmup, set_seed

    e3 = experiment.startswith("e3.")
    with_oral = experiment == "e2" or e3
    reference_revision, baseline, baseline_rates = load_e0(e0_dir)
    data = load_audio_splits(archive)
    dataset_versions = {}
    if with_oral:
        oral, dataset_versions = load_oral_training(archive, oral_manifest, oral_root)
        cv_count = len(data["train"])
        data["train"].extend(oral)
    weights = source_weights(cv_count, len(oral)) if experiment == "e3.3" else (1., 1.)
    set_seed(SEED)
    torch.backends.cudnn.benchmark = False
    recognizer = MMSRecognizer(device, reference_revision)
    model = recognizer.model
    initial = predictions_for(recognizer, data["dev"])
    verify_e0(initial, baseline)
    print(f"E0 parity verified for {len(initial)} Dev clips", flush=True)

    parameters = trainable_adapter(model)
    tokenizer = recognizer.processor.tokenizer
    train_labels, train_coverage = prepare_labels(tokenizer, data["train"])
    if with_oral:
        _, oral_coverage = prepare_labels(tokenizer, oral)
        if oral_coverage["unknown_characters"]:
            raise ValueError(f"Oral transcripts contain unknown MMS characters: {oral_coverage}")
    _, dev_coverage = prepare_labels(tokenizer, data["dev"])
    lengths = torch.tensor([len(wave) for _, wave, _ in data["train"]])
    output_lengths = model._get_feat_extract_output_lengths(lengths).tolist()
    for (row, _, _), labels, frames in zip(data["train"], train_labels, output_lengths, strict=True):
        if ctc_minimum_frames(labels) > frames:
            raise ValueError(f"{row['path']}: target cannot align to {frames} CTC frames")
    coverage = {"train": train_coverage, "dev": dev_coverage}
    print(f"Coverage: {json.dumps(coverage, ensure_ascii=False)}", flush=True)
    print(f"Trainable parameters: {sum(p.numel() for p in parameters.values()):,}", flush=True)

    smoke = experiment == "smoke"
    epochs = 1 if smoke else EPOCHS
    total_steps = 1 if smoke else epochs * ceil(len(train_labels) / ACCUMULATION)
    warmup_steps = 0 if smoke else ceil(WARMUP * total_steps)
    # Keep CTC and the existing checkpoint in FP32 on T4.
    model.config.ctc_zero_infinity = False
    model.config.ctc_loss_reduction = "mean"
    model.config.apply_spec_augment = False
    model.config.layerdrop = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(parameters.values(), lr=RATES[experiment], weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    if recognizer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(recognizer.device)
    config = {
        "experiment": experiment, "model": MODEL_ID, "adapter": ADAPTER,
        "revision": recognizer.revision, "e0_dir": str(e0_dir.resolve()),
        "archive": str(archive.resolve()), "seed": SEED, "device": str(recognizer.device),
        "gpu": torch.cuda.get_device_name(recognizer.device) if recognizer.device.type == "cuda" else None,
        "sample_rate": SAMPLE_RATE, "dtype": "float32", "optimizer": "AdamW",
        "weight_decay": 0.01, "learning_rate": RATES[experiment], "epochs_max": epochs,
        "batch_size": 1, "gradient_accumulation": ACCUMULATION, "warmup_ratio": WARMUP,
        "warmup_steps": warmup_steps, "early_stopping_patience": PATIENCE,
        "selection_metric": "dev_wer", "split_sizes": {key: len(rows) for key, rows in data.items()},
        "ctc_reduction": "mean", "spec_augment": False, "layerdrop": 0.0,
        "gradient_checkpointing": "non_reentrant", "max_grad_norm": 1.0,
        "trainable_parameter_count": sum(p.numel() for p in parameters.values()),
        "trainable_parameter_names": sorted(parameters), "tokenizer_coverage": coverage,
        "e0_dev_wer": baseline_rates.wer, "e0_dev_cer": baseline_rates.cer,
        "versions": {"python": python_version(), "cuda": torch.version.cuda, **{
            name: version(name) for name in (
                "torch", "transformers", "huggingface-hub", "safetensors",
                "numpy", "soundfile", "scipy", "matplotlib",
            )
        }},
    }
    if with_oral:
        from .tracking import code_version

        config.update(dataset_versions, code_sha256=code_version())
    if e3:
        from .oral_review import file_hash, read_json, write_atomic, write_json

        reference = read_json(e2_config)
        compare = ("model", "adapter", "revision", "seed", "sample_rate", "dtype", "optimizer",
                   "weight_decay", "epochs_max", "batch_size", "gradient_accumulation", "warmup_ratio",
                   "early_stopping_patience", "selection_metric", "ctc_reduction", "spec_augment",
                   "layerdrop", "gradient_checkpointing", "max_grad_norm", "trainable_parameter_names")
        for key in compare:
            if config[key] != reference[key]:
                raise ValueError(f"E3 settings differ from E2: {key}")
        if RATES["e3.1"] != reference["learning_rate"] or config["archive_sha256"] != reference["archive_sha256"]:
            raise ValueError("E3 baseline LR or Common Voice archive differs from E2")
        config.update(e2_config_sha256=file_hash(e2_config), planned_steps=total_steps,
                      ctc_source_weights=dict(common_voice=weights[0], oral=weights[1]))
    output.mkdir(parents=True, exist_ok=e3)
    checkpoint = output / "best_checkpoint"
    checkpoint.mkdir(exist_ok=e3)
    resume_path = output / "resume.pt"
    config_path = output / ("training_config.json" if e3 else "run_config.json")
    if e3:
        if (output / "complete.json").is_file():
            raise FileExistsError(f"Completed run: {output}")
        if config_path.is_file() and resume_identity(read_json(config_path)) != resume_identity(config):
            raise ValueError("Resume configuration differs from the original E3 run")
        write_json(config_path, config)
    else:
        save_json(config_path, config)
    save_json(output / "validation.json", {"initial_e0_exact_matches": len(initial)})
    before = {name: p.detach().cpu().clone() for name, p in parameters.items()} if smoke else {}
    step_history, epoch_history = [], []
    best_wer, best_epoch, stale = float("inf"), None, 0
    started = perf_counter()
    generator = torch.Generator().manual_seed(SEED)
    best_weights = None
    elapsed = 0.
    if e3 and resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume_identity(state["config"]) != resume_identity(config):
            raise ValueError("Resume checkpoint configuration mismatch")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(state["current"][name])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        generator.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if recognizer.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], recognizer.device)
        step_history, epoch_history = state["history"]
        best_weights, best_wer, best_epoch, stale = state["best"]
        elapsed = state["elapsed"]
        del state
    first_epoch = len(epoch_history) + 1 if stale < PATIENCE else epochs + 1
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        order = torch.randperm(len(train_labels), generator=generator).tolist()
        if smoke:
            order = order[:ACCUMULATION]
        losses = []
        for group in optimizer_groups(order):
            optimizer.zero_grad(set_to_none=True)
            group_losses = []
            lr = optimizer.param_groups[0]["lr"]
            for index in group:
                row, waveform, _ = data["train"][index]
                batch = collate(recognizer.processor, [waveform], [train_labels[index]])
                loss = model(**batch.to(recognizer.device)).loss
                value = loss.detach().item()
                if not isfinite(value):
                    raise RuntimeError(f"Non-finite CTC loss at {row['path']}")
                weight = weights[int(index >= cv_count)] if with_oral else 1.
                (loss * weight / len(group)).backward()
                group_losses.append(value * weight)
            torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
            if smoke:
                updated_groups = {
                    "head" if name.startswith("lm_head.") else "adapter"
                    for name, parameter in parameters.items()
                    if parameter.grad is not None and torch.count_nonzero(parameter.grad).item()
                }
                if updated_groups != {"adapter", "head"}:
                    raise RuntimeError("CTC did not produce nonzero gradients for both adapter and head")
            optimizer.step()
            schedule.step()
            losses.extend(group_losses)
            step_history.append({
                "step": len(step_history) + 1, "epoch": epoch,
                "training_loss": sum(group_losses) / len(group_losses), "learning_rate": lr,
            })
        dev_predictions = predictions_for(recognizer, data["dev"])
        rates = rates_for(dev_predictions)
        epoch_log = {"epoch": epoch, "training_loss": sum(losses) / len(losses),
                     "dev_wer": rates.wer, "dev_cer": rates.cer}
        epoch_history.append(epoch_log)
        print(json.dumps(epoch_log), flush=True)
        if rates.wer < best_wer:
            best_wer, best_epoch, stale = rates.wer, epoch, 0
            selected = {name: p.detach().cpu().contiguous().clone() for name, p in parameters.items()}
            if e3:
                best_weights = selected
            else:
                save_file(selected, checkpoint / ADAPTER_FILE)
                save_json(checkpoint / "selection.json", epoch_log)
        else:
            stale += 1
        if e3:
            state = {
                "config": config, "history": (step_history, epoch_history),
                "current": {name: p.detach().cpu() for name, p in parameters.items()},
                "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                "shuffle_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(recognizer.device)
                if recognizer.device.type == "cuda" else None,
                "best": (best_weights, best_wer, best_epoch, stale),
                "elapsed": elapsed + perf_counter() - started,
            }
            write_atomic(resume_path, lambda path: torch.save(state, path))
            del state
        save_json(output / "history.json", {"steps": step_history, "epochs": epoch_history})
        if stale >= PATIENCE:
            break
    training_seconds = elapsed + perf_counter() - started
    if e3:
        write_atomic(checkpoint / ADAPTER_FILE, lambda path: save_file(best_weights, path))
        write_json(checkpoint / "selection.json", epoch_history[best_epoch - 1])
        write_json(output / "history.json", {"steps": step_history, "epochs": epoch_history})

    saved = load_file(checkpoint / ADAPTER_FILE)
    if saved.keys() != parameters.keys():
        raise RuntimeError("Saved adapter does not contain exactly the expected parameters")
    if smoke:
        changed = {name for name, tensor in saved.items() if not torch.equal(before[name], tensor)}
        updated_head = sum(name.startswith("lm_head.") for name in changed)
        updated_adapter = len(changed) - updated_head
        if not updated_adapter or not updated_head:
            raise RuntimeError("The smoke optimizer step must update both adapter and CTC head tensors")
        # Restore the original parameters first so the reload check exercises a changed model.
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(before[name])
    model.load_state_dict(saved, strict=False)
    if not all(torch.equal(p.detach().cpu(), saved[name]) for name, p in parameters.items()):
        raise RuntimeError("Adapter reload verification failed")
    final = predictions_for(recognizer, data["dev"])
    if rates_for(final).wer != best_wer:
        raise RuntimeError("Reloaded adapter did not reproduce its selected Dev WER")
    if smoke:
        verify_e0(final, dev_predictions)
        save_json(output / "validation.json", {
            "initial_e0_exact_matches": len(initial), "finite_loss": True,
            "updated_parameter_tensors": len(changed), "updated_adapter_tensors": updated_adapter,
            "updated_head_tensors": updated_head, "reload_exact_matches": len(final),
        })
    config.update({
        "best_epoch": best_epoch, "steps_completed": len(step_history),
        "training_seconds_including_epoch_evaluation": training_seconds,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(recognizer.device)
        if recognizer.device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(recognizer.device)
        if recognizer.device.type == "cuda" else None,
    })
    write_results(output, {"dev": final}, config)
    if experiment == "e2":
        from .ctc_cache import greedy_rows, read_logits

        cache = read_logits(cache_dir, archive, output, "dev", recognizer=recognizer, records=data["dev"])
        verify_e0(greedy_rows(cache), final)
    if e3:
        write_json(output / "complete.json", {"best_epoch": best_epoch, "steps": len(step_history)})
        resume_path.unlink(missing_ok=True)


def resume_identity(config):
    return {key: value for key, value in config.items() if key != "gpu"}


def source_weights(cv_count, oral_count):
    mean = (2 * cv_count + oral_count) / (cv_count + oral_count)
    return 2 / mean, 1 / mean


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tune the pretrained MMS oss adapter")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--e0-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--experiment", required=True, choices=RATES)
    parser.add_argument("--device", default="cuda")
    for name in ("oral-manifest", "oral-root", "cache-dir", "e2-config"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and not args.experiment.startswith("e3."):
        parser.error(f"Output directory already exists: {args.output_dir}")
    options = vars(args)
    extra = {key: options[key] for key in ("oral_manifest", "oral_root", "cache_dir", "e2_config")}
    if args.experiment == "e2" and any(extra[key] is None for key in ("oral_manifest", "oral_root", "cache_dir")):
        parser.error("E2 requires --oral-manifest, --oral-root and --cache-dir")
    if args.experiment.startswith("e3.") and any(
        extra[key] is None for key in ("oral_manifest", "oral_root", "e2_config")
    ):
        parser.error("E3 requires --oral-manifest, --oral-root and --e2-config")
    run_experiment(args.archive, args.e0_dir, args.output_dir, args.experiment, args.device, **extra)


if __name__ == "__main__":
    main()
