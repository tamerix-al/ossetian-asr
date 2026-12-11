import argparse
import csv
import json
from pathlib import Path

from .finetune import load_e0, rates_for


def speaker_rates(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["client_id"], []).append(row)
    return {speaker: rates_for(group).wer for speaker, group in sorted(groups.items())}


def plot_results(e0_dir, runs, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, baseline, e0 = load_e0(e0_dir)
    histories = {}
    final = {"E0": (e0.wer, e0.cer)}
    for label, folder in runs.items():
        histories[label] = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        dev = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["dev"]
        final[label] = (dev["wer"], dev["cer"])
    best = min(runs, key=lambda label: final[label][0])
    with (runs[best] / "dev_predictions.csv").open(newline="", encoding="utf-8") as stream:
        best_predictions = list(csv.DictReader(stream))
    for field in ("client_id", "reference"):
        if {row["clip_id"]: row[field] for row in baseline} != {
            row["clip_id"]: row[field] for row in best_predictions
        }:
            raise ValueError(f"{best} and E0 Dev predictions differ in {field}")
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(output_dir / name, dpi=160)
        plt.close(figure)

    figure, axis = plt.subplots()
    for label, history in histories.items():
        axis.plot([row["step"] for row in history["steps"]],
                  [row["training_loss"] for row in history["steps"]], label=label)
    axis.set(xlabel="Optimizer step", ylabel="Mean CTC loss")
    axis.legend()
    save(figure, "train_loss.png")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, (axis, metric) in enumerate(zip(axes, ("wer", "cer"), strict=True)):
        axis.axhline(100 * final["E0"][index], linestyle="--", color="gray", label="E0 Dev")
        for label, history in histories.items():
            epochs = history["epochs"]
            axis.plot([row["epoch"] for row in epochs],
                      [100 * row[f"dev_{metric}"] for row in epochs], "o-", label=label)
        axis.set(xlabel="Epoch", ylabel=f"Dev {metric.upper()} (%)")
        axis.legend()
    save(figure, "dev_by_epoch.png")

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for index, (axis, label) in enumerate(zip(axes, ("WER", "CER"), strict=True)):
        axis.bar(list(final), [100 * rates[index] for rates in final.values()])
        axis.set(ylabel=f"Dev {label} (%)")
    save(figure, "final_comparison.png")

    before, after = speaker_rates(baseline), speaker_rates(best_predictions)
    figure, axis = plt.subplots()
    indexes = list(range(len(before)))
    axis.bar([i - 0.18 for i in indexes], [100 * before[s] for s in before], width=0.36, label="E0")
    axis.bar([i + 0.18 for i in indexes], [100 * after[s] for s in before], width=0.36, label=best)
    axis.set_xticks(indexes, [f"{s[:8]}…" for s in before])
    axis.set(xlabel="Dev speaker (client_id prefix)", ylabel="Dev WER (%)")
    axis.legend()
    save(figure, "dev_wer_by_speaker.png")


def main():
    parser = argparse.ArgumentParser(description="Plot saved E0 and E1 results")
    for option in ("e0-dir", "e11-dir", "e12-dir", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    plot_results(args.e0_dir, {"E1.1": args.e11_dir, "E1.2": args.e12_dir}, args.output_dir)


if __name__ == "__main__":
    main()
