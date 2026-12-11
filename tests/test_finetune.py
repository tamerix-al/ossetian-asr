import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ossetian_asr import e1_plots
from ossetian_asr.finetune import (
    collate, ctc_minimum_frames, optimizer_groups, prepare_labels, trainable_adapter,
    verify_e0,
)


def test_training_labels_preserve_vocab_and_report_unknown():
    vocab = {"<pad>": 0, "<unk>": 1, "|": 2, "æ": 3, "а": 4}
    tokenizer = SimpleNamespace(encoder=vocab, unk_token_id=1, pad_token_id=0,
                                word_delimiter_token="|")
    rows = [({"path": "clip.mp3", "sentence": "Æӕ А3"}, None, None)]
    labels, coverage = prepare_labels(tokenizer, rows)
    assert labels == [[3, 3, 2, 4, 1]]
    assert coverage == {
        "target_tokens": 5, "unknown_characters": {"3": 1}, "normalized_aliases": {"ӕ": 2}
    }
    assert "ӕ" not in vocab
    assert ctc_minimum_frames(labels[0]) == 6
    with pytest.raises(ValueError, match="clip.mp3"):
        prepare_labels(tokenizer, [({"path": "clip.mp3", "sentence": "3"}, None, None)])


def test_ctc_collator_masks_only_label_padding():
    class Tensor:
        def __init__(self, value):
            self.value = np.array(value)

        def ne(self, other):
            return self.value != other

        def masked_fill(self, mask, value):
            return np.where(mask, value, self.value)

    class Processor:
        tokenizer = SimpleNamespace(pad=lambda labels, **kwargs: {
            "input_ids": Tensor([[2, 3], [4, 0]]),
            "attention_mask": Tensor([[1, 1], [1, 0]]),
        })

        def __call__(self, waveforms, **kwargs):
            assert [len(w) for w in waveforms] == [4, 2]
            assert kwargs == {
                "sampling_rate": 16000, "padding": True, "return_attention_mask": True,
                "return_tensors": "pt",
            }
            return {"attention_mask": [[1, 1, 1, 1], [1, 1, 0, 0]]}

    batch = collate(Processor(), [[0] * 4, [0] * 2], [[2, 3], [4]])
    assert batch["labels"].tolist() == [[2, 3], [4, -100]]
    assert batch["attention_mask"][-1] == [1, 1, 0, 0]


def test_only_adapter_and_ctc_head_are_trainable():
    class Parameter:
        def requires_grad_(self, enabled):
            self.requires_grad = enabled

    class Model:
        backbone = Parameter()
        adapter = {"encoder.adapter.weight": Parameter(), "lm_head.weight": Parameter(),
                   "lm_head.bias": Parameter()}

        def _get_adapters(self):
            return self.adapter

        def named_parameters(self):
            return {**self.adapter, "encoder.weight": self.backbone}.items()

        def requires_grad_(self, enabled):
            for _, parameter in self.named_parameters():
                parameter.requires_grad_(enabled)

    model = Model()
    assert trainable_adapter(model) == model.adapter
    assert not model.backbone.requires_grad
    assert all(p.requires_grad for p in model.adapter.values())


def test_accumulation_keeps_last_partial_group():
    groups = list(optimizer_groups(list(range(414))))
    assert len(groups) == 52
    assert groups[-1] == list(range(408, 414))


def test_e0_comparison_checks_raw_predictions_by_clip():
    row = {"clip_id": "a", "client_id": "one", "reference": "ӕз", "prediction": "æз"}
    verify_e0([row], [row.copy()])
    with pytest.raises(ValueError, match="prediction"):
        verify_e0([{**row, "prediction": "ӕз"}], [row])


def test_speaker_wer_uses_summed_errors():
    rows = [
        {"reference": "ӕз", "prediction": "", "client_id": "one"},
        {"reference": "дӕ бон", "prediction": "дӕ бон", "client_id": "one"},
        {"reference": "ӕз", "prediction": "ӕз", "client_id": "two"},
    ]
    assert e1_plots.speaker_rates(rows) == {"one": 1 / 3, "two": 0}


def test_plots_can_be_recreated_from_saved_artifacts(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib.pyplot")
    rows = [
        {"reference": "ӕз", "prediction": "", "client_id": "one", "clip_id": "a"},
        {"reference": "ӕз", "prediction": "ӕз", "client_id": "two", "clip_id": "b"},
    ]
    monkeypatch.setattr(e1_plots, "load_e0", lambda _: ("commit", rows, e1_plots.rates_for(rows)))
    runs = {label: tmp_path / label for label in ("E1.1", "E1.2")}
    for folder in runs.values():
        folder.mkdir()
        history = {"steps": [{"step": 1, "training_loss": 2}],
                   "epochs": [{"epoch": 1, "dev_wer": 0, "dev_cer": 0}]}
        (folder / "history.json").write_text(json.dumps(history), encoding="utf-8")
        (folder / "metrics.json").write_text(json.dumps({"dev": {"wer": 0, "cer": 0}}), encoding="utf-8")
        with (folder / "dev_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**row, "prediction": row["reference"]} for row in rows)
    output = tmp_path / "plots"
    e1_plots.plot_results(tmp_path, runs, output)
    images = {path.name: path.read_bytes()[:8] for path in output.iterdir()}
    assert images == dict.fromkeys(
        ["train_loss.png", "dev_by_epoch.png", "final_comparison.png", "dev_wer_by_speaker.png"],
        b"\x89PNG\r\n\x1a\n",
    )
