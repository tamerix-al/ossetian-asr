import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ossetian_asr.mms import ADAPTER, MODEL_ID, MMSRecognizer


@pytest.fixture
def backend(monkeypatch):
    vocab = {"<pad>": 0, "ӕ": 1}
    tokenizer = SimpleNamespace(target_lang="oss", vocab={"oss": vocab}, encoder=vocab, pad_token_id=0)
    processor = SimpleNamespace(
        tokenizer=tokenizer, feature_extractor=SimpleNamespace(sampling_rate=16000)
    )
    model = Mock(
        target_lang=None,
        lm_head=SimpleNamespace(out_features=2),
        config=SimpleNamespace(vocab_size=2, pad_token_id=0),
    )

    def load_adapter(language, **kwargs):
        model.target_lang = language

    model.load_adapter.side_effect = load_adapter
    loading_info = {}
    processor_loader = Mock(return_value=processor)
    model_loader = Mock(return_value=(model, loading_info))
    dtype = object()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        device=lambda name: SimpleNamespace(type=name, index=None), float32=dtype,
    ))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=lambda *args, **kw: SimpleNamespace(sha="commit")),
    ))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=processor_loader),
        Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=model_loader),
    ))
    return model, tokenizer, loading_info, processor_loader, model_loader, dtype


def test_loads_ossetian_adapter_and_vocab_at_same_revision(backend):
    model, _, _, processor_loader, model_loader, dtype = backend
    recognizer = MMSRecognizer(device="cpu")
    processor_loader.assert_called_once_with(MODEL_ID, revision="commit", target_lang=ADAPTER)
    model_loader.assert_called_once_with(
        MODEL_ID, revision="commit", dtype=dtype, use_safetensors=True, output_loading_info=True,
    )
    model.load_adapter.assert_called_once_with(ADAPTER, revision="commit", use_safetensors=True)
    model.to.assert_called_once_with(device=recognizer.device, dtype=dtype)
    model.eval.assert_called_once()


def test_missing_base_weights_are_reported(backend):
    model, _, loading_info, *_ = backend
    loading_info["missing_keys"] = ["encoder.weight"]
    with pytest.raises(RuntimeError, match="encoder.weight"):
        MMSRecognizer(device="cpu")
    model.load_adapter.assert_not_called()


def test_mismatched_language_head_is_rejected(backend):
    model, *_ = backend
    model.lm_head.out_features = 3
    with pytest.raises(RuntimeError, match="tokenizer do not match"):
        MMSRecognizer(device="cpu")
    model.eval.assert_not_called()
