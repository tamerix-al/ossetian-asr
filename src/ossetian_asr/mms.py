MODEL_ID = "facebook/mms-1b-all"
ADAPTER = "oss"
SAMPLE_RATE = 16_000


class MMSRecognizer:
    def __init__(self, device: str = "cuda", revision: str = "main"):
        try:
            import torch
            from huggingface_hub import HfApi
            from transformers import AutoProcessor, Wav2Vec2ForCTC
        except ImportError as error:
            raise RuntimeError("Install the project's ASR extra in the inference environment") from error

        self._torch = torch
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {device}. Use cpu, cuda or cuda:N.")
        if self.device.type == "cuda" and (
            not torch.cuda.is_available()
            or (self.device.index is not None and self.device.index >= torch.cuda.device_count())
        ):
            raise RuntimeError(f"CUDA device {device} is unavailable")

        self.revision = HfApi().model_info(MODEL_ID, revision=revision).sha
        if not self.revision:
            raise RuntimeError(f"Could not resolve model revision {revision!r}")
        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID, revision=self.revision, target_lang=ADAPTER
        )
        # Load the base checkpoint with its original head, then replace the
        # adapter and CTC head together using the published language weights.
        self.model, loading_info = Wav2Vec2ForCTC.from_pretrained(
            MODEL_ID, revision=self.revision, dtype=torch.float32,
            use_safetensors=True, output_loading_info=True,
        )
        problems = {key: value for key, value in loading_info.items() if value}
        if problems:
            raise RuntimeError(f"MMS base checkpoint did not load cleanly: {problems}")
        self.model.load_adapter(ADAPTER, revision=self.revision, use_safetensors=True)
        tokenizer = self.processor.tokenizer
        vocab = tokenizer.vocab[ADAPTER]
        head_size = self.model.lm_head.out_features
        if (
            self.model.target_lang != ADAPTER
            or tokenizer.target_lang != ADAPTER
            or tokenizer.encoder != vocab
            or sorted(vocab.values()) != list(range(head_size))
            or self.model.config.vocab_size != head_size
            or self.model.config.pad_token_id != tokenizer.pad_token_id
            or self.processor.feature_extractor.sampling_rate != SAMPLE_RATE
        ):
            raise RuntimeError("MMS adapter, CTC head and Ossetian tokenizer do not match")
        self.model.to(device=self.device, dtype=torch.float32)
        self.model.eval()

    def transcribe(self, waveform) -> str:
        inputs = self.processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {
            name: tensor.to(device=self.device, dtype=self.model.dtype)
            if tensor.is_floating_point()
            else tensor.to(device=self.device)
            for name, tensor in inputs.items()
        }
        with self._torch.inference_mode():
            token_ids = self.model(**inputs).logits.argmax(dim=-1)[0].cpu().tolist()
        return self.processor.decode(token_ids)
