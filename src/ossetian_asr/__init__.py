"""Text normalization and evaluation for Ossetian ASR."""

from .metrics import ErrorRates, corpus_error_rates, phrase_error_rates
from .normalization import normalize_text

__all__ = ["ErrorRates", "corpus_error_rates", "normalize_text", "phrase_error_rates"]
