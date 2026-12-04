from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import inf

from .normalization import normalize_text


@dataclass(frozen=True)
class ErrorRates:
    wer: float
    cer: float


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for column, actual in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


def _phrase_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    reference_words = reference.split()
    return (
        _edit_distance(reference_words, hypothesis.split()),
        len(reference_words),
        _edit_distance(reference, hypothesis),
        len(reference),
    )


def _error_rate(errors: int, reference_length: int) -> float:
    if reference_length:
        return errors / reference_length
    return inf if errors else 0.0


def phrase_error_rates(reference: str, hypothesis: str) -> ErrorRates:
    """Calculate WER and CER for one aligned reference and hypothesis."""
    word_errors, words, char_errors, chars = _phrase_counts(reference, hypothesis)
    return ErrorRates(_error_rate(word_errors, words), _error_rate(char_errors, chars))


def corpus_error_counts(
    references: Iterable[str], hypotheses: Iterable[str]
) -> tuple[int, int, int, int]:
    """Return word errors, reference words, character errors and reference characters."""
    word_errors = words = char_errors = chars = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        phrase_word_errors, phrase_words, phrase_char_errors, phrase_chars = (
            _phrase_counts(reference, hypothesis)
        )
        word_errors += phrase_word_errors
        words += phrase_words
        char_errors += phrase_char_errors
        chars += phrase_chars
    return word_errors, words, char_errors, chars


def corpus_error_rates(
    references: Iterable[str], hypotheses: Iterable[str]
) -> ErrorRates:
    """Calculate WER and CER from summed counts across aligned phrases."""
    word_errors, words, char_errors, chars = corpus_error_counts(references, hypotheses)
    return ErrorRates(_error_rate(word_errors, words), _error_rate(char_errors, chars))
