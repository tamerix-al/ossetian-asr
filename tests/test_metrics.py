from itertools import combinations
from math import inf

import pytest

from ossetian_asr import ErrorRates, corpus_error_rates, phrase_error_rates


def test_phrase_metrics_normalize_both_inputs():
    assert phrase_error_rates("«ÆЗ»!", "\ufeffӕ\u200bз🙂") == ErrorRates(0, 0)


def test_phrase_metrics_distinguish_ossetian_letters():
    for reference, hypothesis in combinations("ӕаеё", 2):
        assert phrase_error_rates(reference, hypothesis) == ErrorRates(1, 1)


def test_phrase_metrics_count_character_substitution():
    assert phrase_error_rates("дæ бон", "дæ тон") == ErrorRates(1 / 2, 1 / 6)


def test_corpus_metrics_sum_counts_across_phrases():
    assert corpus_error_rates(["æз", "дæ бон"], ["", "дæ бон"]) == ErrorRates(
        1 / 3, 2 / 8
    )


def test_empty_references():
    assert corpus_error_rates([], []) == ErrorRates(0, 0)
    assert phrase_error_rates("", "") == ErrorRates(0, 0)
    assert phrase_error_rates("\u200b! ", "æз") == ErrorRates(inf, inf)
    assert corpus_error_rates(["", "…"], ["æз", ""]) == ErrorRates(inf, inf)
    assert corpus_error_rates(["", "æз"], ["дæ бон", "æз"]) == ErrorRates(2, 3)


def test_corpus_requires_equal_numbers_of_phrases():
    with pytest.raises(ValueError):
        corpus_error_rates(["æз"], [])
