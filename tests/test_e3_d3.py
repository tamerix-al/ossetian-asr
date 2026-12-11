import pytest

from ossetian_asr.d3_lm import heldout_index, overlaps
from ossetian_asr.e3_decode import select_acoustic
from ossetian_asr.finetune import optimizer_groups, source_weights
from ossetian_asr.oral_review import write_json


def test_e3_weighting_preserves_mean_weight_and_optimizer_steps():
    cv, oral = 414, 551
    cv_weight, oral_weight = source_weights(cv, oral)
    assert cv_weight == pytest.approx(2 * oral_weight)
    assert (cv * cv_weight + oral * oral_weight) / (cv + oral) == pytest.approx(1)
    groups = list(optimizer_groups(list(range(cv + oral))))
    assert len(groups) == 121
    assert len(groups[-1]) == 5


def test_d3_rejects_embedded_heldout_sentence_and_respects_word_boundaries():
    heldout = heldout_index({"мӕ зӕрдӕ", "уый"})
    assert overlaps(tuple("уыцы мӕ зӕрдӕ у".split()), heldout)
    assert overlaps(("уый",), heldout)
    assert not overlaps(("уый", "у"), heldout)
    assert not overlaps(tuple("мӕ зӕрдӕйӕ".split()), heldout)


def test_select_acoustic_uses_greedy_wer(tmp_path):
    for model, wer in (("e3.1", .51), ("e3.2", .53)):
        folder = tmp_path / model
        write_json(folder / "run_config.json", {"experiment": model})
        write_json(folder / "metrics.json", {"dev": {"wer": wer}})
        write_json(folder / "complete.json", {})
    assert select_acoustic(tmp_path, ("e3.2", "e3.1"))[0] == "e3.1"

def test_prepare_d3_deduplicates_sources_and_records_oov(tmp_path, monkeypatch):
    from ossetian_asr import d3_lm
    from ossetian_asr.oral_review import file_hash, read_json

    archive = tmp_path / "cv.tar"
    archive.write_bytes(b"fixture")
    wiki = tmp_path / "wiki.bz2"
    wiki.write_bytes(b"fixture")
    d2 = tmp_path / "d2"
    d2.mkdir()
    base = d2 / "cv_tatoeba.txt"
    base.write_text("мӕ зӕрдӕ\n", encoding="utf-8")
    alphabet = sorted(set("мӕ зӕрдӕ фӕндыр хъуыбады уый русскитет"))
    write_json(d2 / "texts.json", {
        "archive_sha256": file_hash(archive), "alphabet": alphabet,
        "texts": {"cv_tatoeba": {"sha256": file_hash(base)}},
    })
    monkeypatch.setattr(d3_lm, "load_common_voice", lambda _: ({
        "dev": [{"sentence": "уый"}], "test": [{"sentence": "хъуыбады"}],
    }, None))
    def oscar_then_timeout(*_):
        yield "https://example.org/a", "ф&aelig;ндыр. мӕ зӕрдӕ. уый.", "upstream"
        raise TimeoutError

    monkeypatch.setattr(d3_lm, "oscar_pages", oscar_then_timeout)
    monkeypatch.setattr(d3_lm, "lid_pages", lambda *_: iter([
        ("example", "фӕндыр хъуыбады.", "upstream"),
    ]))
    monkeypatch.setattr(d3_lm, "wiki_pages", lambda *_: iter([
        ("https://os.wikipedia.org/wiki/b", "фæндыр. русский текст.", "CC-BY-SA-4.0"),
    ]))
    output = tmp_path / "d3"
    stats = d3_lm.prepare(archive, d2, output, wiki)
    assert (output / "d3.txt").read_text(encoding="utf-8").splitlines() == [
        "фӕндыр", "мӕ зӕрдӕ", "фӕндыр хъуыбады",
    ]
    assert stats["sources"]["oscar"]["status"] == "partial"
    assert stats["sources"]["iron"]["status"] == "unavailable"
    assert stats["counts"]["iron"]["documents"] == 0
    assert stats["counts"]["oscar"]["heldout"] == 1
    assert stats["counts"]["oscar"]["sentences_input"] == 3
    assert stats["counts"]["oscar"]["retained"] == 2
    assert stats["counts"]["d2"]["duplicate"] == 1
    assert stats["counts"]["wikipedia"]["duplicate"] == 1
    assert stats["counts"]["wikipedia"]["language_filtered"] == 1
    assert stats["oov"]["test"]["rate"] == 0
    assert len(read_json(output / "attribution.json")) == 2
    assert read_json(output / "texts.json")["counts"] == stats["counts"]
