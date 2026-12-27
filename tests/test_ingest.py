import pytest

from preplens.ingest import build_records, chunk_text, find_files, parse_exam_tags, parse_front_matter


def test_chunk_text_overlaps_and_covers_everything():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_text(text, chunk_words=100, overlap=20)
    assert chunks[0].split()[0] == "w0"
    assert chunks[1].split()[0] == "w80"  # step = 100 - 20
    assert chunks[-1].split()[-1] == "w299"  # nothing lost at the end


def test_chunk_text_short_and_empty():
    assert chunk_text("") == []
    assert len(chunk_text("just a few words", chunk_words=100, overlap=10)) == 1


def test_chunk_text_exact_fit_does_not_duplicate():
    text = " ".join(f"w{i}" for i in range(100))
    assert len(chunk_text(text, chunk_words=100, overlap=20)) == 1


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=10, overlap=10)


def test_front_matter_is_parsed_and_removed():
    meta, body = parse_front_matter("---\nsubject: Polity\nsource: Notes\n---\nBody text here.")
    assert meta == {"subject": "Polity", "source": "Notes"}
    assert body == "Body text here."


def test_front_matter_absent_or_unclosed():
    assert parse_front_matter("No header here") == ({}, "No header here")
    meta, body = parse_front_matter("---\nsubject: Polity\nnever closed")
    assert meta == {} and "never closed" in body


def test_exam_tags():
    assert parse_exam_tags("UPSC, uppcs") == {"upsc", "uppcs"}
    assert parse_exam_tags("") == {"upsc", "uppcs"}


def test_build_records_uses_front_matter_and_stable_ids(tmp_path):
    doc = tmp_path / "polity_notes.md"
    doc.write_text(
        "---\nsubject: Polity\nsource: My notes\nexam: UPPCS\ndate: 2026-12-19\n---\n" + "word " * 50,
        encoding="utf-8",
    )
    records = build_records(doc, chunk_words=30, overlap=5)
    assert [r.id for r in records] == ["polity_notes-0000", "polity_notes-0001"]
    meta = records[0].metadata
    assert meta["subject"] == "Polity" and meta["source"] == "My notes"
    assert meta["exam_uppcs"] is True and meta["exam_upsc"] is False
    assert meta["as_of"] == "2026-12-19"


def test_find_files_skips_readme(tmp_path):
    (tmp_path / "README.md").write_text("ignore me", encoding="utf-8")
    (tmp_path / "notes.md").write_text("keep me", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"x")
    assert [p.name for p in find_files(tmp_path)] == ["notes.md"]
