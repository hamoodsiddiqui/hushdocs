"""Page quality: repeated lines (watermarks) and low-text pages."""

from mcp_rag.ingestion.quality import LOW_TEXT_CHARS, check_pages, content, needs_ocr, repeated_lines

BODY = "Employees get 25 days of annual leave, booked in the HR portal before March. " * 3
MARK = "Downloaded from example.org"


def pages(*texts):
    return [{"source": "a.pdf", "page": i + 1, "text": t} for i, t in enumerate(texts)]


def test_line_on_most_pages_is_repeated():
    ps = pages(f"{MARK}\n{BODY}", f"{MARK}\nother text", MARK, "no mark here")
    assert repeated_lines(ps) == {MARK}


def test_short_documents_have_no_repeats():
    assert repeated_lines(pages(MARK, MARK)) == set()


def test_content_drops_repeated_lines_and_blanks():
    assert content(f"{MARK}\n\n  real line  \n", {MARK}) == "  real line  "


def test_watermark_only_pages_are_emptied_and_flagged():
    checked = check_pages(pages(MARK, MARK, MARK, f"{MARK}\n{BODY}"))

    assert [p["quality"] for p in checked] == ["low_text", "low_text", "low_text", "ok"]
    assert [p["text"] for p in checked[:3]] == ["", "", ""]
    assert checked[3]["text"] == f"{MARK}\n{BODY}"  # ok pages keep headers and marks
    assert needs_ocr(checked) == [1, 2, 3]


def test_short_unique_text_is_kept_but_flagged():
    checked = check_pages(pages("Chapter 3"))
    assert checked[0]["text"] == "Chapter 3" and checked[0]["quality"] == "low_text"


def test_threshold_is_content_length():
    checked = check_pages(pages("x" * LOW_TEXT_CHARS))
    assert checked[0]["quality"] == "ok"


def test_input_pages_are_not_changed():
    ps = pages(MARK, MARK, MARK)
    check_pages(ps)
    assert ps[0] == {"source": "a.pdf", "page": 1, "text": MARK}
