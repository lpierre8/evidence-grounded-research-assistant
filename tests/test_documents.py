from egra.documents import _windows, parse_upload


def test_chunking_uses_overlap():
    chunks = list(_windows("one two three four five six", size=4, overlap=1))
    assert chunks == ["one two three four", "four five six"]


def test_text_upload_is_parsed_in_memory():
    chunks = parse_upload("notes.txt", b"Evidence is retained without a temporary file.")
    assert len(chunks) == 1
    assert chunks[0].document == "notes.txt"
    assert chunks[0].page == 1
    assert "temporary file" in chunks[0].text

