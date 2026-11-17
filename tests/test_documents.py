from egra.documents import _windows


def test_chunking_uses_overlap():
    chunks = list(_windows("one two three four five six", size=4, overlap=1))
    assert chunks == ["one two three four", "four five six"]

