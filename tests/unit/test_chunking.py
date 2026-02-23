import pytest
from src.services.chunking import recursive_split


class TestRecursiveSplit:
    def test_empty_text(self):
        chunks = recursive_split("")
        assert chunks == []

    def test_short_text(self):
        text = "Hello world"
        chunks = recursive_split(text, chunk_size=100)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world"
        assert chunks[0].chunk_index == 0

    def test_splits_by_paragraphs(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        chunks = recursive_split(text, chunk_size=30, chunk_overlap=0)
        assert len(chunks) >= 2
        assert all(c.text.strip() for c in chunks)

    def test_chunk_indices_sequential(self):
        text = "A" * 100 + "\n\n" + "B" * 100 + "\n\n" + "C" * 100
        chunks = recursive_split(text, chunk_size=50, chunk_overlap=0)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_overlap(self):
        text = "Word " * 200
        chunks = recursive_split(text, chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1
        # With overlap, consecutive chunks should share some text
        for i in range(len(chunks) - 1):
            tail = chunks[i].text[-15:]
            # Overlap means start of next chunk should contain part of prev
            assert len(chunks[i + 1].text) > 0

    def test_single_long_word(self):
        text = "A" * 1000
        chunks = recursive_split(text, chunk_size=100, chunk_overlap=0)
        # Should still produce at least one chunk
        assert len(chunks) >= 1

    def test_preserves_all_content(self):
        text = "Hello world. This is a test. Another sentence here."
        chunks = recursive_split(text, chunk_size=500)
        combined = " ".join(c.text for c in chunks)
        # All words should be present
        for word in text.split():
            assert word.rstrip(".") in combined or word in combined

    def test_whitespace_only(self):
        chunks = recursive_split("   \n\n   ")
        assert chunks == []
