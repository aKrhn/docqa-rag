import os
import tempfile

import pytest
from src.parsers.factory import get_parser
from src.parsers.text_parser import TextParser
from src.parsers.base import ParsedDocument


class TestTextParser:
    def test_parses_text_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello, this is a test document.")
            f.flush()
            parser = TextParser()
            result = parser.parse(f.name)
            assert result.text == "Hello, this is a test document."
            assert result.metadata["format"] == "txt"
        os.unlink(f.name)

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("")
            f.flush()
            parser = TextParser()
            result = parser.parse(f.name)
            assert result.text == ""
        os.unlink(f.name)


class TestParserFactory:
    def test_txt_parser(self):
        parser = get_parser("document.txt")
        assert isinstance(parser, TextParser)

    def test_pdf_parser(self):
        parser = get_parser("document.pdf")
        assert parser.__class__.__name__ == "PdfParser"

    def test_docx_parser(self):
        parser = get_parser("document.docx")
        assert parser.__class__.__name__ == "DocxParser"

    def test_unsupported_format(self):
        with pytest.raises(ValueError, match="Unsupported"):
            get_parser("document.xyz")

    def test_case_insensitive(self):
        parser = get_parser("DOCUMENT.TXT")
        assert isinstance(parser, TextParser)
