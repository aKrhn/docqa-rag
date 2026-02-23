from pathlib import Path

from .base import BaseParser
from .pdf_parser import PdfParser
from .docx_parser import DocxParser
from .text_parser import TextParser

_PARSERS: dict[str, type[BaseParser]] = {
    ".pdf": PdfParser,
    ".docx": DocxParser,
    ".txt": TextParser,
}


def get_parser(filename: str) -> BaseParser:
    ext = Path(filename).suffix.lower()
    parser_cls = _PARSERS.get(ext)
    if not parser_cls:
        raise ValueError(f"Unsupported file format: {ext}")
    return parser_cls()
