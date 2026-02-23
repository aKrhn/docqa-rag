from pypdf import PdfReader

from .base import BaseParser, ParsedDocument


class PdfParser(BaseParser):
    def parse(self, file_path: str) -> ParsedDocument:
        reader = PdfReader(file_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)

        return ParsedDocument(
            text="\n\n".join(pages),
            metadata={"page_count": len(reader.pages), "format": "pdf"},
        )
