from docx import Document

from .base import BaseParser, ParsedDocument


class DocxParser(BaseParser):
    def parse(self, file_path: str) -> ParsedDocument:
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        return ParsedDocument(
            text="\n\n".join(paragraphs),
            metadata={"paragraph_count": len(paragraphs), "format": "docx"},
        )
