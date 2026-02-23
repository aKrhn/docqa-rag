from .base import BaseParser, ParsedDocument


class TextParser(BaseParser):
    def parse(self, file_path: str) -> ParsedDocument:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        return ParsedDocument(
            text=text,
            metadata={"char_count": len(text), "format": "txt"},
        )
