from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    chunk_index: int
    start_char: int
    end_char: int


def recursive_split(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """Split text recursively: paragraphs -> sentences -> words."""
    if not text.strip():
        return []

    # Try splitting by paragraphs first
    segments = _split_by_separator(text, "\n\n")
    if len(segments) == 1 and len(segments[0]) > chunk_size:
        # Try sentences
        segments = _split_by_separator(text, ". ")
    if len(segments) == 1 and len(segments[0]) > chunk_size:
        # Try words
        segments = _split_by_separator(text, " ")

    # Merge small segments into chunks of ~chunk_size
    chunks: list[Chunk] = []
    current_text = ""
    current_start = 0
    char_pos = 0

    for segment in segments:
        if current_text and len(current_text) + len(segment) > chunk_size:
            chunks.append(Chunk(
                text=current_text.strip(),
                chunk_index=len(chunks),
                start_char=current_start,
                end_char=current_start + len(current_text),
            ))
            # Overlap: keep the tail of the current chunk
            overlap_text = current_text[-chunk_overlap:] if chunk_overlap > 0 else ""
            current_start = char_pos - len(overlap_text)
            current_text = overlap_text + segment
        else:
            if not current_text:
                current_start = char_pos
            current_text += segment

        char_pos += len(segment)

    # Don't forget the last chunk
    if current_text.strip():
        chunks.append(Chunk(
            text=current_text.strip(),
            chunk_index=len(chunks),
            start_char=current_start,
            end_char=current_start + len(current_text),
        ))

    return chunks


def _split_by_separator(text: str, separator: str) -> list[str]:
    parts = text.split(separator)
    # Re-attach separator to each part (except the last)
    result = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            result.append(part + separator)
        else:
            result.append(part)
    return [p for p in result if p.strip()]
