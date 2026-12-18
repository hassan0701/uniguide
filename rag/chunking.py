import re
from pathlib import Path


def split_long_unit(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Fallback splitter for a single paragraph/line that exceeds chunk_size.
    Splits by sentences first, and by character window if a single sentence is still too long.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # If a single sentence is longer than chunk_size, slice it safely on word boundaries
        if len(sentence) > chunk_size:
            if current:
                pieces.append(current)
                current = ""

            start = 0
            step = max(1, chunk_size - chunk_overlap)
            while start < len(sentence):
                end = min(start + chunk_size, len(sentence))
                if end < len(sentence):
                    space_idx = sentence.rfind(" ", start, end)
                    if space_idx > start:
                        end = space_idx
                pieces.append(sentence[start:end].strip())
                if end >= len(sentence):
                    break
                start = max(start + 1, end - chunk_overlap)
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces


def split_section_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[str]:
    """
    Split a section's text into meaningful chunks while keeping lines
    (such as table rows or Q&A pairs) intact whenever possible.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    # Keep short sections intact as a single chunk
    if len(cleaned_text) <= chunk_size:
        return [cleaned_text]

    raw_lines = [line.strip() for line in cleaned_text.splitlines() if line.strip()]

    # Break down any individual line that is longer than chunk_size
    units = []
    for line in raw_lines:
        if len(line) <= chunk_size:
            units.append(line)
        else:
            units.extend(split_long_unit(line, chunk_size, chunk_overlap))

    chunks = []
    current_units = []
    current_len = 0

    for unit in units:
        extra_len = len(unit) + (1 if current_units else 0)  # +1 for newline

        if current_units and (current_len + extra_len > chunk_size):
            chunks.append("\n".join(current_units))

            # Build overlap from the end of the previous chunk
            overlap_units = []
            overlap_len = 0
            for prev_unit in reversed(current_units):
                added = len(prev_unit) + (1 if overlap_units else 0)
                if overlap_len + added <= chunk_overlap:
                    overlap_units.insert(0, prev_unit)
                    overlap_len += added
                else:
                    break

            current_units = overlap_units
            current_len = overlap_len

        current_units.append(unit)
        current_len += len(unit) + (1 if len(current_units) > 1 else 0)

    if current_units:
        chunks.append("\n".join(current_units))

    return chunks


def chunk_sections(
    sections: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[dict]:
    """
    Convert extracted document sections into a list of chunks with metadata.
    Each chunk contains: chunk_id, source, section, chunk_index, and text.
    """
    all_chunks = []
    chunk_counter = 0

    for sec in sections:
        source = sec["source"]
        section_name = sec["section"]
        section_text = sec["text"]

        text_parts = split_section_text(
            section_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for part in text_parts:
            all_chunks.append({
                "chunk_id": f"{source}::chunk_{chunk_counter}",
                "source": source,
                "section": section_name,
                "chunk_index": chunk_counter,
                "text": f"Section: {section_name}\n{part}"
            })
            chunk_counter += 1

    return all_chunks


# Quick standalone test
if __name__ == "__main__":
    from rag.document_loader import load_document

    sample_path = Path("data/UniGuide_Computer_Science_Student_Guide_Sample.docx")
    sections = load_document(sample_path)
    chunks = chunk_sections(sections, chunk_size=500, chunk_overlap=100)

    print(f"Sections loaded: {len(sections)}")
    print(f"Total chunks created: {len(chunks)}\n")

    for chunk in chunks:
        print(
            f"[{chunk['chunk_index']}] "
            f"Source: {chunk['source']} | "
            f"Section: {chunk['section']} | "
            f"Chars: {len(chunk['text'])}"
        )
        print(chunk["text"])
        print("-" * 60)