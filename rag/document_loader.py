import re
from pathlib import Path
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(doc: Document):
    """
    Yield paragraphs and tables in the exact order they appear
    in the DOCX document body.
    """
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def is_heading(paragraph: Paragraph) -> bool:
    """
    Check if a paragraph is a section heading either by its Word style
    or by a numbered heading pattern like '1. Program Overview'.
    """
    text = paragraph.text.strip()
    if not text:
        return False

    style_name = paragraph.style.name if paragraph.style else ""
    if style_name.startswith("Heading"):
        return True

    # Fallback: numbered headings such as "1. Program Overview"
    if (
        len(text) <= 80
        and not text.endswith((".", "?"))
        and re.match(r"^\d+\.\s+[A-Za-z]", text)
    ):
        return True

    return False


def format_table(table: Table) -> str:
    """
    Convert a DOCX table into self-contained lines using the header row.
    Example: 'Code: CS101 | Course: Intro to Programming | Credits: 3'
    """
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    if len(rows) == 1:
        return " | ".join(cell for cell in rows[0] if cell)

    headers = rows[0]
    formatted_rows = []

    for row in rows[1:]:
        pairs = []
        for header, value in zip(headers, row):
            if header and value:
                pairs.append(f"{header}: {value}")
            elif value:
                pairs.append(value)
        if pairs:
            formatted_rows.append(" | ".join(pairs))

    return "\n".join(formatted_rows)


def load_docx(file_path: str | Path) -> list[dict]:
    """
    Extract text and tables from a DOCX file grouped by section heading.
    Returns a list of dicts: [{"source": ..., "section": ..., "text": ...}]
    """
    path = Path(file_path)
    doc = Document(path)
    source_name = path.name

    sections = []
    current_section = "Introduction"
    current_lines = []

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue

            if is_heading(block):
                # Save the previous section before starting a new one
                if current_lines:
                    sections.append({
                        "source": source_name,
                        "section": current_section,
                        "text": "\n".join(current_lines)
                    })
                    current_lines = []

                current_section = text
            else:
                current_lines.append(text)

        elif isinstance(block, Table):
            table_text = format_table(block)
            if table_text:
                current_lines.append(table_text)

    # Save the final section
    if current_lines:
        sections.append({
            "source": source_name,
            "section": current_section,
            "text": "\n".join(current_lines)
        })

    return sections


def load_txt(file_path: str | Path) -> list[dict]:
    """
    Extract text from a plain TXT file as a single section.
    """
    path = Path(file_path)
    text = path.read_text(encoding="utf-8").strip()

    if not text:
        return []

    return [{
        "source": path.name,
        "section": "Full Document",
        "text": text
    }]


def load_document(file_path: str | Path) -> list[dict]:
    """
    Load a supported document (.docx or .txt) and return structured sections.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".docx":
        return load_docx(path)
    elif suffix == ".txt":
        return load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .docx or .txt.")


# Quick standalone test
if __name__ == "__main__":
    sample_path = Path("data/UniGuide_Computer_Science_Student_Guide_Sample.docx")
    extracted_sections = load_document(sample_path)

    print(f"Total sections extracted: {len(extracted_sections)}\n")
    for idx, sec in enumerate(extracted_sections, start=1):
        print(f"--- [{idx}] Section: {sec['section']} ---")
        print(sec["text"][:250])
        print()