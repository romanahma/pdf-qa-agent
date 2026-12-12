
import re
from typing import Any

from app.pdf_ingest import extract_all_pdfs


# ==========================================
# CHUNK CONFIGURATION
# ==========================================

MAX_WORDS = 180
OVERLAP_WORDS = 30


# ==========================================
# 1. HEADING DETECTION
# ==========================================

def get_heading_level(line: str) -> int | None:
    """
    Identify headings and determine their hierarchy level.

    Level 1: Main chapter
    Level 2: Section
    Level 3+: Subsection
    """

    line = " ".join(line.split())

    if not line or len(line) > 120:
        return None

    # Ignore normal sentences
    if line.endswith((".", "?", "!", ";", ":")):
        return None

    # Chapter 1, Chapter 2, etc.
    if re.match(r"^chapter\s+\d+", line, re.IGNORECASE):
        return 1

    # Numbered headings: 2, 2.1, 2.1.1
    numbered = re.match(
        r"^(\d+(?:\.\d+)*)(?:\.|\s)\s*\S",
        line
    )

    if numbered:
        return numbered.group(1).count(".") + 1

    # Roman numeral or alphabetic headings
    if re.match(r"^(?:[IVXLC]+|[A-Z])\.\s+\S", line):
        return 1

    # Uppercase headings
    letters = [c for c in line if c.isalpha()]

    if letters:
        uppercase_ratio = (
            sum(c.isupper() for c in letters) / len(letters)
        )

        if uppercase_ratio >= 0.85 and len(letters) >= 3:
            return 1

    return None


# ==========================================
# 2. SPLIT LONG PARAGRAPHS
# ==========================================

def split_long_paragraph(
    paragraph: str,
    max_words: int = MAX_WORDS
) -> list[str]:
    """
    Split paragraphs into sentences.

    Very long sentences are split into smaller parts.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+",
        paragraph.strip()
    )

    units = []

    for sentence in sentences:

        words = sentence.split()

        if not words:
            continue

        if len(words) <= max_words:
            units.append(sentence)

        else:
            for start in range(0, len(words), max_words):

                part = words[start:start + max_words]

                units.append(" ".join(part))

    return units


# ==========================================
# 3. CREATE CHUNKS WITH OVERLAP
# ==========================================

def create_chunks_from_units(
    units: list[str],
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS
) -> list[str]:
    """
    Combine sentences into chunks.

    Maintain previous context using overlap.
    """

    if max_words <= 0 or overlap_words < 0:
        raise ValueError("Invalid chunk configuration.")

    if overlap_words >= max_words:
        raise ValueError(
            "OVERLAP_WORDS must be smaller than MAX_WORDS."
        )

    chunks = []
    current_units = []
    current_word_count = 0

    for unit in units:

        unit_word_count = len(unit.split())

        if not unit.strip():
            continue

        # Save current chunk before exceeding the limit
        if (
            current_units
            and current_word_count + unit_word_count > max_words
        ):

            chunks.append(" ".join(current_units))

            # Keep recent words as overlap
            previous_text = " ".join(current_units)
            previous_words = previous_text.split()

            overlap_text = previous_words[-overlap_words:]

            current_units = (
                [" ".join(overlap_text)]
                if overlap_text else []
            )

            current_word_count = len(overlap_text)

        current_units.append(unit)
        current_word_count += unit_word_count

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


# ==========================================
# 4. HEADING CONTEXT
# ==========================================

def update_heading_context(
    line: str,
    level: int,
    heading_stack: list[str]
):
    """
    Maintain parent and child heading hierarchy.
    """

    # Remove previous headings at the same or deeper level
    del heading_stack[level - 1:]

    # Add the new heading
    heading_stack.append(line)


def get_heading_metadata(
    heading_stack: list[str]
) -> dict[str, str]:
    """
    Convert heading hierarchy into metadata.
    """

    parent_heading = (
        heading_stack[0]
        if heading_stack else "General"
    )

    section_heading = (
        heading_stack[-1]
        if len(heading_stack) >= 2
        else "General"
    )

    return {
        "parent_heading": parent_heading,
        "section_heading": section_heading,
        "heading_path": " > ".join(heading_stack)
        if heading_stack else "General"
    }


# ==========================================
# 5. PROCESS ONE PAGE
# ==========================================

def chunk_page(
    page_record: dict[str, Any],
    heading_stack: list[str] | None = None
) -> list[dict[str, Any]]:
    """
    Process one PDF page.

    heading_stack is shared across pages to preserve
    parent headings.
    """

    if heading_stack is None:
        heading_stack = []

    text = page_record.get("text", "")

    if not text.strip():
        return []

    page_chunks = []

    paragraph_lines = []
    section_units = []

    current_metadata = get_heading_metadata(heading_stack)

    def flush_paragraph():

        if paragraph_lines:

            paragraph = " ".join(paragraph_lines)

            units = split_long_paragraph(paragraph)

            section_units.extend(units)

            paragraph_lines.clear()

    def flush_section():

        nonlocal section_units

        flush_paragraph()

        if not section_units:
            return

        chunks = create_chunks_from_units(section_units)

        for chunk_text in chunks:

            metadata = get_heading_metadata(heading_stack)

            # Remove repeated whitespace
            chunk_text = " ".join(chunk_text.split())

            if not chunk_text:
                continue

            page_chunks.append({

                "chunk_id": (
                    f"{page_record['source']}"
                    f"_page_{page_record['page_number']}"
                    f"_chunk_{len(page_chunks) + 1}"
                ),

                "document_title": page_record["document_title"],

                "source": page_record["source"],

                "page_number": int(page_record["page_number"]),

                "parent_heading": metadata["parent_heading"],

                "section_heading": metadata["section_heading"],

                "heading_path": metadata["heading_path"],

                "text": chunk_text,

                "word_count": len(chunk_text.split())
            })

        section_units = []

    for raw_line in text.splitlines():

        line = " ".join(raw_line.split())

        if not line:
            flush_paragraph()
            continue

        # Ignore table of contents title
        if line.casefold().strip(" :") in {
            "table of contents",
            "contents"
        }:
            flush_section()
            continue

        # Ignore TOC entries
        toc_pattern = (
            r"(?:\.{2,}|(?:\.\s*){3,}|…{2,})"
            r"\s*(?:\d+|[ivxlcdm]+)\s*$"
        )

        if re.search(toc_pattern, line, re.IGNORECASE):
            continue

        # Ignore standalone page numbers
        if re.fullmatch(
            r"(?:\d+|[ivxlcdm]+)",
            line,
            re.IGNORECASE
        ):
            continue

        level = get_heading_level(line)

        if level is not None:

            flush_section()

            update_heading_context(
                line,
                level,
                heading_stack
            )

        else:

            paragraph_lines.append(line)

    flush_section()

    return page_chunks


# ==========================================
# 6. PROCESS ALL PDF PAGES
# ==========================================

def chunk_all_pages(
    page_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Process all PDF pages.

    Preserve heading context across pages.
    Reset context when a new PDF begins.
    """

    all_chunks = []

    heading_stack = []
    current_source = None

    for page_record in page_records:

        source = page_record["source"]

        # Reset headings for a new document
        if source != current_source:

            heading_stack = []

            current_source = source

        chunks = chunk_page(
            page_record,
            heading_stack
        )

        all_chunks.extend(chunks)

    return all_chunks


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("IMPROVED PDF CHUNKING STARTED")
    print("=" * 60)

    page_records = extract_all_pdfs()

    if not page_records:

        print("No extracted PDF pages found.")

        return

    chunks = chunk_all_pages(page_records)

    print("\nCHUNKING RESULTS")
    print("=" * 60)

    print(f"Total PDF pages: {len(page_records)}")

    print(f"Total chunks: {len(chunks)}")

    if not chunks:

        print("No chunks generated.")

        return

    print("\nCHUNK PREVIEWS")
    print("=" * 60)

    for chunk in chunks[:5]:

        print(f"\nID: {chunk['chunk_id']}")

        print(f"Document: {chunk['document_title']}")

        print(f"Page: {chunk['page_number']}")

        print(f"Parent: {chunk['parent_heading']}")

        print(f"Section: {chunk['section_heading']}")

        print(f"Heading path: {chunk['heading_path']}")

        print(f"Words: {chunk['word_count']}")

        print(f"Text: {chunk['text'][:400]}")

        print("-" * 60)

    print("\nIMPROVED CHUNKING COMPLETED!")


if __name__ == "__main__":
    main()
