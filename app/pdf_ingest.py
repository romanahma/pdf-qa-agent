
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.config import UPLOAD_DIR


def extract_pdf_pages(pdf_path: Path) -> dict[str, Any]:
    """
    Extract text from every page of a PDF.
    Preserve filename and original page number.
    """

    reader = PdfReader(str(pdf_path), strict=False)

    # Check whether PDF is password protected
    if reader.is_encrypted:
        raise ValueError("This PDF is password protected.")

    page_records = []
    scanned_pages = []

    # Process each PDF page separately
    for page_number, page in enumerate(reader.pages, start=1):

        # Extract text from current page
        extracted_text = page.extract_text() or ""

        # Remove unnecessary spaces at the beginning/end
        clean_text = extracted_text.strip()

        # Detect pages without extractable text
        if not clean_text:
            scanned_pages.append(page_number)

        # Store page content and metadata
        page_record = {
            "document_title": pdf_path.stem,
            "source": pdf_path.name,
            "page_number": page_number,
            "text": clean_text,
            "has_text": bool(clean_text)
        }

        page_records.append(page_record)

    return {
        "pages": page_records,
        "total_pages": len(reader.pages),
        "scanned_pages": scanned_pages
    }


def extract_all_pdfs(
    upload_dir: Path | None = None
) -> list[dict[str, Any]]:

    if upload_dir is None:
        upload_dir = UPLOAD_DIR

    # Ensure upload directory exists
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Find all PDF files (including .PDF extensions)
    pdf_files = sorted(
        file for file in upload_dir.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        print("No PDF files found!")
        print(f"Please add PDFs to: {upload_dir}")
        return []

    all_page_records = []

    # Process each PDF
    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        try:
            result = extract_pdf_pages(pdf_path)

            all_page_records.extend(result["pages"])

            print(f"Total pages: {result['total_pages']}")
            print(f"Extracted pages: {sum(p['has_text'] for p in result['pages'])}")

            if result["scanned_pages"]:
                print(
                    "Pages without extractable text:",
                    result["scanned_pages"]
                )

        except Exception as error:
            print(f"Could not process {pdf_path.name}: {error}")

    return all_page_records


def main():

    print("=" * 50)
    print("PDF INGESTION STARTED")
    print("=" * 50)

    pages = extract_all_pdfs()

    if not pages:
        print("\nNo page records were extracted.")
        return

    print("\nEXTRACTED TEXT PREVIEW")
    print("=" * 50)

    for page in pages:

        if not page["has_text"]:
            continue

        print(f"\nDocument: {page['source']}")
        print(f"Page number: {page['page_number']}")

        # Show first 400 characters
        preview = page["text"][:400]

        print("Text:")
        print(preview)

        print("-" * 50)

    print("\nPDF INGESTION COMPLETED")
    print(f"Total page records: {len(pages)}")


if __name__ == "__main__":
    main()
