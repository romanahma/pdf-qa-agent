
from typing import Any

from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL


# ==========================================
# 1. PREPARE TEXT FOR EMBEDDINGS
# ==========================================

def prepare_embedding_text(
    chunk: dict[str, Any]
) -> str:
    """
    Add document and heading context before embedding.
    """

    document_title = chunk["document_title"]

    parent_heading = chunk.get(
        "parent_heading",
        "General"
    )

    section_heading = chunk.get(
        "section_heading",
        "General"
    )

    heading_path = chunk.get(
        "heading_path",
        "General"
    )

    content = chunk["text"]

    prepared_text = (
        f"Document: {document_title}\n"
        f"Parent Heading: {parent_heading}\n"
        f"Section Heading: {section_heading}\n"
        f"Heading Path: {heading_path}\n"
        f"Content: {content}"
    )

    return prepared_text


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding model loaded successfully!")

    print(f"Model: {EMBEDDING_MODEL}")

    print(f"Device: {model.device}")

    return model


# ==========================================
# 3. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(
    chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Generate embeddings and preserve chunk metadata.
    """

    if not chunks:

        print("No chunks available.")

        return []

    model = load_embedding_model()

    # Prepare contextual text
    texts = [
        prepare_embedding_text(chunk)
        for chunk in chunks
    ]

    print(
        f"\nGenerating embeddings for {len(texts)} chunks..."
    )

    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):

        record = chunk.copy()

        record["embedding"] = vector.tolist()

        record["embedding_model"] = EMBEDDING_MODEL

        record["embedding_text"] = prepare_embedding_text(chunk)

        embedded_chunks.append(record)

    print("\nEmbedding generation completed!")

    return embedded_chunks


# ==========================================
# 4. MAIN
# ==========================================

def main():

    from app.pdf_ingest import extract_all_pdfs
    from app.chunking import chunk_all_pages

    print("=" * 50)

    print("CONTEXTUAL EMBEDDING GENERATION")

    print("=" * 50)

    page_records = extract_all_pdfs()

    if not page_records:

        print("No extracted PDF pages found.")

        return

    chunks = chunk_all_pages(page_records)

    print(f"\nTotal chunks: {len(chunks)}")

    embedded_chunks = generate_embeddings(chunks)

    if not embedded_chunks:

        print("No embeddings generated.")

        return

    first_chunk = embedded_chunks[0]

    print("\nEMBEDDING RESULTS")

    print("=" * 50)

    print(f"Total embeddings: {len(embedded_chunks)}")

    print(f"Vector dimensions: {len(first_chunk['embedding'])}")

    print(f"Parent heading: {first_chunk['parent_heading']}")

    print(f"Section heading: {first_chunk['section_heading']}")

    print("\nFirst 10 vector values:")

    print(first_chunk["embedding"][:10])


if __name__ == "__main__":
    main()
