
import chromadb

from typing import Any

from app.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    CHROMA_BATCH_SIZE
)

from app.pdf_ingest import extract_all_pdfs
from app.chunking import chunk_all_pages
from app.embeddings import generate_embeddings


# ==========================================
# 1. CONNECT TO CHROMADB
# ==========================================

def get_chroma_client():

    print("\nConnecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    print("ChromaDB client connected!")

    return client


# ==========================================
# 2. PREPARE METADATA
# ==========================================

def prepare_metadata(
    chunk: dict[str, Any]
) -> dict[str, Any]:
    """
    Prepare metadata supported by ChromaDB.
    """

    return {

        "document_title": str(chunk["document_title"]),

        "document_hash": str(chunk.get("document_hash", "")),

        "source": str(chunk["source"]),

        "page_number": int(chunk["page_number"]),

        "parent_heading": str(
            chunk.get("parent_heading") or "General"
        ),

        "section_heading": str(
            chunk.get("section_heading") or "General"
        ),

        "heading_path": str(
            chunk.get("heading_path") or "General"
        ),

        "word_count": int(chunk["word_count"]),

        "embedding_model": str(chunk["embedding_model"])
    }


# ==========================================
# 3. VALIDATE EMBEDDINGS
# ==========================================

def validate_embeddings(
    embedded_chunks: list[dict[str, Any]]
):
    """
    Check data before database insertion.
    """

    if not embedded_chunks:

        raise ValueError("No embedded chunks available.")

    ids = set()

    for chunk in embedded_chunks:

        required_fields = [
            "chunk_id",
            "text",
            "embedding",
            "document_title",
            "source",
            "page_number",
            "word_count",
            "embedding_model"
        ]

        for field in required_fields:

            if field not in chunk:

                raise ValueError(
                    f"Missing required field: {field}"
                )

        chunk_id = chunk["chunk_id"]

        if chunk_id in ids:

            raise ValueError(
                f"Duplicate chunk ID: {chunk_id}"
            )

        ids.add(chunk_id)

        vector = chunk["embedding"]

        if len(vector) != 384:

            raise ValueError(
                f"Incorrect embedding dimensions: {len(vector)}"
            )

        if not all(
            isinstance(value, (int, float))
            for value in vector
        ):

            raise ValueError(
                f"Invalid embedding values: {chunk_id}"
            )

        if not chunk["text"].strip():

            raise ValueError(
                f"Empty chunk text: {chunk_id}"
            )

    print("\nEmbedding validation successful!")

    print(f"Validated records: {len(embedded_chunks)}")


# ==========================================
# 4. COLLECTION MANAGEMENT
# ==========================================

ACTIVE_COLLECTION_NAME = "pdf_documents_v2"


def get_chroma_collection():
    """
    Connect to the verified active collection.
    Does not create, delete, or modify any collection.
    """

    client = get_chroma_client()

    existing = client.list_collections()
    names = [
        item.name if hasattr(item, "name") else item
        for item in existing
    ]

    if ACTIVE_COLLECTION_NAME not in names:
        raise RuntimeError(
            f"Collection '{ACTIVE_COLLECTION_NAME}' not found. "
            "Run the database pipeline first."
        )

    collection = client.get_collection(
        name=ACTIVE_COLLECTION_NAME
    )

    total = collection.count()

    if total == 0:
        raise RuntimeError(
            f"Collection '{ACTIVE_COLLECTION_NAME}' is empty."
        )

    print(f"Active collection: {ACTIVE_COLLECTION_NAME}")
    print(f"Available records: {total}")

    return client, collection


def create_fresh_collection(client):
    """
    Create a new versioned collection.
    Never deletes or overwrites an existing collection.
    """

    existing = client.list_collections()
    names = [
        item.name if hasattr(item, "name") else item
        for item in existing
    ]

    if ACTIVE_COLLECTION_NAME in names:
        raise ValueError(
            f"{ACTIVE_COLLECTION_NAME} already exists. "
            "Stopping to protect existing data."
        )

    collection = client.create_collection(
        name=ACTIVE_COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}}
    )

    print(f"Created collection: {ACTIVE_COLLECTION_NAME}")
    return collection


def promote_staging_collection(client, staging_collection):
    """
    Verify the new collection without deleting or renaming anything.
    """

    if staging_collection.name != ACTIVE_COLLECTION_NAME:
        raise ValueError("Unexpected collection name.")

    total = staging_collection.count()

    if total == 0:
        raise ValueError("New collection is empty.")

    print("\nCollection verification successful.")
    print(f"Active collection: {ACTIVE_COLLECTION_NAME}")
    print(f"Verified records: {total}")
    print("Original pdf_documents remains untouched.")

    return staging_collection


# ==========================================
# 5. STORE EMBEDDINGS
# ==========================================

def store_embeddings(
    collection,
    embedded_chunks: list[dict[str, Any]]
):
    """
    Store embeddings, original content and metadata.
    """

    total_chunks = len(embedded_chunks)

    print(f"\nStoring {total_chunks} embeddings...")

    for start in range(
        0,
        total_chunks,
        CHROMA_BATCH_SIZE
    ):

        batch = embedded_chunks[
            start:start + CHROMA_BATCH_SIZE
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in batch
        ]

        documents = [
            chunk["text"]
            for chunk in batch
        ]

        embeddings = [
            chunk["embedding"]
            for chunk in batch
        ]

        metadatas = [
            prepare_metadata(chunk)
            for chunk in batch
        ]

        collection.upsert(

            ids=ids,

            embeddings=embeddings,

            documents=documents,

            metadatas=metadatas
        )

        print(
            f"Stored: {min(start + len(batch), total_chunks)}"
            f"/{total_chunks}"
        )

    print("\nAll embeddings stored successfully!")


# ==========================================
# 6. VERIFY DATABASE
# ==========================================

def verify_database(collection):

    print("\nDATABASE VERIFICATION")

    print("=" * 50)

    total_records = collection.count()

    print(f"Total records: {total_records}")

    results = collection.peek(limit=5)

    print("\nFIRST 5 RECORDS")

    for i, record_id in enumerate(results["ids"]):

        metadata = results["metadatas"][i]

        document = results["documents"][i]

        print(f"\nID: {record_id}")

        print(f"Source: {metadata['source']}")

        print(f"Page: {metadata['page_number']}")

        print(f"Parent: {metadata['parent_heading']}")

        print(f"Section: {metadata['section_heading']}")

        print(f"Heading path: {metadata['heading_path']}")

        print(f"Text: {document[:200]}")

        print("-" * 50)

    return total_records


# ==========================================
# 7. MAIN DATABASE PIPELINE
# ==========================================


def main():

    print("=" * 60)
    print("IMPROVED CHROMADB STORAGE PIPELINE")
    print("=" * 60)

    # STEP 1: Extract PDF pages
    page_records = extract_all_pdfs()

    if not page_records:
        print("No PDF pages found.")
        return

    # STEP 2: Create improved chunks
    chunks = chunk_all_pages(page_records)

    if not chunks:
        print("No chunks generated.")
        return

    print(f"\nTotal improved chunks: {len(chunks)}")

    # STEP 3: Generate contextual embeddings
    embedded_chunks = generate_embeddings(chunks)

    # STEP 4: Validate before touching old database
    validate_embeddings(embedded_chunks)

    # STEP 5: Connect to database
    client = get_chroma_client()

    # STEP 6: Create temporary collection
    collection = create_fresh_collection(client)

    # STEP 7: Store new records
    store_embeddings(collection, embedded_chunks)

    # STEP 8: Verify records
    total = verify_database(collection)

    # STEP 9: Check record count
    if total != len(embedded_chunks):
        raise ValueError("Database record count mismatch!")

    # STEP 10: Promote temporary collection
    promote_staging_collection(client, collection)


if __name__ == "__main__":
    main()
