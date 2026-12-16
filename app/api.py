import hashlib
from pathlib import Path
from uuid import uuid4
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import UPLOAD_DIR
from app.pdf_ingest import extract_pdf_pages
from app.chunking import chunk_all_pages
from app.embeddings import generate_embeddings
from app.vector_store import (
    get_chroma_collection,
    validate_embeddings,
    store_embeddings,
)
from app.retriever import (
    build_bm25_index,
    load_query_model,
    load_reranker,
)
from app.rag import answer_question


# ==========================================
# CONFIGURATION
# ==========================================

MAX_UPLOAD_SIZE = 25 * 1024 * 1024
ALLOWED_EXTENSION = ".pdf"

app = FastAPI(
    title="PDF RAG Question Answering API",
    description="Ask questions from uploaded PDF documents.",
    version="1.0.0",
)

pipeline_lock = Lock()


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 hash without loading the whole PDF into memory."""
    sha256 = hashlib.sha256()

    with file_path.open("rb") as pdf:
        for block in iter(lambda: pdf.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


# ==========================================
# REQUEST MODEL
# ==========================================

class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


# ==========================================
# APPLICATION STARTUP
# ==========================================

@app.on_event("startup")
def startup_event():

    print("\nInitializing PDF RAG API...")

    client, collection = get_chroma_collection()

    bm25, index_data = build_bm25_index(collection)

    embedding_model = load_query_model()

    reranker = load_reranker()

    app.state.client = client
    app.state.collection = collection
    app.state.bm25 = bm25
    app.state.index_data = index_data
    app.state.embedding_model = embedding_model
    app.state.reranker = reranker

    print("\nPDF RAG API is ready!")


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():

    return {
        "message": "PDF RAG API is running.",
        "docs": "/docs",
        "health": "/health",
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    try:
        collection = app.state.collection

        return {
            "status": "healthy",
            "database": "connected",
            "collection": collection.name,
            "total_chunks": collection.count(),
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error),
        )


# ==========================================
# PDF UPLOAD AND INDEXING
# ==========================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing.",
        )

    original_name = Path(file.filename).name

    if Path(original_name).suffix.lower() != ALLOWED_EXTENSION:
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename to avoid overwriting PDFs.
    safe_name = f"{uuid4().hex}_{original_name}"
    pdf_path = UPLOAD_DIR / safe_name

    total_size = 0

    try:

        # Save uploaded file safely with a size limit.
        with pdf_path.open("wb") as destination:

            while True:

                content = await file.read(1024 * 1024)

                if not content:
                    break

                total_size += len(content)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF exceeds the 25 MB upload limit.",
                    )

                destination.write(content)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty.",
            )

        # Run ingestion and indexing as one protected operation.
        with pipeline_lock:

            document_hash = calculate_file_hash(pdf_path)

            collection = app.state.collection

            existing_records = collection.get(
                include=["metadatas"]
            )

            existing_hashes = {
                metadata.get("document_hash")
                for metadata in existing_records.get("metadatas", [])
                if metadata.get("document_hash")
            }

            if document_hash in existing_hashes:
                raise HTTPException(
                    status_code=409,
                    detail="This exact PDF has already been uploaded."
                )

            extraction = extract_pdf_pages(pdf_path)

            page_records = extraction["pages"]

            text_pages = [
                page for page in page_records
                if page["has_text"]
            ]

            if not text_pages:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "No extractable text found. "
                        "This PDF may require OCR."
                    ),
                )

            chunks = chunk_all_pages(text_pages)

            if not chunks:
                raise HTTPException(
                    status_code=422,
                    detail="No usable text chunks were generated.",
                )

            embedded_chunks = generate_embeddings(chunks)

            for chunk in embedded_chunks:
                chunk["document_hash"] = document_hash

            validate_embeddings(embedded_chunks)

            store_embeddings(
                collection,
                embedded_chunks,
            )

            # Refresh keyword index after successful insertion.
            bm25, index_data = build_bm25_index(collection)

            app.state.bm25 = bm25
            app.state.index_data = index_data

        return {
            "status": "success",
            "message": "PDF uploaded and indexed successfully.",
            "filename": original_name,
            "stored_filename": safe_name,
            "total_pages": extraction["total_pages"],
            "text_pages": len(text_pages),
            "scanned_pages": extraction["scanned_pages"],
            "total_chunks": len(embedded_chunks),
            "database_total_chunks": collection.count(),
        }

    except HTTPException:
        if pdf_path.exists():
            pdf_path.unlink()
        raise

    except Exception as error:

        if pdf_path.exists():
            pdf_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {error}",
        )

    finally:
        await file.close()


# ==========================================
# ASK QUESTIONS
# ==========================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:

        result = answer_question(
            question=question,
            collection=app.state.collection,
            embedding_model=app.state.embedding_model,
            reranker=app.state.reranker,
            bm25=app.state.bm25,
            index_data=app.state.index_data,
        )

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"],
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {error}",
        )


# ==========================================
# LIST INDEXED DOCUMENTS
# ==========================================

@app.get("/documents")
def list_documents():

    try:

        collection = app.state.collection

        records = collection.get(
            include=["metadatas"]
        )

        documents = {}

        for metadata in records["metadatas"]:

            if not metadata:
                continue

            filename = metadata.get(
                "source",
                "Unknown",
            )

            if filename not in documents:

                documents[filename] = {
                    "filename": filename,
                    "document_title": metadata.get(
                        "document_title",
                        "Unknown",
                    ),
                    "chunks": 0,
                }

            documents[filename]["chunks"] += 1

        return {
            "total_documents": len(documents),
            "total_chunks": collection.count(),
            "documents": list(documents.values()),
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error),
        )