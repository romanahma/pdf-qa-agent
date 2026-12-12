
from pathlib import Path

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder paths
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Create folders if they don't exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# AI model settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"

# Retrieval settings
TOP_K = 8

# ChromaDB settings
CHROMA_COLLECTION_NAME = "pdf_documents"
CHROMA_BATCH_SIZE = 100