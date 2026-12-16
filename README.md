# PDF Question Answering System — Hybrid RAG

An AI-powered PDF Question Answering system that allows users to upload PDF documents and ask questions in natural language. It retrieves relevant document content using semantic and keyword search, reranks the results, and generates evidence-based answers with source citations.

## 1. Features

- Upload PDF documents through a REST API.
- Extract text from PDF pages.
- Split extracted text into manageable chunks.
- Generate vector embeddings.
- Store document chunks and metadata in ChromaDB.
- Perform hybrid retrieval using semantic search and BM25 keyword search.
- Rerank retrieved chunks using a Cross-Encoder.
- Generate answers using a locally hosted LLM through Ollama.
- Provide source citations with document and page information.
- Abstain when the documents do not contain sufficient evidence.
- List indexed documents and check API health.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| API framework | FastAPI |
| Vector database | ChromaDB |
| Embedding model | all-MiniLM-L6-v2 |
| Keyword retrieval | BM25 |
| Reranking | Cross-Encoder |
| LLM | Llama 3.2 (3B) |
| LLM runtime | Ollama |
| PDF extraction | PyPDF |
| Validation | Pydantic |
| API documentation | Swagger UI |

## 3. System Architecture

PDF Upload → Text Extraction → Text Chunking → Embedding Generation → ChromaDB Storage

User Question → Semantic Search + BM25 Search → Hybrid Retrieval → Cross-Encoder Reranking → Context Preparation → LLM Answer Generation → Citation Repair → Final Answer

## 4. Project Structure

```text
pdf-qa-agent/
│
├── app/
│   ├── api.py
│   ├── config.py
│   ├── pdf_ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   ├── rag.py
│   ├── main.py
│   └── evaluate.py
│
├── data/
│   └── uploads/
│
├── chroma_db/
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

### Create and activate environment

```bash
conda create -n pdf-rag python=3.11
conda activate pdf-rag
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Set up Ollama

Install Ollama, then download the model:

```bash
ollama pull llama3.2:3b
```

Ensure the Ollama service is running.

### Start the API

From the project root:

```bash
uvicorn app.api:app --reload --port 8001
```

Open Swagger UI:

```text
http://127.0.0.1:8001/docs
```

**Important:** The current API startup expects an existing, non-empty ChromaDB collection named `pdf_documents_v2`. Preserve the indexed database when setting up the project.

## 6. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Check API and database health |
| GET | `/documents` | List indexed PDFs |
| POST | `/upload` | Upload and index a PDF |
| POST | `/ask` | Ask a question about indexed PDFs |

### Example: Ask a question

Endpoint:

```text
POST /ask
```

Request:

```json
{
  "question": "What technical topics should candidates focus on for IT interviews?"
}
```

The response contains:
- The original question.
- The generated answer.
- Source citations.
- Document names and page numbers.
- Retrieved evidence and metadata.

## 7. Retrieval and Answer Generation

The system uses a hybrid retrieval approach:

1. Semantic search finds conceptually relevant chunks.
2. BM25 retrieves keyword-relevant chunks.
3. Hybrid retrieval combines the candidate results.
4. A Cross-Encoder reranks the candidates.
5. The highest-ranked evidence is passed to the LLM.
6. Citation repair adds source references to factual claims.

The system also supports abstention when the supplied documents do not provide sufficient information.

## 8. Evaluation Results

The current evaluation dataset contains 10 test cases covering:

- HQ employee sick leave.
- International employee sick leave.
- Paraphrased questions.
- Missing information and abstention.
- Employee insurance coverage.
- Citizenship exceptions.

| Evaluation metric | Result |
|---|---:|
| Retrieval evidence coverage | 9/9 |
| Answer checks | 10/10 |
| Answers with citations | 9/9 |

These are results from the current 10-case evaluation dataset, not a guarantee of production-level accuracy.

## 9. Current Database

The current indexed collection is `pdf_documents_v2`.

| Document | Chunks |
|---|---:|
| DKT Employee Handbook | 99 |
| Policy and Procedure Workbook | 62 |
| CMIT Interview Preparation Guide | 7 |
| **Total** | **168** |

## 10. Current Limitations and Future Improvements

- OCR support for scanned PDFs is not yet implemented.
- Retrieval and answer quality should be evaluated on a larger dataset.
- Citation validation can be improved to verify evidence entailment.
- Document-level filtering and deletion can be added.
- Authentication and user-level document access can be implemented.
- API health monitoring can include Ollama availability.
- Upload processing can be improved for larger files and partial-failure recovery.

## 11. Project Objective

The goal is to build a practical document question-answering system that combines traditional keyword retrieval, semantic search, neural reranking, and local LLM-based answer generation.

The system aims to provide relevant, traceable, and evidence-based answers while reducing unsupported responses.


## System Architecture

The following diagram illustrates the end-to-end workflow of the PDF RAG system, from document ingestion to question answering.

![PDF RAG System Architecture](docs/architecture.png)

**Architecture source:** [View Mermaid diagram](docs/architecture.mmd)
