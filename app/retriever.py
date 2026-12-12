
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from app.config import EMBEDDING_MODEL, TOP_K
from app.vector_store import get_chroma_collection


# ==========================================
# RETRIEVAL SETTINGS
# ==========================================

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SEMANTIC_TOP_K = 30
BM25_TOP_K = 30
FINAL_TOP_K = TOP_K


# ==========================================
# TEXT TOKENIZATION
# ==========================================

def tokenize(text):
    """
    Convert text into lowercase word tokens.
    """

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )


# ==========================================
# LOAD MODELS
# ==========================================

def load_query_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding model loaded!")

    return model


def load_reranker():

    print("\nLoading Cross-Encoder reranker...")

    model = CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )

    print("Cross-Encoder loaded!")

    return model


# ==========================================
# BUILD BM25 INDEX
# ==========================================

def build_bm25_index(collection):

    print("\nBuilding BM25 keyword index...")

    records = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    ids = records["ids"]
    documents = records["documents"]
    metadatas = records["metadatas"]

    if not documents:
        raise ValueError("No documents found in ChromaDB.")

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    index_data = []

    for chunk_id, document, metadata in zip(
        ids,
        documents,
        metadatas
    ):

        index_data.append({
            "chunk_id": chunk_id,
            "text": document,
            "source": metadata.get("source", "Unknown"),
            "document_title": metadata.get(
                "document_title", "Unknown"
            ),
            "page_number": metadata.get("page_number", 0),
            "parent_heading": metadata.get(
                "parent_heading", "General"
            ),
            "section_heading": metadata.get(
                "section_heading", "General"
            ),
            "heading_path": metadata.get(
                "heading_path", "General"
            )
        })

    print(f"BM25 index created: {len(index_data)} documents")

    return bm25, index_data


# ==========================================
# QUERY EMBEDDING
# ==========================================

def embed_query(question, model):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    vector = model.encode(
        question.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return vector.tolist()


# ==========================================
# STEP 1: SEMANTIC SEARCH
# ==========================================

def semantic_search(
    question,
    collection,
    embedding_model,
    candidate_k=SEMANTIC_TOP_K
):

    total_records = collection.count()

    if total_records == 0:
        return []

    query_vector = embed_query(
        question,
        embedding_model
    )

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(candidate_k, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    candidates = []

    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        candidates.append({
            "chunk_id": chunk_id,
            "text": document,
            "source": metadata.get("source", "Unknown"),
            "document_title": metadata.get(
                "document_title", "Unknown"
            ),
            "page_number": metadata.get("page_number", 0),
            "parent_heading": metadata.get(
                "parent_heading", "General"
            ),
            "section_heading": metadata.get(
                "section_heading", "General"
            ),
            "heading_path": metadata.get(
                "heading_path", "General"
            ),
            "distance": float(distance),
            "bm25_score": None,
            "retrieval_methods": ["semantic"]
        })

    return candidates


# ==========================================
# STEP 2: BM25 KEYWORD SEARCH
# ==========================================

def keyword_search(
    question,
    bm25,
    index_data,
    candidate_k=BM25_TOP_K
):

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    candidates = []

    for index in ranked_indices[:candidate_k]:

        score = float(scores[index])

        if score <= 0:
            continue

        record = index_data[index]

        candidates.append({
            **record,
            "distance": None,
            "bm25_score": score,
            "retrieval_methods": ["bm25"]
        })

    return candidates


# ==========================================
# STEP 3: MERGE SEARCH RESULTS
# ==========================================

def hybrid_search(
    question,
    collection,
    embedding_model,
    bm25,
    index_data
):

    semantic_results = semantic_search(
        question,
        collection,
        embedding_model
    )

    keyword_results = keyword_search(
        question,
        bm25,
        index_data
    )

    merged = {}

    for chunk in semantic_results + keyword_results:

        chunk_id = chunk["chunk_id"]

        if chunk_id not in merged:

            merged[chunk_id] = chunk

        else:

            existing = merged[chunk_id]

            for method in chunk["retrieval_methods"]:

                if method not in existing["retrieval_methods"]:
                    existing["retrieval_methods"].append(method)

            if chunk["bm25_score"] is not None:
                existing["bm25_score"] = chunk["bm25_score"]

            if chunk["distance"] is not None:
                existing["distance"] = chunk["distance"]

    candidates = list(merged.values())

    print(f"\nSemantic candidates: {len(semantic_results)}")
    print(f"BM25 candidates: {len(keyword_results)}")
    print(f"Unique hybrid candidates: {len(candidates)}")

    return candidates


# ==========================================
# STEP 4: CROSS-ENCODER RERANKING
# ==========================================

def rerank_chunks(
    question,
    candidates,
    reranker,
    final_k=FINAL_TOP_K
):

    if not candidates:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    for chunk, score in zip(candidates, scores):

        chunk["rerank_score"] = float(score)

    ranked_chunks = sorted(
        candidates,
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    final_chunks = ranked_chunks[:final_k]

    for rank, chunk in enumerate(final_chunks, start=1):
        chunk["rank"] = rank

    return final_chunks


# ==========================================
# COMPLETE HYBRID RETRIEVAL PIPELINE
# ==========================================

def retrieve_chunks(
    question,
    collection,
    embedding_model,
    reranker,
    bm25,
    index_data,
    final_k=FINAL_TOP_K
):

    candidates = hybrid_search(
        question=question,
        collection=collection,
        embedding_model=embedding_model,
        bm25=bm25,
        index_data=index_data
    )

    final_chunks = rerank_chunks(
        question=question,
        candidates=candidates,
        reranker=reranker,
        final_k=final_k
    )

    print(f"Chunks after reranking: {len(final_chunks)}")

    return final_chunks


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(question, chunks):

    print("\n" + "=" * 70)
    print("HYBRID RETRIEVAL RESULTS")
    print("=" * 70)

    print(f"\nQuestion: {question}")

    if not chunks:
        print("\nNo relevant chunks found.")
        return

    for chunk in chunks:

        print("\n" + "-" * 70)

        print(f"Rank: {chunk['rank']}")
        print(f"Document: {chunk['document_title']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Section: {chunk['section_heading']}")

        print(f"Retrieval methods: {', '.join(chunk['retrieval_methods'])}")

        print(f"Reranker score: {chunk['rerank_score']:.4f}")

        if chunk["distance"] is not None:
            print(f"Semantic distance: {chunk['distance']:.4f}")

        if chunk["bm25_score"] is not None:
            print(f"BM25 score: {chunk['bm25_score']:.4f}")

        print("\nText:")
        print(chunk["text"])

    print("\n" + "=" * 70)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 70)
    print("PDF RAG - HYBRID RETRIEVAL SYSTEM")
    print("=" * 70)

    # Connect to the existing v2 collection.
    client, collection = get_chroma_collection()

    print(f"\nAvailable records: {collection.count()}")

    # Build BM25 index once at startup.
    bm25, index_data = build_bm25_index(collection)

    # Load both models once.
    embedding_model = load_query_model()
    reranker = load_reranker()

    print("\nHybrid retrieval system is ready.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nClosing retrieval system.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            chunks = retrieve_chunks(
                question=question,
                collection=collection,
                embedding_model=embedding_model,
                reranker=reranker,
                bm25=bm25,
                index_data=index_data
            )

            display_results(question, chunks)

        except Exception as error:

            print(f"\nRetrieval error: {error}")


if __name__ == "__main__":
    main()
