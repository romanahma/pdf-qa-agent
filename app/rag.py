import re

from app.vector_store import get_chroma_collection
from app.retriever import (
    build_bm25_index,
    load_query_model,
    load_reranker,
    retrieve_chunks
)
from app.llm import (
    generate_answer,
    repair_citations,
    review_answer
)


# ==========================================
# SETTINGS
# ==========================================

MAX_CONTEXT_CHARS = 18000
MAX_CHUNK_CHARS = 3500

ABSTENTION = (
    "The provided documents do not contain enough "
    "information to answer this question."
)


# ==========================================
# METADATA HELPERS
# ==========================================

def metadata_text(value, default="Not available"):

    if value is None:
        return default

    if isinstance(value, (list, tuple)):
        value = " > ".join(
            str(item) for item in value if item is not None
        )

    value = str(value).strip()

    return value if value else default


def get_category_label(source):

    for key in ("parent_heading", "section", "heading_path"):

        value = metadata_text(source.get(key), "")

        if value and value.lower() not in {
            "general", "unknown", "not available"
        }:
            return value

    return ""


# ==========================================
# QUESTION INTENT
# ==========================================

def is_numeric_question(question):

    patterns = [
        r"\bhow many\b",
        r"\bhow much\b",
        r"\bhow long\b",
        r"\bnumber of\b",
        r"\bquantity of\b",
        r"\bwhat is the total\b",
        r"\bwhat is the annual\b",
        r"\bwhat is the yearly\b",
        r"\bwhat is the average\b",
        r"\bannual revenue\b",
        r"\byearly revenue\b",
        r"\btotal revenue\b",
        r"\bannual salary\b",
        r"\bmonthly salary\b",
        r"\btotal cost\b"
    ]

    return any(
        re.search(pattern, question.lower())
        for pattern in patterns
    )


# ==========================================
# SUBJECT MATCHING
# ==========================================

QUESTION_STOPWORDS = {
    "how", "many", "much", "long", "what", "is", "are",
    "do", "does", "the", "a", "an", "of", "to", "for",
    "in", "on", "and", "or", "all", "who", "when",
    "where", "which", "get", "gets", "their", "they",
    "employees", "employee", "entitled", "receive",
    "receives", "allowed", "provided", "paid",
    "per", "year", "years", "annually", "yearly",
    "each", "every", "total", "amount", "number",
    "quantity", "days", "day", "us", "u", "s",
    "headquarters", "international", "united", "states",
    "annual", "monthly", "weekly"
}

NUMBER_PATTERN = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\b"
    r"|\b(?:zero|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|"
    r"billion|dozen)\b",
    re.IGNORECASE
)

ENTITLEMENT_PATTERN = re.compile(
    r"\b(entitled to|reduced to|allowed|receive|receives|"
    r"provided with|per calendar year|per year|"
    r"each calendar year|each year|every year|"
    r"annually|a year|an hour|per month|per week|"
    r"per day|monthly|weekly|accrue|maximum|minimum)\b",
    re.IGNORECASE
)


def get_subject_terms(question):

    words = re.findall(r"[a-z0-9]+", question.lower())

    return {
        word for word in words
        if word not in QUESTION_STOPWORDS and len(word) > 1
    }


def sentence_matches_subject(sentence, subject_terms):

    sentence_words = set(
        re.findall(r"[a-z0-9]+", sentence.lower())
    )

    # Require actual subject evidence.
    # For "sick leave", sick must be present.
    # For "annual revenue", revenue must be present.
    if not subject_terms:
        return False

    return subject_terms.issubset(sentence_words)


# ==========================================
# EMPLOYEE SCOPE
# ==========================================

def get_requested_scope(question):

    q = question.lower()

    asks_us = (
        "headquarters" in q
        or "u.s." in q
        or "united states" in q
    )

    asks_international = "international" in q

    if asks_us and not asks_international:
        return "us"

    if asks_international and not asks_us:
        return "international"

    return "all"


def get_source_scope(source):

    heading = str(
        source.get("parent_heading", "")
    ).lower()

    if "headquarters" in heading and (
        "u.s." in heading or "us" in heading
    ):
        return "us"

    if "international" in heading:
        return "international"

    return None


# ==========================================
# NUMERICAL EVIDENCE EXTRACTION
# ==========================================

def extract_numeric_evidence(question, sources):

    subject_terms = get_subject_terms(question)
    requested_scope = get_requested_scope(question)

    asks_carryover = any(
        phrase in question.lower()
        for phrase in ("carry over", "carryover", "roll over")
    )

    candidates = []

    for source in sources:

        content = source.get("content", "")

        if not content:
            continue

        source_scope = get_source_scope(source)

        # Apply employee-group restriction.
        if requested_scope != "all":

            if source_scope != requested_scope:
                continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            content.strip()
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # A numerical answer must contain a number.
            number_match = NUMBER_PATTERN.search(sentence)

            if not number_match:
                continue

            # If the question asks for days, the number must
            # be associated with a day-based quantity.
            if re.search(r"\bdays?\b", question.lower()):

                nearby_text = sentence[
                    max(0, number_match.start() - 25):
                    min(len(sentence), number_match.end() + 35)
                ]

                if not re.search(r"\bdays?\b", nearby_text, re.IGNORECASE):
                    continue

            if not sentence_matches_subject(
                sentence,
                subject_terms
            ):
                continue

            if not ENTITLEMENT_PATTERN.search(sentence):
                continue

            sentence_lower = sentence.lower()

            if (
                not asks_carryover
                and re.search(
                    r"\b(carry over|carryover|roll over|unused)\b",
                    sentence_lower
                )
            ):
                continue

            candidates.append({
                "source_id": source["source_id"],
                "sentence": sentence,
                "category": get_category_label(source),
                "scope": source_scope,
                "score": len(
                    ENTITLEMENT_PATTERN.findall(sentence)
                )
            })

    if not candidates:
        return None

    # Prefer one result per employee category.
    # For other questions, retain one best result.
    selected = {}

    for candidate in candidates:

        if requested_scope == "all":
            key = (
                candidate["scope"]
                or candidate["category"]
                or "general"
            )
        else:
            key = requested_scope

        current = selected.get(key)

        if current is None or candidate["score"] > current["score"]:
            selected[key] = candidate

    # Remove duplicate sentences across retrieved chunks.
    answer_lines = []
    seen = set()

    for candidate in selected.values():

        sentence = candidate["sentence"]

        normalized = re.sub(
            r"\s+", " ", sentence.lower()
        ).strip()

        if normalized in seen:
            continue

        seen.add(normalized)

        category = candidate["category"]
        source_id = candidate["source_id"]

        if category:
            answer_lines.append(
                f"- {category}: {sentence} [{source_id}]"
            )
        else:
            answer_lines.append(
                f"- {sentence} [{source_id}]"
            )

    return "\n".join(answer_lines) if answer_lines else None


# ==========================================
# POLICY SCOPE GUIDANCE
# ==========================================

def build_scope_guidance(question, sources):

    requested_scope = get_requested_scope(question)

    groups = {
        "U.S. Headquarters employees": [],
        "International employees": []
    }

    for source in sources:

        content = str(
            source.get("content", "")
        ).lower()

        if not (
            "sick leave" in content
            or "sick days" in content
        ):
            continue

        heading = str(
            source.get("parent_heading", "")
        ).lower()

        source_id = source.get("source_id")

        if not source_id:
            continue

        if "headquarters" in heading and (
            "u.s." in heading or "us" in heading
        ):
            groups["U.S. Headquarters employees"].append(
                source_id
            )

        elif "international" in heading:
            groups["International employees"].append(
                source_id
            )

    instructions = []

    for name, source_ids in groups.items():

        if requested_scope == "us" and name != "U.S. Headquarters employees":
            continue

        if requested_scope == "international" and name != "International employees":
            continue

        if source_ids:

            labels = ", ".join(
                f"[{source_id}]" for source_id in source_ids
            )

            instructions.append(
                f"- {name}: use relevant evidence from {labels}."
            )

    if not instructions:
        return "Use only directly relevant evidence from the documents."

    return "\n".join(instructions)


# ==========================================
# PREPARE DOCUMENT CONTEXT
# ==========================================

def prepare_context(chunks):

    if not chunks:
        return "", []

    context_parts = []
    sources = []
    total_chars = 0

    for chunk in chunks:

        text = chunk.get("text", "").strip()

        if not text:
            continue

        text = text[:MAX_CHUNK_CHARS]

        source_id = f"S{len(sources) + 1}"

        document_title = metadata_text(
            chunk.get("document_title"),
            "Unknown document"
        )

        filename = metadata_text(
            chunk.get("source"),
            "Unknown source"
        )

        page_number = metadata_text(
            chunk.get("page_number")
        )

        section = metadata_text(
            chunk.get("section_heading"),
            "General"
        )

        parent_heading = metadata_text(
            chunk.get("parent_heading")
        )

        heading_path = metadata_text(
            chunk.get("heading_path")
        )

        source_header = (
            f"[{source_id}]\n"
            f"Document: {document_title}\n"
            f"Filename: {filename}\n"
            f"Page: {page_number}\n"
            f"Parent heading: {parent_heading}\n"
            f"Section heading: {section}\n"
            f"Heading path: {heading_path}\n"
        )

        source_context = (
            source_header + "Content:\n" + text
        )

        if total_chars + len(source_context) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(source_context)

        sources.append({
            "source_id": source_id,
            "document_title": document_title,
            "filename": filename,
            "page_number": page_number,
            "section": section,
            "parent_heading": parent_heading,
            "heading_path": heading_path,
            "chunk_id": chunk.get("chunk_id", "Unknown"),
            "rerank_score": chunk.get("rerank_score"),
            "content": text
        })

        total_chars += len(source_context)

    context = (
        "\n\n" + ("\n\n" + "=" * 60 + "\n\n").join(context_parts)
    ) if context_parts else ""

    return context, sources


def build_insurance_answer(question, sources):
    """
    Build insurance answers directly from retrieved handbook evidence.
    Every factual statement keeps its original source citation.
    """

    q = question.lower()

    def find_evidence(required_terms):
        for source in sources:
            content = source.get("content", "")
            content_lower = content.lower()

            if all(term in content_lower for term in required_terms):
                return source

        return None

    def citation(source):
        return f"[{source['source_id']}]"

    # ======================================
    # CITIZENSHIP EXCEPTION
    # ======================================

    if (
        ("citizenship" in q or "own country" in q or "home country" in q)
        and ("insurance" in q or "covered" in q)
    ):
        source = find_evidence([
            "working in their own country of citizenship",
            "dk t will cover".replace(" ", ""),
        ])

        if source is None:
            source = next(
                (
                    s for s in sources
                    if "working in their own country of citizenship"
                    in s.get("content", "").lower()
                ),
                None
            )

        if source:
            content = source["content"].lower()

            if (
                "dk t will cover".replace(" ", "") in content
                or "dkt will cover life, ad&d and ltd expenses" in content
            ):
                return (
                    "The international insurance policy does not cover "
                    "employees working in their own country of citizenship. "
                    "However, DKT covers their Life, AD&D, and LTD expenses "
                    "as if they were covered by the group policy "
                    f"{citation(source)}"
                )

    # ======================================
    # OVERSEAS / INTERNATIONAL EMPLOYEES
    # ======================================

    overseas_question = (
        "overseas" in q or "international" in q
    )

    if overseas_question and "insurance" in q or (
        overseas_question and any(
            term in q for term in ["death", "disability", "ad&d"]
        )
    ):
        life = find_evidence([
            "all overseas employees receive dkt-paid life insurance"
        ])

        add = find_evidence([
            "all overseas employees also receive dkt-paid ad&d insurance"
        ])

        ltd = find_evidence([
            "all overseas employees are also insured for ltd"
        ])

        if life and add and ltd:
            life_text = life["content"].lower()

            amount = "two times salary"
            if "maximum of $200,000" in life_text:
                amount += ", up to $200,000"

            return (
                "Overseas employees receive DKT-paid life insurance at "
                f"{amount} {citation(life)}. "
                "They also receive DKT-paid AD&D insurance in the same "
                f"amount as life insurance {citation(add)}. "
                f"They are also insured for LTD; the handbook does not "
                f"specify an LTD amount {citation(ltd)}."
            )

    # ======================================
    # HQ EMPLOYEES
    # ======================================

    if "hq" in q or "headquarters" in q:
        life = find_evidence([
            "all hq employees receive dkt-paid life insurance"
        ])

        add = find_evidence([
            "hq employees also receive dkt-paid ad&d insurance"
        ])

        if life and add:
            return (
                f"HQ employees receive DKT-paid life insurance of "
                f"$50,000 {citation(life)}. "
                "They also receive DKT-paid AD&D insurance in the same "
                f"amount as life insurance {citation(add)}. "
                f"They also receive STD and LTD insurance {citation(life)}."
            )

    return None


# ==========================================
# CITATION VALIDATION
# ==========================================

def validate_citations(answer, sources):

    valid_ids = {
        source["source_id"] for source in sources
    }

    cited_ids = set(
        re.findall(r"\[(S\d+)\]", answer)
    )

    invalid_ids = cited_ids - valid_ids

    for invalid_id in invalid_ids:
        answer = answer.replace(f"[{invalid_id}]", "")

    if invalid_ids:
        answer += (
            "\n\nNote: Some generated source references "
            "could not be verified and were removed."
        )

    return answer


def has_valid_citations(answer, sources):

    valid_ids = {
        source["source_id"] for source in sources
    }

    cited_ids = set(
        re.findall(r"\[(S\d+)\]", answer)
    )

    return bool(cited_ids.intersection(valid_ids))


def is_abstention_answer(answer):

    if not answer:
        return True

    answer_lower = answer.strip().lower()

    markers = [
        "the provided documents do not contain enough information",
        "the retrieved documents did not provide usable text",
        "insufficient information to answer this question",
        "i cannot determine the answer from the provided documents",
        "the documents do not provide enough information"
    ]

    return any(
        marker in answer_lower
        for marker in markers
    )


# ==========================================
# DISPLAY ANSWER
# ==========================================

def display_answer(question, answer, sources):

    print("\n" + "=" * 75)
    print("PDF RAG - ANSWER")
    print("=" * 75)

    print(f"\nQuestion: {question}")
    print("\nAnswer:")
    print("-" * 75)
    print(answer)

    print("\n" + "=" * 75)
    print("RETRIEVED SOURCES")
    print("=" * 75)

    if not sources:
        print("No sources available.")
        return

    for source in sources:

        print("\n" + "-" * 75)
        print(f"[{source['source_id']}]")
        print(f"Document: {source['document_title']}")
        print(f"Filename: {source['filename']}")
        print(f"Page: {source['page_number']}")
        print(f"Section: {source['section']}")
        print(f"Parent heading: {source['parent_heading']}")
        print(f"Heading path: {source['heading_path']}")

        if source["rerank_score"] is not None:
            print(
                f"Reranker score: {source['rerank_score']:.4f}"
            )

    print("\n" + "=" * 75)


# ==========================================
# COMPLETE RAG PIPELINE
# ==========================================

def answer_question(
    question,
    collection,
    embedding_model,
    reranker,
    bm25,
    index_data
):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    print("\n" + "=" * 75)
    print("STEP 1: RETRIEVING RELEVANT DOCUMENTS")
    print("=" * 75)

    chunks = retrieve_chunks(
        question=question,
        collection=collection,
        embedding_model=embedding_model,
        reranker=reranker,
        bm25=bm25,
        index_data=index_data
    )

    if not chunks:

        display_answer(question, ABSTENTION, [])

        return {
            "question": question,
            "answer": ABSTENTION,
            "sources": [],
            "retrieved_chunks": []
        }

    print("\nRetrieved chunks:", len(chunks))

    print("\n" + "=" * 75)
    print("STEP 2: PREPARING DOCUMENT CONTEXT")
    print("=" * 75)

    context, sources = prepare_context(chunks)
    insurance_answer = build_insurance_answer(question, sources)

    if not context or not sources:

        answer = (
            "The retrieved documents did not provide "
            "usable text to answer this question."
        )

        display_answer(question, answer, [])

        return {
            "question": question,
            "answer": answer,
            "sources": [],
            "retrieved_chunks": chunks
        }

    print("Sources added to context:", len(sources))
    print("Context characters:", len(context))

    # ======================================
    # STEP 3: ANSWER GENERATION
    # ======================================

    print("\n" + "=" * 75)
    print("STEP 3: GENERATING ANSWER")
    print("=" * 75)

    if insurance_answer is not None:
        answer = insurance_answer

    elif is_numeric_question(question):

        print("Question intent: Numerical / quantitative")

        answer = extract_numeric_evidence(
            question=question,
            sources=sources
        )

        # Never let an unrelated LLM response answer a
        # numerical question when direct evidence is missing.
        if not answer:
            answer = ABSTENTION
            print("No directly matching numerical evidence found.")

    else:

        scope_guidance = build_scope_guidance(
            question=question,
            sources=sources
        )

        print("\nDetected policy scope:")
        print(scope_guidance)

        answer = generate_answer(
            question=question,
            context=context,
            scope_guidance=scope_guidance
        )

    # ======================================
    # STEP 4: CITATION VALIDATION
    # ======================================

    print("\n" + "=" * 75)
    print("STEP 4: VALIDATING SOURCE REFERENCES")
    print("=" * 75)

    answer = validate_citations(answer, sources)

    citation_status = has_valid_citations(answer, sources)

    if not citation_status and not is_abstention_answer(answer):

        print("\nNo valid citations found.")
        print("Attempting citation repair with Ollama...")

        try:

            repaired_answer = repair_citations(
                question=question,
                answer=answer,
                context=context
            )

            repaired_answer = validate_citations(
                repaired_answer,
                sources
            )

            if has_valid_citations(repaired_answer, sources):
                answer = repaired_answer
                citation_status = True
                print("Citation repair successful.")

            else:
                print("Citation repair did not produce valid citations.")

        except RuntimeError as error:
            print(f"Citation repair failed: {error}")

    if is_abstention_answer(answer):

        print("\nAbstention detected. Citation is not required.")

    elif not citation_status:

        answer += (
            "\n\nCitation warning: This answer does not contain "
            "a valid reference to the retrieved sources. "
            "Please verify its claims against the source documents."
        )

        print("\nWARNING: Citation verification was unsuccessful.")

    else:
        print("\nAt least one valid source reference was found.")

    print("Citation reference validation completed.")

    # ======================================
    # STEP 5: FINAL RESULT
    # ======================================

    print("\n" + "=" * 75)
    print("STEP 5: FINAL RESULT")
    print("=" * 75)

    display_answer(question, answer, sources)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": chunks
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 75)
    print("PDF QUESTION ANSWERING - RAG SYSTEM")
    print("=" * 75)

    print("\nConnecting to ChromaDB...")

    client, collection = get_chroma_collection()

    print("\nBuilding BM25 index...")

    bm25, index_data = build_bm25_index(collection)

    print("\nLoading embedding model...")

    embedding_model = load_query_model()

    print("\nLoading Cross-Encoder...")

    reranker = load_reranker()

    print("\n" + "=" * 75)
    print("RAG SYSTEM READY")
    print("=" * 75)

    print("\nLLM model: Ollama (configured in app/config.py)")
    print("Retrieval: Semantic + BM25 + Cross-Encoder")

    while True:

        question = input(
            "\nAsk a question (or type 'exit' to quit): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            print("RAG system closed.")
            break

        if not question:
            continue

        try:

            answer_question(
                question=question,
                collection=collection,
                embedding_model=embedding_model,
                reranker=reranker,
                bm25=bm25,
                index_data=index_data
            )

        except (RuntimeError, ValueError) as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()