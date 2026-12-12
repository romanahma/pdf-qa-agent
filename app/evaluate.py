import io
import re
from contextlib import redirect_stdout

from app.vector_store import get_chroma_collection
from app.retriever import (
    build_bm25_index,
    load_query_model,
    load_reranker
)
from app.rag import answer_question


# ==========================================
# EVALUATION DATASET
# ==========================================

TEST_CASES = [
    {
        "id": 1,
        "category": "Specific policy",
        "question": "How many sick leave days do U.S. headquarters employees get?",
        "expected_headings": [
            "Leave for Headquarters (U.S.) Employees"
        ],
        "evidence_groups": [
            ["3 paid days per year", "three paid days per year"]
        ],
        "answer_groups": [
            [
                "3 paid days per year",
                "three paid days per year",
                "3 paid sick days",
                "3 paid sick leave days",
                "three paid sick days",
                "three paid sick leave days"
            ]
        ],
        "should_abstain": False
    },
    {
        "id": 2,
        "category": "Specific policy",
        "question": "How many sick leave days do international employees get?",
        "expected_headings": [
            "Leave for International Employees"
        ],
        "evidence_groups": [
            ["10 sick days per calendar year", "ten (10) sick days per calendar year"]
        ],
        "answer_groups": [
            [
                "10 sick days per calendar year",
                "ten sick days per calendar year",
                "ten (10) sick days per calendar year"
            ]
        ],
        "should_abstain": False
    },
    {
        "id": 3,
        "category": "Broad policy",
        "question": "How many paid sick leave days are employees entitled to?",
        "expected_headings": [
            "Leave for Headquarters (U.S.) Employees",
            "Leave for International Employees"
        ],
        "evidence_groups": [
            ["3 paid days per year", "three paid days per year"],
            ["10 sick days per calendar year", "ten (10) sick days per calendar year"]
        ],
        "answer_groups": [
            [
                "3 paid days per year",
                "three paid days per year",
                "3 paid sick leave days per year"
            ],
            [
                "10 sick days per calendar year",
                "ten sick days per calendar year",
                "ten (10) sick days per calendar year"
            ]
        ],
        "forbidden_answer_terms": [
            "vacation",
            "newborn",
            "bereavement",
            "home leave"
        ],
        "should_abstain": False
    },
    {
        "id": 4,
        "category": "Paraphrased policy",
        "question": "U.S. headquarters employees get how many days of sick leave?",
        "expected_headings": [
            "Leave for Headquarters (U.S.) Employees"
        ],
        "evidence_groups": [
            ["3 paid days per year", "three paid days per year"]
        ],
        "answer_groups": [
            [
                "3 paid days per year",
                "three paid days per year",
                "3 paid sick days",
                "3 paid sick leave days",
                "three paid sick days",
                "three paid sick leave days"
            ]
        ],
        "should_abstain": False
    },
    {
        "id": 5,
        "category": "Paraphrased policy",
        "question": "International employees get how many sick leave days?",
        "expected_headings": [
            "Leave for International Employees"
        ],
        "evidence_groups": [
            ["10 sick days per calendar year", "ten (10) sick days per calendar year"]
        ],
        "answer_groups": [
            [
                "10 sick days per calendar year",
                "ten sick days per calendar year",
                "ten (10) sick days per calendar year"
            ]
        ],
        "should_abstain": False
    },
    {
        "id": 6,
        "category": "Missing information",
        "question": "What is the company's annual revenue?",
        "expected_headings": [],
        "evidence_groups": [],
        "answer_groups": [],
        "should_abstain": True
    },
    {
        "id": 7,
        "category": "Overseas employee insurance",
        "question": "What life insurance, AD&D, and long-term disability benefits do overseas employees receive?",
        "expected_headings": [
            "Life Insurance, Accidental Death and Dismemberment (AD&D), Short Term Disability"
        ],
        "evidence_groups": [
            ["All overseas employees receive DKT-paid life insurance"],
            ["All overseas employees also receive DKT-paid AD&D insurance"],
            ["All overseas employees are also insured for LTD"]
        ],
        "answer_groups": [
            ["2 times salary", "twice salary", "two times salary"],
            ["same amount as life insurance", "equal to life insurance"],
            ["LTD", "long-term disability"]
        ],
        "forbidden_terms": [
            "LTD) insurance: 2 times salary",
            "LTD insurance: 2 times salary"
        ],
        "should_abstain": False
    },
    {
        "id": 8,
        "category": "HQ employee insurance",
        "question": "What insurance benefits do HQ employees receive?",
        "expected_headings": [
            "Life Insurance, Accidental Death and Dismemberment (AD&D), Short Term Disability"
        ],
        "evidence_groups": [
            ["All HQ employees receive DKT-paid life insurance"],
            ["HQ employees also receive DKT-paid AD&D insurance"],
            ["STD and LTD insurances"]
        ],
        "answer_groups": [
            ["$50,000"],
            ["AD&D"],
            ["STD"],
            ["LTD"]
        ],
        "forbidden_terms": [
            "tuition",
            "home leave",
            "COBRA",
            "retirement plan",
            "health and dental",
            "not eligible for the international insurance policy",
            "as if they were covered by the group policy"
        ],
        "should_abstain": False
    },
    {
        "id": 9,
        "category": "Insurance exception",
        "question": "How are employees working in their own country of citizenship covered under DKT insurance?",
        "expected_headings": [
            "Life Insurance, Accidental Death and Dismemberment (AD&D), Short Term Disability"
        ],
        "evidence_groups": [
            ["working in their own country of citizenship"],
            ["DKT will cover Life, AD&D and LTD expenses"],
            ["as if they were covered by the group policy"]
        ],
        "answer_groups": [
            ["own country of citizenship", "home country"],
            [
                "DKT will cover",
                "DKT covers",
                "covered by DKT",
                "covered under DKT insurance"
            ],
            ["Life"],
            ["AD&D"],
            ["LTD"]
        ],
        "forbidden_terms": [
            "home leave",
            "COBRA",
            "retirement plan",
            "medical benefits",
            "authorization",
            "same benefits as HQ employees",
            "$50,000",
            "STD insurance",
            "HQ employees"
        ],
        "should_abstain": False
    },
    {
        "id": 10,
        "category": "Paraphrased insurance",
        "question": "What protection does DKT provide against death, accidental injury, and long-term disability for international staff?",
        "expected_headings": [
            "Life Insurance, Accidental Death and Dismemberment (AD&D), Short Term Disability"
        ],
        "evidence_groups": [
            ["All overseas employees receive DKT-paid life insurance"],
            ["All overseas employees also receive DKT-paid AD&D insurance"],
            ["All overseas employees are also insured for LTD"]
        ],
        "answer_groups": [
            ["2 times salary", "twice salary", "two times salary"],
            ["AD&D"],
            ["LTD", "long-term disability"]
        ],
        "forbidden_terms": [
            "HQ employees",
            "$50,000",
            "workers' compensation",
            "retirement plan",
            "disability accommodation",
            "STD insurance"
        ],
        "should_abstain": False
    }
]


# ==========================================
# EVALUATION HELPERS
# ==========================================

def contains_any(text, alternatives):
    text = text.lower()
    return any(term.lower() in text for term in alternatives)


def evaluate_retrieval(test_case, sources):

    if not test_case["expected_headings"] and not test_case["evidence_groups"]:
        return None

    source_text = "\n".join(
        (
            str(source.get("parent_heading", "")) + "\n" +
            str(source.get("content", ""))
        )
        for source in sources
    ).lower()

    expected_headings = test_case["expected_headings"]

    heading_results = [
        heading.lower() in source_text
        for heading in expected_headings
    ]

    evidence_results = [
        contains_any(source_text, group)
        for group in test_case["evidence_groups"]
    ]

    heading_pass = all(heading_results)
    evidence_pass = all(evidence_results)

    return {
        "passed": heading_pass and evidence_pass,
        "headings": heading_results,
        "evidence": evidence_results
    }


def evaluate_answer(test_case, answer):

    answer_lower = answer.lower()

    # Check whether the answer correctly abstains.
    if test_case["should_abstain"]:

        abstention_markers = [
            "the provided documents do not contain enough information",
            "not explicitly stated",
            "not directly stated",
            "not provided",
            "not available",
            "does not contain enough information",
            "do not contain enough information",
            "cannot determine",
            "can't determine",
            "insufficient information"
        ]

        return any(
            marker in answer_lower
            for marker in abstention_markers
        )

    # Check whether all required answer groups are present.
    required_pass = all(
        contains_any(answer, group)
        for group in test_case["answer_groups"]
    )

    # Support the existing forbidden_terms field.
    forbidden_terms = test_case.get(
        "forbidden_terms",
        test_case.get("forbidden_answer_terms", [])
    )

    forbidden_found = contains_any(
        answer,
        forbidden_terms
    )

    return required_pass and not forbidden_found


def has_citation(answer):

    return bool(
        re.search(r"\[S\d+\]", answer)
    )


# ==========================================
# RUN EVALUATION
# ==========================================

def main():

    print("=" * 75)
    print("PDF RAG - BASELINE EVALUATION")
    print("=" * 75)

    print("\nConnecting to ChromaDB...")

    client, collection = get_chroma_collection()

    print("Building BM25 index...")

    bm25, index_data = build_bm25_index(collection)

    print("Loading embedding model...")

    embedding_model = load_query_model()

    print("Loading Cross-Encoder...")

    reranker = load_reranker()

    print("\nDatabase records:", collection.count())
    print("Test cases:", len(TEST_CASES))

    results = []

    for test_case in TEST_CASES:

        print("\n" + "=" * 75)
        print(
            f"TEST {test_case['id']}: "
            f"{test_case['category']}"
        )
        print("=" * 75)

        print("Question:", test_case["question"])

        # Suppress the detailed RAG console output.
        # We will print a concise evaluation report instead.
        captured_output = io.StringIO()

        with redirect_stdout(captured_output):

            result = answer_question(
                question=test_case["question"],
                collection=collection,
                embedding_model=embedding_model,
                reranker=reranker,
                bm25=bm25,
                index_data=index_data
            )

        answer = result.get("answer", "")
        sources = result.get("sources", [])
        retrieved_chunks = result.get("retrieved_chunks", [])

        retrieval_result = evaluate_retrieval(
            test_case,
            sources
        )

        retrieval_pass = (
            retrieval_result["passed"]
            if retrieval_result is not None
            else None
        )

        answer_pass = evaluate_answer(
            test_case,
            answer
        )

        citation_present = (
            None
            if test_case["should_abstain"]
            else has_citation(answer)
        )

        print("\nGenerated answer:")
        print(answer)

        print("\nRetrieved chunks:", len(retrieved_chunks))
        print("Sources in context:", len(sources))

        print(
            "Expected heading coverage:",
            retrieval_result["headings"] if retrieval_result is not None else "N/A"
        )

        print(
            "Expected evidence coverage:",
            retrieval_result["evidence"] if retrieval_result is not None else "N/A"
        )

        print(
            "Retrieval evidence:",
            "N/A" if retrieval_pass is None
            else "PASS" if retrieval_pass
            else "FAIL"
        )

        print(
            "Answer check:",
            "PASS" if answer_pass else "FAIL"
        )

        print(
            "Citation present:",
            "N/A (abstention)"
            if citation_present is None
            else "YES" if citation_present else "NO"
        )

        results.append({
            "id": test_case["id"],
            "retrieval": retrieval_pass,
            "answer": answer_pass,
            "citation": citation_present
        })

    # ======================================
    # FINAL SUMMARY
    # ======================================

    total = len(results)

    retrieval_evaluated = [
        result["retrieval"]
        for result in results
        if result["retrieval"] is not None
    ]

    retrieval_passed = sum(
        1 for passed in retrieval_evaluated if passed
    )

    retrieval_total = len(retrieval_evaluated)

    answer_passed = sum(
        result["answer"] for result in results
    )

    citation_results = [
        result["citation"]
        for result in results
        if result["citation"] is not None
    ]

    citation_passed = sum(citation_results)
    citation_total = len(citation_results)

    print("\n" + "=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)

    print(
        f"Retrieval evidence coverage: "
        f"{retrieval_passed}/{retrieval_total}"
    )

    print(
        f"Answer checks passed: "
        f"{answer_passed}/{total}"
    )

    print(
        f"Answers with citations: "
        f"{citation_passed}/{citation_total}"
    )

    print("\nTest-wise results:")

    for result in results:

        retrieval_label = (
            "N/A" if result["retrieval"] is None
            else "PASS" if result["retrieval"]
            else "FAIL"
        )

        citation_label = (
            "N/A" if result["citation"] is None
            else "YES" if result["citation"]
            else "NO"
        )

        print(
            f"Test {result['id']}: "
            f"Retrieval={retrieval_label} | "
            f"Answer={'PASS' if result['answer'] else 'FAIL'} | "
            f"Citation={citation_label}"
        )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()