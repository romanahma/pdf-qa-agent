import requests

from app.config import OLLAMA_URL, OLLAMA_MODEL


# ==========================================
# LLM SETTINGS
# ==========================================

REQUEST_TIMEOUT = 180

SYSTEM_PROMPT = """
You are a careful PDF question-answering assistant.

Your task is to answer questions using ONLY the supplied
document context.

EVIDENCE AND ACCURACY RULES:

1. Use only information explicitly supported by the context.
2. Never invent facts, numbers, dates, policies, or explanations.
3. Every factual claim must have one or more citations.
4. Use only the exact source labels supplied in the context,
   such as [S1] or [S2].
5. Never invent a source label.
6. Answer the question directly. Do not add unrelated details.
7. Do not add a generic insufficient-information disclaimer
   when the supplied evidence already answers the question.
8. If evidence is genuinely insufficient, clearly identify
   what information is missing.
9. STRICT QUESTION RELEVANCE:
- Answer only the exact subject asked in the question.
  - If the question asks about sick leave, discuss sick leave only.
  - Do not include vacation leave, maternity leave, home leave,
     bereavement leave, or other unrelated benefits.
- Even if unrelated information appears in the same source,
     ignore it unless the user explicitly asks about it.
- Do not provide additional policy facts merely because
     they are available in the document context.
- For broad questions, cover all relevant employee categories,
     but discuss only the requested policy topic.
- For questions asking "how many", "how much", or asking
     for a specific number, return only the requested value
     and its applicable category.
- Do not explain related procedures, eligibility conditions,
     usage rules, carryover rules, or other policy details
     unless the question explicitly asks for them.
- For a general numerical policy question, provide one
     concise bullet per applicable employee category.

POLICY SCOPE RULES:

10. Before comparing policy statements, identify the group
    or situation each statement applies to.

11. Pay attention to scope indicators such as:
- Headquarters employees
  - U.S. employees
  - International employees
  - All employees
  - Employees serving overseas
  - Specific departments, locations, or employment types

12. A policy for one employee group is not automatically
    applicable to another employee group.

13. If different values apply to different groups, explain
    each value separately. Do NOT call this a contradiction.

14. If a statement explicitly identifies its scope, preserve
    that scope in your answer.

15. Never assume that a policy applies to all employees
    unless the document explicitly supports that interpretation.

CONFLICT HANDLING:

16. Only describe information as conflicting when the sources
    address the same subject, employee group, and situation,
    but provide incompatible information.

17. Before reporting a conflict, check whether the difference
    can be explained by employee category, location, date,
    eligibility, or another stated condition.

18. If the scope cannot be established from the context,
    explain that the applicable group is unclear.
    Do not guess or force a conclusion.

19. If a genuine conflict remains, explain both statements,
    cite both sources, and do not choose one as correct
    unless the documents explicitly establish precedence.

CITATION RULES:

20. Place citations next to the claims they support.
21. When explaining different policy categories, cite each
    category's evidence separately.
22. Do not cite a source merely because it discusses
    a similar topic. Its content must support the claim.

RESPONSE FORMAT:

- Start with a direct answer.
- Use bullets when explaining multiple categories or rules.
- Keep the answer concise and relevant.
- Explain genuine conflicts only when the evidence supports
  that they are genuine.
- If only part of the question can be answered, provide
  the supported part and clearly state the limitation.
- Do not create a separate bibliography. The application
  displays the retrieved source details.
"""


# ==========================================
# BUILD USER PROMPT
# ==========================================


def build_user_prompt(question, context, scope_guidance=""):

    return f"""
You are a precise PDF policy question-answering assistant.

Answer the user's exact question using ONLY the supplied document evidence.

QUESTION:
{question}

POLICY SCOPE INSTRUCTIONS:
{scope_guidance}

DOCUMENT CONTEXT:
---------------- DOCUMENT EVIDENCE START ----------------

{context}

---------------- DOCUMENT EVIDENCE END ----------------

STRICT ANSWERING RULES:

1. ANSWER THE EXACT QUESTION
- Identify the specific subject and employee group requested.
- Include only information that directly answers the question.
- Do not add unrelated benefits, policies, exceptions, or procedures.

2. EMPLOYEE GROUP SCOPE
- If the question asks about HQ employees, answer only about HQ employees.
- If it asks about overseas or international employees, answer only about that group.
- If it asks about employees generally, include all relevant groups.
- Do not compare employee groups unless the question requests a comparison.

3. FACTUAL ACCURACY
- Every factual statement must be directly supported by the document.
- Never assume that two different benefits have the same amount or conditions.
- Never transfer an amount, limit, or eligibility condition from one benefit to another.
- If the document says an employee is insured for LTD but does not specify its amount, say that the amount is not specified.
- Do not invent missing policy details.

4. COMPLETENESS
- Include all distinct benefits or conditions explicitly requested.
- For insurance questions, distinguish Life, AD&D, STD, and LTD.
- If the question asks about an insurance exception, identify the affected employees and the specific expenses DKT covers.
- Do not replace specific coverage details with vague statements such as "covered under the group policy" when the document names the covered expenses.

5. NO EXTRA INFORMATION
- Do not append a Note, Disclaimer, Comparison, or Additional Information section.
- Do not mention what another employee group receives unless requested.
- Do not explain which benefits are not applicable unless the question asks.
- Do not add information merely because it appears in the retrieved context.
- Stop once the question has been fully answered.

6. CITATIONS
- Cite every factual claim using the supplied source IDs, such as [S1].
- Put citations next to the claims they support.
- Never invent source IDs.

7. INSUFFICIENT EVIDENCE
- If the requested information is not available, clearly state that the documents do not provide enough information.
- Do not guess or infer missing amounts or conditions.

Return only the final answer.
Do not include your reasoning.

FINAL ANSWER:
"""



# ==========================================
# GENERATE ANSWER
# ==========================================

def generate_answer(question, context, scope_guidance=""):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        raise ValueError("Document context cannot be empty.")

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": build_user_prompt(
                    question.strip(),
                    context,
                    scope_guidance
                )
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        answer = (
            result.get("message", {})
            .get("content", "")
            .strip()
        )

        if not answer:
            raise RuntimeError(
                "Ollama returned an empty answer."
            )

        return answer

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "Ollama request timed out. "
            "The model may need more time to generate an answer."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        ) from error

    except requests.exceptions.HTTPError as error:

        raise RuntimeError(
            f"Ollama HTTP error: {error}"
        ) from error

    except ValueError as error:

        raise RuntimeError(
            f"Invalid response received from Ollama: {error}"
        ) from error


# ==========================================
# REPAIR MISSING CITATIONS
# ==========================================

def repair_citations(question, answer, context):

    repair_system_prompt = """
You are a citation formatter for a PDF question-answering system.

Your task is to add accurate source citations to the supplied answer.

STRICT RULES:
1. Preserve the original answer's meaning and wording as much as possible.
2. Add citations next to factual claims using only the supplied evidence.
3. Use source labels exactly as provided, such as [S1] or [S2].
4. Never invent facts or source labels.
5. Do not add new explanations, introductions, conclusions, or notes.
6. Never mention that the answer was modified, corrected, reviewed,
   or updated.
7. Do not describe your process or mention citation repair.
8. Return ONLY the final answer with citations.
"""

    repair_user_prompt = f"""
QUESTION:
{question}

ORIGINAL ANSWER:
{answer}

DOCUMENT EVIDENCE:
{context}

Return only the final answer with appropriate citations.
Do not add any commentary before or after it.
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": repair_system_prompt
            },
            {
                "role": "user",
                "content": repair_user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        repaired_answer = (
            result.get("message", {})
            .get("content", "")
            .strip()
        )

        if not repaired_answer:
            raise RuntimeError(
                "Ollama returned an empty citation repair response."
            )

        # Remove unwanted internal commentary if the model adds it.
        import re

        repaired_answer = re.sub(
            r"(?im)^\s*(?:Note:\s*)?(?:The original answer|This answer)"
            r".*(?:modified|updated|corrected|revised).*$",
            "",
            repaired_answer
        ).strip()

        return repaired_answer

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "Citation repair request timed out."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama for citation repair."
        ) from error

    except requests.exceptions.HTTPError as error:

        raise RuntimeError(
            f"Ollama citation repair HTTP error: {error}"
        ) from error


# ==========================================
# REVIEW ANSWER AGAINST DOCUMENT EVIDENCE
# ==========================================

def review_answer(question, answer, context):
   

    review_system_prompt = """
You are a strict editor for a document-based PDF question-answering system.

Your task is to correct and shorten a draft answer using ONLY the
supplied document evidence.

STEP 1 — UNDERSTAND THE QUESTION

Before editing, identify:
- The exact topic being asked about.
- The employee group or population being asked about.
- Any geographical scope, category, condition, or comparison requested.

The question defines the answer scope. The document context is evidence,
not a checklist of information to include.

STEP 2 — STRICT SCOPE CONTROL

1. Include only facts that directly answer the question.
2. If the question asks about HQ employees, do not include overseas
   or international employee benefits unless explicitly requested.
3. If the question asks about international or overseas employees,
   do not include HQ employee benefits unless explicitly requested.
4. If the question asks about a specific benefit, do not include
   other benefits or unrelated policies.
5. Include multiple employee groups only when the question asks
   about all employees, both groups, or a comparison.
6. Never add information merely because it appears in the context.
7. Remove unrelated procedures, leave policies, retirement benefits,
   tuition benefits, and other details.
8. Do not repeat facts or add unnecessary explanations.

STEP 3 — FACTUAL ACCURACY

9. Verify every factual claim against the supplied evidence.
10. Remove unsupported claims.
11. Never invent numbers, dates, amounts, eligibility rules, or policies.
12. Do not transfer a number or condition from one benefit to another.
13. For example, an overseas employee's life insurance amount does
    not establish the amount of their LTD insurance.
14. Preserve important exceptions and eligibility conditions only
    when they directly affect the question.
15. Do not confuse different employee groups or describe their
    policy differences as contradictions.

STEP 4 — COMPLETENESS

16. Include every distinct fact necessary to answer the question.
17. For broad questions, include all relevant groups or categories.
18. For narrow questions, do not expand the answer into a general
    summary of the document.
19. Prefer concise bullets when multiple facts need distinction.
20. Do not remove relevant information just to make the answer shorter.

STEP 5 — CITATIONS

21. Preserve valid citations in the format [S1], [S2], etc.
22. Keep each citation next to the claim it supports.
23. Never invent source IDs.
24. Do not retain a citation for a claim its source does not support.
25. Preserve valid citations when editing or shortening the answer.

OUTPUT RULES:

- Return only the corrected answer.
- Do not include your reasoning or editing notes.
- Do not add a heading unless useful for the answer.
- If evidence is insufficient, clearly state the limitation.
"""

    review_user_prompt = f"""
QUESTION:
{question}

DRAFT ANSWER:
{answer}

DOCUMENT EVIDENCE:
{context}

IMPORTANT:
The question determines the exact scope of the answer.
Do not include facts about other employee groups or unrelated topics
unless the question explicitly requests them.

Edit the draft for relevance, factual accuracy, and completeness.

Return only the corrected final answer.
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": review_system_prompt
            },
            {
                "role": "user",
                "content": review_user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        reviewed_answer = (
            result.get("message", {})
            .get("content", "")
            .strip()
        )

        if not reviewed_answer:
            raise RuntimeError(
                "Ollama returned an empty review response."
            )

        return reviewed_answer

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "Answer review request timed out."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama for answer review."
        ) from error

    except requests.exceptions.HTTPError as error:

        raise RuntimeError(
            f"Ollama answer review HTTP error: {error}"
        ) from error

    except ValueError as error:

        raise RuntimeError(
            f"Invalid answer review response: {error}"
        ) from error