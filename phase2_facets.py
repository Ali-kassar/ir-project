"""Pure-Python, label-free facet planning for Phase 2 TRQA ReAct.

Only question, previously visible titles, and previous queries are allowed.
No qrels, gold entities, correct answers, or evaluation scores are accepted.
The checks are deliberately conservative heuristics, NOT full semantic validation.
"""

import json
import re

FACET_TYPES = ("candidate_discovery", "constraint_check", "attribute_check")
SCHEMA_VERSION = "phase2-facet-queries-v1"

STOPWORDS = frozenset({
    "how", "many", "what", "which", "whose", "when", "where", "are", "and",
    "the", "have", "has", "that", "this", "with", "from", "into", "for", "but",
    "excluding", "include", "includes", "included", "is", "was", "were", "its",
    "their", "them", "can", "all", "one", "those", "does", "did", "not", "of",
    "in", "to", "as", "a", "an", "or", "by", "at", "on", "than", "between", "both",
    "found", "rank", "number", "count", "list", "species", "entity", "entities",
})
TEMPORAL_RESTRICTIONS = ("before", "after", "prior to", "since", "until", "earlier than", "later than")


def normalize(text):
    return " ".join(str(text).casefold().split())


def keywords(text):
    return {word for word in re.findall(r"[a-z]{3,}", str(text).casefold()) if word not in STOPWORDS}


def plan_messages(question, titles):
    """The only data passed to Qwen: original question + previously seen titles."""
    return [
        {"role": "system", "content": (
            "You design THREE DISTINCT Wikipedia retrieval queries for a complex "
            "total-recall question. You are planning searches, NOT changing the answer. "
            "Return ONLY one JSON object with EXACTLY these string keys: "
            "candidate_discovery, constraint_check, attribute_check. "
            "candidate_discovery: find possible matching entities using a broad list/category. "
            "constraint_check: find evidence about one restriction, exclusion or location "
            "(if none exists, use a second question-specific discovery aspect). "
            "attribute_check: find evidence about a required attribute, taxonomy, genre, "
            "property or relationship (if none exists, use another question-specific aspect). "
            "Keep each query short and meaningfully different from the others. "
            "A discovery query may omit final answer conditions, but must never assert "
            "that all results qualify. Only use named entities, years and factual "
            "conditions present in the question or the supplied retrieved titles. "
            "Do not invent restrictions, years, specific examples or answers. "
            "No commentary, markdown, code fences or nested JSON."
        )},
        {"role": "user", "content": json.dumps({
            "original_question": question,
            "previously_retrieved_titles": list(titles)[:5],
            "required_json_keys": list(FACET_TYPES),
        }, ensure_ascii=False)},
    ]


def json_object(text):
    """Find a single JSON object even if the generator adds markdown/prefix text."""
    decoder = json.JSONDecoder()
    text = str(text)
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def clean_query(value):
    if not isinstance(value, str):
        return None
    candidate = value.strip().strip('`"\'')
    if candidate.casefold().startswith("search[") and candidate.endswith("]"):
        candidate = candidate[7:-1].strip()
    if candidate.casefold().startswith("query:"):
        candidate = candidate[6:].strip()
    if (not candidate or len(candidate) > 180 or "\n" in candidate or "\r" in candidate
            or "[" in candidate or "]" in candidate or "{" in candidate or "}" in candidate):
        return None
    return candidate


def check_query(query, question, titles):
    """Check obvious drift only. Does NOT guarantee semantic correctness."""
    if not query:
        return False, "empty_or_malformed"
    support = question + " " + " ".join(map(str, titles))
    if not (keywords(query) & keywords(support)):
        return False, "no_question_or_evidence_topic_overlap"
    q = normalize(query)
    original = normalize(question)
    titles_normalized = normalize(" ".join(map(str, titles)))
    # Reject an added temporal threshold if not already present in the question
    # or explicitly attested in previously visible evidence.
    for phrase in TEMPORAL_RESTRICTIONS:
        if phrase in q and phrase not in original and phrase not in titles_normalized:
            return False, "unsupported_temporal_restriction"
    query_years = set(re.findall(r"\b(?:1[5-9]|20|21)\d\d\b", query))
    supported_years = set(re.findall(r"\b(?:1[5-9]|20|21)\d\d\b", support))
    if query_years - supported_years:
        return False, "unsupported_year"
    return True, "ok"


def parse_facet_plan(question, model_reply, titles=()):
    """Convert Qwen JSON to an audited, ordered plan with partial-recovery.

    Gold labels play no part in planning or rejection.
    """
    obj = json_object(model_reply)
    if obj is None:
        return {"schema": SCHEMA_VERSION, "status": "json_parse_failed", "facets": [],
                "rejections": [{"reason": "json_parse_failed"}]}
    facets, rejections = [], []
    used_queries = set()
    for name in FACET_TYPES:
        query = clean_query(obj.get(name))
        ok, reason = check_query(query, question, titles)
        if ok and normalize(query) in used_queries:
            ok, reason = False, "duplicate_planned_query"
        if ok:
            facets.append({"name": name, "query": query})
            used_queries.add(normalize(query))
        else:
            rejections.append({"name": name, "reason": reason})
    return {
        "schema": SCHEMA_VERSION,
        "status": "ok" if len(facets) == len(FACET_TYPES) else "partial" if facets else "no_safe_facets",
        "facets": facets,
        "rejections": rejections,
    }


def select_unused_facet(plan, proposed, previous_queries, used_names):
    """Pick an unsearched, non-duplicate question facet, or return None.

    `used_names` is updated ONLY once a facet is selected for execution.
    This is searched-facet tracking, not evidence-based coverage estimation.
    """
    seen = {normalize(q) for q in previous_queries}
    seen.add(normalize(proposed))
    for facet in plan.get("facets", []):
        if facet["name"] not in used_names and normalize(facet["query"]) not in seen:
            return dict(facet)
    return None
