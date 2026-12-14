"""Phase 5: label-free, training-time evidence-progress reward proxies.

This is an adaptation motivated by SubSearch, NOT its cosine-embedding reward.
It uses inexpensive lexical alignment and newly supported query facets.

Inputs contain only the original question, an independently generated facet
plan, and passages that the actual ReAct episode already returned. No qrels,
gold answers, prediction correctness, or shadow-search passages are used.

Only newly visible passage IDs can increase reward. Thus identical/repeated
retrievals cannot earn additional credit. Plan generation happens after the
complete episode from the original question alone, independently of actions.
"""

import re
from phase2_facets import keywords

SCHEMA_VERSION = 'phase5-lexical-progress-v1'
MAX_VISIBLE_TEXT = 1600


def terms(text):
    """Coarse lexical normalization; not a semantic/LLM relevance judge."""
    result = set()
    for token in keywords(str(text)):
        if token.endswith('ies') and len(token) > 5:
            token = token[:-3] + 'y'
        elif token.endswith('s') and len(token) > 4 and not token.endswith('ss'):
            token = token[:-1]
        result.add(token)
    return result


def evidence_text(document):
    """Only content fields of retrieved passages; no gold metadata."""
    title = str(document.get('title') or '')
    pieces = [title]
    for key in ('contents', 'content', 'text', 'passage', 'body', 'snippet', 'page_content'):
        val = document.get(key)
        if isinstance(val, str) and val.strip():
            pieces.append(val[:MAX_VISIBLE_TEXT])
    return ' '.join(pieces)[:MAX_VISIBLE_TEXT + len(title) + 32]


def _facets(facets, question_tokens):
    """Only facets with >=2 meaningful words tied to original question count."""
    raw = []
    seen = set()
    for entry in facets or []:
        if not isinstance(entry, dict):
            continue
        label = entry.get('name')
        query = entry.get('query')
        if not isinstance(label, str) or not isinstance(query, str) or label in seen:
            continue
        anchored = terms(query) & question_tokens
        if len(anchored) >= 2:
            raw.append((label, anchored))
            seen.add(label)
    out = []
    for label, anchored in raw:
        other = set().union(*(tokens for name, tokens in raw if name != label))
        distinctive = anchored - other
        # No distinguishable facet = no well-defined coverage signal.
        if distinctive:
            out.append((label, anchored, distinctive))
    return out


def score_episode(question, observations, facets, *, coverage_weight, answerability_weight):
    """Return one per-search bonus row; both cumulative signals are monotonic.

    coverage: fraction of original-question-aligned facet queries with >=2
    supporting lexical tokens including at least one facet-distinctive term
    in at least one newly observed passage.

    answerability proxy: best single-passage overlap with original question
    keywords, with >=2 matched keywords required. This measures lexical
    evidence alignment, NOT true answerability or the SubSearch E5 cosine.

    Search 1 affects accumulated coverage but earns no Q-learning update.
    Score all searches in original order; never use future passages for an
    earlier step's reward.
    """
    if coverage_weight < 0 or answerability_weight < 0:
        raise ValueError('Auxiliary reward weights must be nonnegative')
    question_tokens = terms(question)
    facet_terms = _facets(facets, question_tokens)
    observed_ids = set()
    supported = set()
    best_alignment = 0.0
    rows = []
    for obs in observations:
        before_supported = len(supported)
        before_alignment = best_alignment
        new_docs = 0
        for doc in obs.get('documents', []):
            pid = str(doc.get('id', ''))
            if not pid or pid in observed_ids:
                continue
            observed_ids.add(pid)
            new_docs += 1
            doc_terms = terms(evidence_text(doc))
            overlap = len(question_tokens & doc_terms)
            if len(question_tokens) >= 2 and overlap >= 2:
                best_alignment = max(best_alignment, overlap / len(question_tokens))
            for label, required_terms, distinctive in facet_terms:
                if (label not in supported and len(required_terms & doc_terms) >= 2
                        and distinctive & doc_terms):
                    supported.add(label)
        delta_coverage = ((len(supported) - before_supported) / len(facet_terms)
                          if facet_terms else 0.0)
        delta_answerability = max(0.0, best_alignment - before_alignment)
        coverage_reward = coverage_weight * delta_coverage
        answerability_reward = answerability_weight * delta_answerability
        rows.append({
            'search_number': int(obs['search_number']),
            'eligible_decision': bool(obs.get('eligible_decision', False)),
            'new_visible_passages': new_docs,
            'supported_facets': sorted(supported),
            'scorable_facet_count': len(facet_terms),
            'delta_facet_coverage': round(delta_coverage, 9),
            'cumulative_facet_coverage': round(len(supported) / len(facet_terms), 9) if facet_terms else 0.0,
            'delta_answerability_proxy': round(delta_answerability, 9),
            'cumulative_answerability_proxy': round(best_alignment, 9),
            'facet_reward': round(coverage_reward, 9),
            'answerability_reward': round(answerability_reward, 9),
            'auxiliary_reward': round(coverage_reward + answerability_reward, 9),
        })
    return rows


def enrich_transitions(transitions, reward_rows):
    """Add rewards ONLY for actual RL decisions, mapped by search order.

    Phase 4's original gold-entity reward in the actual/search-prefix logs is
    deliberately not modified. It is still used for counterfactual checks.
    """
    eligible = [r for r in reward_rows if r['eligible_decision']]
    if len(eligible) != len(transitions):
        raise ValueError('Phase 5 reward rows do not match real controller decisions')
    enriched = []
    for (state, action, original_reward), row in zip(transitions, eligible, strict=True):
        enriched.append((state, action, float(original_reward) + row['auxiliary_reward']))
    return enriched
