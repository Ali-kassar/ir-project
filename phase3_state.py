"""Phase 3: compact, observable, label-free retrieval-progress state.

This module cannot access gold answers, qrels or final-answer correctness.
It only consumes the query, visible passage IDs and Phase 2 facet-plan history.
The 'stage' is a search-number bucket, NOT a hard remaining-search budget:
MAX_ITER in ReAct counts iterations, not necessarily E5 search calls.
"""

from dataclasses import asdict, dataclass
from typing import Any

from phase2_facets import normalize, select_unused_facet

SCHEMA_VERSION = "phase3-progress-state-v1"
LOW_NOVELTY_THRESHOLD = 1.0 / 3.0  # top-3: zero or one new result
OVERLAP_HIGH_THRESHOLD = 0.5
STAGNATION_THRESHOLD = 2


@dataclass(frozen=True)
class StateFeatures:
    stage: str
    repeated_query: int
    overlap: str
    stagnation: int
    facet_progress: str


def state_features(*, search_number: int, proposed_query: str,
                   seen_queries: set[str], previous_overlap: float,
                   low_novelty_streak: int, facet_plan: dict | None,
                   used_facets: set[str], previous_queries: list[str]) -> StateFeatures:
    """Return ONLY pre-decision features. No hidden labels or future hits."""
    if search_number < 2:
        raise ValueError("The first search is not an RL decision")
    if not 0.0 <= previous_overlap <= 1.0:
        raise ValueError("previous_overlap must be between 0 and 1")
    stage = "early" if search_number <= 3 else "late"
    repeated = int(normalize(proposed_query) in seen_queries)
    overlap = "high" if previous_overlap >= OVERLAP_HIGH_THRESHOLD else "low"
    stagnant = int(low_novelty_streak >= STAGNATION_THRESHOLD)
    if facet_plan is None:
        facet = "unplanned"
    else:
        available = select_unused_facet(facet_plan, proposed_query,
                                        previous_queries, used_facets)
        facet = "available" if available is not None else "exhausted"
    return StateFeatures(stage, repeated, overlap, stagnant, facet)


def state_key(features: StateFeatures) -> str:
    """Versioned, deterministic string key for the unchanged tabular controller."""
    return (
        f"p3|stage={features.stage}|repeat={features.repeated_query}"
        f"|overlap={features.overlap}|stuck={features.stagnation}"
        f"|facets={features.facet_progress}"
    )


def observation_update(previous_streak: int, seen_passages: set[Any],
                       visible_passage_ids: set[Any]) -> dict:
    """Update history AFTER retrieval; values affect the NEXT decision only.

    Stagnation means two consecutive searches with <= 1/3 new passages.
    It does NOT mean two zero-gold-hit searches (gold isn't observable).
    """
    new = len(visible_passage_ids - seen_passages)
    total = len(visible_passage_ids)
    novelty = new / total if total else 0.0
    overlap = 1.0 - novelty
    streak = (previous_streak + 1 if novelty <= LOW_NOVELTY_THRESHOLD + 1e-10 else 0)
    return {
        "new_visible_passages": new,
        "visible_passages": total,
        "novelty_fraction": novelty,
        "overlap_fraction": overlap,
        "low_novelty_streak": streak,
    }


def features_dict(features: StateFeatures | None) -> dict | None:
    return asdict(features) if features is not None else None
