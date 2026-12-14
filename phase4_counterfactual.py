"""Phase 4: training-only, same-prefix immediate counterfactual comparison.

This module never selects the controller's actual action, accesses test labels,
or produces extra observations for the ReAct agent. A pairwise preference
adjustment is a modest auxiliary training heuristic, not a Bellman update for
the unchosen action or an estimate of its terminal outcome.
"""

from contextlib import contextmanager
import hashlib
import random

SCHEMA_VERSION = "phase4-same-prefix-pairwise-v1"


def select_probes(snapshots, qid, max_per_question):
    """Deterministic sampling independent of relevance and observed rewards.

    0 probes means all eligible decisions. The selection is done only after
    ReAct has completed the whole question.
    """
    if max_per_question < 0:
        raise ValueError("max_per_question must be >= 0")
    ordered = sorted(snapshots, key=lambda x: hashlib.sha256(
        f"phase4-v1:{qid}:{x['search_number']}".encode("utf-8")
    ).digest())
    return ordered[:max_per_question] if max_per_question else ordered


def entity_set(passages, entity_id):
    return {str(entity_id(pid)) for pid in passages}


def score_pair(*, prior_ids, keep_ids, facet_ids, gold_entities,
               entity_id, recall_weight, selected):
    """Judge both immediate actions from exactly the SAME prior passage set.

    Only call during training, after the actual ReAct episode is over.
    The gold set must not be used by facet generation or the retriever.
    """
    if selected not in ("keep", "facet"):
        raise ValueError("selected must be keep or facet")
    gold = set(map(str, gold_entities))
    prior = set(map(str, prior_ids))
    keep, facet = set(map(str, keep_ids)), set(map(str, facet_ids))
    covered = entity_set(prior, entity_id) & gold
    available = gold - covered
    keep_new = entity_set(keep, entity_id) & available
    facet_new = entity_set(facet, entity_id) & available
    denominator = len(gold)
    keep_reward = recall_weight * len(keep_new) / denominator if denominator else 0.0
    facet_reward = recall_weight * len(facet_new) / denominator if denominator else 0.0
    union = keep | facet
    jaccard = len(keep & facet) / len(union) if union else 1.0
    difference = facet_reward - keep_reward
    verdict = "facet" if difference > 0 else "keep" if difference < 0 else "tie"
    return {
        "keep_new_gold_entities": len(keep_new),
        "facet_new_gold_entities": len(facet_new),
        "keep_reward": keep_reward,
        "facet_reward": facet_reward,
        "selected_reward": keep_reward if selected == "keep" else facet_reward,
        "counterfactual_reward": facet_reward if selected == "keep" else keep_reward,
        "reward_difference_facet_minus_keep": difference,
        "winner": verdict,
        "passage_jaccard": jaccard,
        "passage_overlap_count": len(keep & facet),
        "keep_passage_count": len(keep),
        "facet_passage_count": len(facet),
        "seen_passage_count": len(prior),
    }


def apply_pairwise_preference(values, state, pair, weight, *, actions=("keep", "facet")):
    """Optional additive *ranking* update to existing Q-values.

    The chosen path already received full Q-learning and terminal reward.
    The shadow search provides only IMMEDIATE retrieval reward, so it must NOT
    be used as if it were a full counterfactual return/next-state Bellman target.

    A small symmetric zero-sum margin moves the action gap towards the observed
    better immediate choice. A tie (including zero/zero) does nothing.
    Values are updated without creating keys on ties/disabled runs.
    """
    if weight < 0:
        raise ValueError("counterfactual weight must be nonnegative")
    if tuple(actions) != ("keep", "facet"):
        raise ValueError("unexpected action names")
    delta = float(pair["reward_difference_facet_minus_keep"])
    if weight == 0 or abs(delta) < 1e-12:
        return {"updated": False, "q_before": None, "q_after": None, "margin": 0.0}
    q = values.setdefault(state, {})
    before = {action: float(q.get(action, 0.0)) for action in actions}
    # Center the adjustment so the amount of preference shaping is explicit.
    margin = float(weight) * delta / 2.0
    q["facet"] = before["facet"] + margin
    q["keep"] = before["keep"] - margin
    after = {action: float(q[action]) for action in actions}
    return {"updated": True, "q_before": before, "q_after": after, "margin": margin}


@contextmanager
def preserved_rng():
    """Avoid consuming global randomness that could alter later ReAct episodes.

    Lazy optional imports keep CPU-only testing possible. This cannot guarantee
    isolation of internal model caches or nondeterministic GPU kernels.
    """
    py_rng = random.getstate()
    try:
        import numpy as np
        np_rng = np.random.get_state()
    except ImportError:
        np = None
        np_rng = None
    try:
        import torch
        torch_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    except ImportError:
        torch = None
        torch_rng = cuda_rng = None
    try:
        yield
    finally:
        random.setstate(py_rng)
        if np is not None:
            np.random.set_state(np_rng)
        if torch is not None:
            torch.random.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
