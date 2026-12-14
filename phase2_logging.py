"""Pure-standard-library, observational diagnostics for the TRQA ReAct controller.

This module does not import TRQA, torch, Qwen, FAISS, or gold judgments.
It must never be called from the policy's decision logic to select an action.
"""

import json
from pathlib import Path


ACTIONS = ("keep", "facet")


def append_jsonl(path, records):
    """Append complete episode records to JSONL; no rewriting previous episodes."""
    path = Path(path)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def q_table_summary(values):
    """Distinguish Q-table updates from actual learned action preferences."""
    nonzero = 0
    preferences = 0
    ties = 0
    keep_preferred = 0
    facet_preferred = 0
    for action_values in values.values():
        keep = float(action_values.get("keep", 0.0))
        facet = float(action_values.get("facet", 0.0))
        if abs(keep) > 1e-12 or abs(facet) > 1e-12:
            nonzero += 1
        if abs(keep - facet) <= 1e-12:
            ties += 1
        else:
            preferences += 1
            if keep > facet:
                keep_preferred += 1
            else:
                facet_preferred += 1
    return {
        "states": len(values),
        "nonzero_states": nonzero,
        "unequal_action_states": preferences,
        "tied_action_states": ties,
        "keep_preferred_states": keep_preferred,
        "facet_preferred_states": facet_preferred,
    }


def q_values_for(values, state):
    if state is None:
        return None
    action_values = values.get(state, {})
    return {action: float(action_values.get(action, 0.0)) for action in ACTIONS}


def changed_action_values(values, transitions, before):
    """Report net Q-value changes per visited (state, action) after an episode.

    This is not a trace of individual Q-learning updates if the same state-action
    pair appears several times in one episode.
    """
    rows = []
    seen = set()
    for state, action, _ in transitions:
        key = (state, action)
        if key in seen:
            continue
        seen.add(key)
        old = float(before[key])
        new = float(values.get(state, {}).get(action, 0.0))
        rows.append({
            "state": state,
            "action": action,
            "q_before": old,
            "q_after": new,
            "q_delta": new - old,
            "changed": abs(new - old) > 1e-12,
        })
    return rows
