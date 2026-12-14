"""Phase 6: tabular credit-assignment and residual-reward ablation.

Training ONLY.  The received transitions must be actual controller decisions,
not Phase 4 counterfactuals. Their rewards already include Phase 5 shaping;
this module never reads future evidence to construct a policy state.

For residual aggregation the ENTIRE intermediate reward (entity-recall plus
Phase 5 auxiliary reward) is multiplied by beta*(1-EM). This is a deliberately
simple controller-level analogy to SubSearch, not its GRPO objective.
"""

import math

SCHEMA_VERSION = 'phase6-episodic-credit-v1'
METHODS = ('q_learning', 'monte_carlo')
AGGREGATIONS = ('additive', 'residual')
ALPHA = 0.2
GAMMA = 0.9


def _check_episode(transitions, correct, *, method, aggregation, beta, alpha, gamma, actions):
    if method not in METHODS:
        raise ValueError(f'Unsupported credit assignment: {method}')
    if aggregation not in AGGREGATIONS:
        raise ValueError(f'Unsupported reward aggregation: {aggregation}')
    if not math.isfinite(float(correct)) or float(correct) not in (0.0, 1.0):
        raise ValueError('Terminal EM must be 0 or 1')
    for name, value, low, high in (
        ('beta', beta, 0, 1), ('alpha', alpha, 0, 1), ('gamma', gamma, 0, 1)
    ):
        if not math.isfinite(float(value)) or not low <= float(value) <= high:
            raise ValueError(f'{name} must be finite and between {low} and {high}')
    if not actions or len(set(actions)) != len(actions):
        raise ValueError('Invalid controller action set')
    for state, action, reward in transitions:
        if not isinstance(state, str) or not state or action not in actions:
            raise ValueError('Invalid real-controller transition')
        if not math.isfinite(float(reward)):
            raise ValueError('Intermediate rewards must be finite')


def update_episode(values, transitions, correct, *, method='q_learning',
                   aggregation='additive', beta=1.0, alpha=ALPHA, gamma=GAMMA,
                   actions=('keep', 'facet'), exact_match_weight=1.0):
    """Update a tabular controller from one REAL completed trajectory.

    - q_learning: exact Phase 5 backward, one-step, MAX-next-action update when
      aggregation=additive. The terminal bonus is on the LAST decision.
    - monte_carlo: compute full discounted returns using the sampled terminal
      outcome, with no Q bootstrapping. Apply visits in chronological order.
    - residual: gate ALL intermediate rewards by beta*(1-EM); correct answers
      receive only the terminal bonus. No extra terminal residual bonus is added.

    A single visit to an (s,a) yields one alpha update, including repeated
    visits; no counterfactual arms or qrels are accessed here.
    Returns chronological audit rows; Q updates are applied in place.
    """
    _check_episode(transitions, correct, method=method, aggregation=aggregation,
                   beta=beta, alpha=alpha, gamma=gamma, actions=actions)
    if not math.isfinite(float(exact_match_weight)) or exact_match_weight < 0:
        raise ValueError('exact_match_weight must be nonnegative and finite')
    if not transitions:
        return []
    em = float(correct)
    factor = 1.0 if aggregation == 'additive' else float(beta) * (1.0 - em)
    rewards = [float(reward) * factor for _, _, reward in transitions]
    n = len(transitions)
    terminal_bonus = float(exact_match_weight) * em
    returns = [0.0] * n
    next_return = 0.0
    for i in range(n - 1, -1, -1):
        # Terminal reward occurs with the final decision, as in Phase 5.
        returns[i] = rewards[i] + (terminal_bonus if i == n - 1 else gamma * next_return)
        next_return = returns[i]
    rows = [None] * n
    order = range(n - 1, -1, -1) if method == 'q_learning' else range(n)
    for i in order:
        state, action, raw_reward = transitions[i]
        if method == 'q_learning':
            if i == n - 1:
                continuation = 0.0
            else:
                next_q = values.get(transitions[i + 1][0], {})
                continuation = gamma * max(float(next_q.get(a, 0.0)) for a in actions)
            target = rewards[i] + (terminal_bonus if i == n - 1 else continuation)
        else:
            continuation = returns[i] - rewards[i] - (terminal_bonus if i == n - 1 else 0.0)
            target = returns[i]
        q = values.setdefault(state, {})
        previous = float(q.get(action, 0.0))
        updated = previous + alpha * (target - previous)
        q[action] = updated
        rows[i] = {
            'decision_index': i, 'decision_count': n, 'state': state, 'action': action,
            'method': method, 'aggregation': aggregation,
            'original_intermediate_reward': float(raw_reward),
            'intermediate_reward_factor': factor,
            'effective_intermediate_reward': rewards[i],
            'terminal_exact_match': em,
            'terminal_reward_here': terminal_bonus if i == n - 1 else 0.0,
            'target': target, 'future_component': continuation,
            # This is the MC target's EXPLICIT terminal component. For TD,
            # earlier Q targets carry only a bootstrap, not a direct return.
            'direct_terminal_target_credit': (terminal_bonus * gamma ** (n - 1 - i)
                                              if method == 'monte_carlo'
                                              else terminal_bonus if i == n - 1 else 0.0),
            'q_before': previous, 'q_after': updated,
        }
    return rows
