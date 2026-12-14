"""Phase 6: compare backward Q-learning, Monte Carlo returns, and residual gating."""

import argparse
import copy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

import run_single_step_qwen as setup
from phase2_logging import append_jsonl, changed_action_values, q_table_summary, q_values_for
from phase2_facets import SCHEMA_VERSION as FACET_SCHEMA, plan_messages, parse_facet_plan, select_unused_facet
from phase3_state import (SCHEMA_VERSION as STATE_SCHEMA, state_features, state_key,
                          observation_update, features_dict)
from phase4_counterfactual import (SCHEMA_VERSION as CF_SCHEMA, select_probes,
                                   score_pair, apply_pairwise_preference, preserved_rng)
from phase5_rewards import (SCHEMA_VERSION as REWARD_SCHEMA, evidence_text,
                            score_episode, enrich_transitions)
from phase6_credit import (SCHEMA_VERSION as CREDIT_SCHEMA, METHODS, AGGREGATIONS,
                           update_episode, ALPHA, GAMMA)


ACTIONS = ("keep", "facet")
SEED = 42
SPLIT_VERSION = "wiki2-validation-sha256-mod5-v1"
TOP_K = 3
MAX_ITER = 20
VALIDATION_QUERIES = setup.WIKI2 / "validation/queries_wiki2_val.jsonl"
VALIDATION_QRELS = VALIDATION_QUERIES.with_name("trec_qrels_wiki2_val.txt")
TEST_QUERIES = setup.WIKI2 / "test/queries_wiki2_test.jsonl"
TEST_QRELS = TEST_QUERIES.with_name("trec_qrels_wiki2_test.txt")
RECALL_WEIGHT = 0.25
EXACT_MATCH_WEIGHT = 1.0
DEFAULT_CF_WEIGHT = 0.5
DEFAULT_CF_PROBES_PER_QUESTION = 1
DEFAULT_FACET_COVERAGE_WEIGHT = 0.05
DEFAULT_ANSWERABILITY_WEIGHT = 0.05
DEFAULT_RESIDUAL_BETA = 1.0


def select_questions(records, training, limit):
    """Choose disjoint partitions by ID, then apply the run limit."""
    selected = []
    for qid, row in records.items():
        held_out = int(hashlib.sha256(qid.encode("utf-8")).hexdigest(), 16) % 5 == 0
        if held_out == (not training):
            selected.append(row)
    return selected[:limit] if limit else selected


def normalize(text):
    return " ".join(text.casefold().split())


class Controller:
    def __init__(self, training, values=None, credit_assignment="q_learning",
                 reward_aggregation="additive", residual_beta=DEFAULT_RESIDUAL_BETA):
        self.training = training
        self.values = {} if values is None else values
        self.rng = random.Random(SEED)
        self.updates = 0
        self.credit_assignment = credit_assignment
        self.reward_aggregation = reward_aggregation
        self.residual_beta = residual_beta

    def choose(self, state):
        if self.training and self.rng.random() < 0.30:
            return self.rng.choice(ACTIONS)
        values = self.values.get(state, {})
        return max(ACTIONS, key=lambda action: values.get(action, 0.0))

    def finish(self, transitions, correct):
        """Learn from real action trajectory only, after final-answer scoring."""
        if not self.training:
            return []
        rows = update_episode(
            self.values, transitions, correct,
            method=self.credit_assignment, aggregation=self.reward_aggregation,
            beta=self.residual_beta, alpha=ALPHA, gamma=GAMMA,
            actions=ACTIONS, exact_match_weight=EXACT_MATCH_WEIGHT,
        )
        self.updates += len(rows)
        return rows


def write_json(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("train", "baseline", "eval", "always_facet"))
    parser.add_argument("--limit", type=int, default=5, help="0 runs all questions in this partition")
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip this many questions in an evaluation partition")
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="Legacy validation partition or the official Wiki2 test set")
    parser.add_argument("--policy", type=Path, help="Policy JSON saved by a training run")
    parser.add_argument("--seed", type=int, default=42, help="Independent reproducible training/evaluation seed")
    parser.add_argument("--output-dir", type=Path,
                        help="Explicit fresh results directory (enables Slurm job scripts)")
    parser.add_argument("--cf-weight", type=float, default=DEFAULT_CF_WEIGHT,
                        help="Auxiliary pairwise Q-value preference strength; 0 disables Phase 4")
    parser.add_argument("--cf-probes-per-question", type=int,
                        default=DEFAULT_CF_PROBES_PER_QUESTION,
                        help="Training-only shadow decisions per completed episode; 0 probes all")
    parser.add_argument("--facet-coverage-weight", type=float,
                        default=DEFAULT_FACET_COVERAGE_WEIGHT,
                        help="Training-only lexical evidence coverage bonus; 0 disables")
    parser.add_argument("--answerability-weight", type=float,
                        default=DEFAULT_ANSWERABILITY_WEIGHT,
                        help="Training-only original-question evidence-alignment bonus; 0 disables")
    parser.add_argument("--credit-assignment", choices=METHODS, default="q_learning",
                        help="Completed-trajectory update: backward Q-learning or Monte Carlo")
    parser.add_argument("--reward-aggregation", choices=AGGREGATIONS, default="additive",
                        help="Additive Phase 5 reward or SubSearch-inspired residual gate")
    parser.add_argument("--residual-beta", type=float, default=DEFAULT_RESIDUAL_BETA,
                        help="Residual coefficient, applied to all intermediate rewards only on failures")
    options = parser.parse_args()
    global SEED
    SEED = options.seed
    if not (0 <= SEED < 2**32):
        parser.error("--seed must be an unsigned 32-bit integer")
    if options.split == "test" and options.mode == "train":
        parser.error("--split test is for evaluation only")
    if options.offset < 0 or (options.offset and options.mode == "train"):
        parser.error("--offset must be nonnegative and is only supported for evaluation")
    for field in ("policy", "output_dir"):
        path = getattr(options, field)
        if path is not None:
            setattr(options, field, path.resolve())
    if options.limit < 0:
        parser.error("--limit must be zero or positive")
    if not (0 <= options.cf_weight <= 1):
        parser.error("--cf-weight must be between 0 and 1")
    if options.cf_probes_per_question < 0:
        parser.error("--cf-probes-per-question must be nonnegative")
    if not (0 <= options.facet_coverage_weight <= 1):
        parser.error("--facet-coverage-weight must be between 0 and 1")
    if not (0 <= options.answerability_weight <= 1):
        parser.error("--answerability-weight must be between 0 and 1")
    if not (0 <= options.residual_beta <= 1) or not math.isfinite(options.residual_beta):
        parser.error("--residual-beta must be finite and between 0 and 1")
    if (options.mode == "eval") != (options.policy is not None):
        parser.error("--policy is required in eval mode only")

    training = options.mode == "train"
    dataset_queries = TEST_QUERIES if options.split == "test" else VALIDATION_QUERIES
    dataset_qrels = TEST_QRELS if options.split == "test" else VALIDATION_QRELS
    for path in (VALIDATION_QUERIES, VALIDATION_QRELS, dataset_queries, dataset_qrels,
                 setup.CORPUS, setup.INDEX, setup.E5 / "model.safetensors",
                 setup.QWEN / "config.json"):
        if not path.is_file() or not os.access(path, os.R_OK):
            parser.error(f"Cannot read {path}")
    if options.output_dir is not None and options.output_dir.exists():
        parser.error(f"Output directory already exists: {options.output_dir}")
    metadata = {
        "split": SPLIT_VERSION, "seed": SEED, "top_k": TOP_K, "max_iter": MAX_ITER,
        "recall_reward_weight": RECALL_WEIGHT, "exact_match_reward_weight": EXACT_MATCH_WEIGHT,
        "controller_action_design": "keep_vs_question_facets_v1", "facet_schema": FACET_SCHEMA,
        "controller_state_schema": STATE_SCHEMA,
        "controller_learning_schema": CF_SCHEMA,
        "counterfactual_weight": options.cf_weight,
        "counterfactual_probes_per_question": options.cf_probes_per_question,
        "intrinsic_reward_schema": REWARD_SCHEMA,
        "facet_coverage_weight": options.facet_coverage_weight,
        "answerability_weight": options.answerability_weight,
        "credit_assignment_schema": CREDIT_SCHEMA,
        "credit_assignment": options.credit_assignment,
        "reward_aggregation": options.reward_aggregation,
        "residual_beta": options.residual_beta,
        "alpha": ALPHA, "gamma": GAMMA,
        "queries_sha256": hashlib.sha256(VALIDATION_QUERIES.read_bytes()).hexdigest(),
        "qrels_sha256": hashlib.sha256(VALIDATION_QRELS.read_bytes()).hexdigest(),
    }
    values = None
    if options.policy is not None:
        policy = json.loads(options.policy.read_text(encoding="utf-8"))
        if policy["protocol"] != metadata or not policy["updates"]:
            parser.error("Use a policy with training updates from this dataset and configuration")
        values = policy["values"]
        print(f"Loaded policy with {policy['updates']} updates from {options.policy}", flush=True)
    controller = Controller(training, values, options.credit_assignment,
                            options.reward_aggregation, options.residual_beta)
    counterfactual_updates = [0]

    os.environ.setdefault("HF_HOME", str(setup.WORK / ".hf_cache"))
    os.chdir(setup.REPO)
    sys.path.insert(0, str(setup.REPO))
    sys.dont_write_bytecode = True

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        parser.error("Run inside a Slurm allocation with two usable CUDA GPUs")

    from c5_task_evaluation import run_evalution as runner
    from c5_task_evaluation.methods.retrieval_augmented_models import BasicRAG, ReAct_Model
    from c5_task_evaluation.metrics.generation_eval_metrics import soft_exact_match
    from c5_task_evaluation.metrics.retrieval_eval_metrics import extract_entity_id
    from c5_task_evaluation.src import retrieval_models_local as retrieval
    from c5_task_evaluation.src.llm_generator import LLMGenerator_hf_local

    _, records = runner.load_dataset(dataset_queries)
    if options.split == "test":
        rows = list(records.values())
    else:
        rows = select_questions(records, training, 0)
    end = options.offset + options.limit if options.limit else None
    rows = rows[options.offset:end]
    if not rows:
        parser.error("No questions selected")
    if options.output_dir is None:
        output = Path(tempfile.mkdtemp(prefix=f"qwen-react-progress-rl-{options.mode}.", dir=setup.WORK))
    else:
        output = options.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"Results directory: {output}", flush=True)
    queries = output / "selected_queries.jsonl"
    with queries.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    answers = {row["qid"]: row["answer"] for row in rows} if training else {}
    # Audit-only answers are read AFTER super().inference() completes.
    # They are never provided to Qwen, search, controller.choose(), or state.
    audit_answers = {row["qid"]: row.get("answer") for row in rows}
    counts = Counter()

    def save_progress():
        write_json(output / "controller_summary.json", {
            "protocol": metadata, "mode": options.mode,
            "split": options.split, "offset": options.offset,
            "selected_qids": [row["qid"] for row in rows],
            "counts": dict(counts), "updates": controller.updates,
            "counterfactual_updates": counterfactual_updates[0],
        })
        if training:
            write_json(output / "policy.json", {
                "protocol": metadata, "updates": controller.updates,
                "values": controller.values,
                "counterfactual_updates": counterfactual_updates[0],
            })

    def setup_cluster(agent, device, args):
        agent.args = args
        config = json.loads((setup.QWEN / "config.json").read_text(encoding="utf-8"))
        if config["model_type"] != "qwen2" or config["tie_word_embeddings"]:
            raise ValueError("This device map requires Qwen2 with untied embeddings")
        layers = config["num_hidden_layers"]
        device_map = {
            "model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1,
            **{f"model.layers.{i}": int(i >= layers // 2) for i in range(layers)},
        }
        model = AutoModelForCausalLM.from_pretrained(
            setup.QWEN, dtype=torch.float16, device_map=device_map, local_files_only=True,
        ).eval()
        model.generation_config.top_p = 0.9
        tokenizer = AutoTokenizer.from_pretrained(setup.QWEN, local_files_only=True)
        input_device = model.get_input_embeddings().weight.device
        agent.generator = LLMGenerator_hf_local(model, tokenizer, input_device, args)
        args.index_dir = str(setup.INDEX.parent)
        print("Qwen loaded. Loading live E5 and CPU FAISS.", flush=True)
        with patch.dict(retrieval.MODEL2PATH, {"e5": str(setup.E5)}):
            agent.retriever = retrieval.DenseRetriever(args)
        if agent.retriever.index.ntotal != len(agent.retriever.corpus):
            raise ValueError("FAISS vector count does not match corpus row count")
        if agent.retriever.index.d != agent.retriever.encoder.model.config.hidden_size:
            raise ValueError("FAISS vector dimension does not match E5")

    class ClusterReAct(ReAct_Model):
        def __init__(self, device, args):
            with patch.object(BasicRAG, "__init__", setup_cluster):
                super().__init__(device, args)

        def inference(self, question, generation_temp=0.7, qid=None):
            self.question = question
            self.searches = []
            self.seen_queries = set()
            self.seen_passages = set()
            self.last_novelty = 0
            self.last_overlap = 0.0  # Computed only from previous retrieval evidence.
            self.low_novelty_streak = 0
            self.last_titles = []
            self.transitions = []
            self.phase3_search_events = []
            self.phase4_prefixes = []
            self.phase4_comparisons = []
            self.phase4_shadow_e5_calls = 0
            self.phase4_shadow_qwen_calls = 0
            self.phase4_preference_updates = 0
            self.phase5_observations = []  # Real retrieved evidence only; training-only.
            self.phase5_signals = []
            self.phase5_plan = None
            self.phase5_plan_calls = 0
            self.phase6_credit_rows = []
            self.facet_plan = None
            self.facet_used = set()
            self.facet_plan_generations = 0
            self.facet_plan_raw = None
            self.gold_entities = {
                extract_entity_id(pid) for pid in self.args.qrels.get(qid, [])
            } if training else set()
            self.covered_gold = set()

            path, prediction = super().inference(question, generation_temp, qid)
            # Diagnostic snapshots are observational only; Q-learning is unchanged.
            q_before = {
                (state, action): float(controller.values.get(state, {}).get(action, 0.0))
                for state, action, _ in self.transitions
            } if training else {}
            updates_before = controller.updates
            if training:
                gold = answers[qid]
                if isinstance(gold, dict):
                    gold = gold["value"]
                correct = soft_exact_match(prediction, gold, decimals=3)["exact_match"]
                if (self.transitions and
                        (options.facet_coverage_weight > 0 or options.answerability_weight > 0)):
                    # No future labels are used: only original question + REAL
                    # evidence. Generate the same independent facet targets
                    # for any action history, after ReAct has fully answered.
                    if options.facet_coverage_weight > 0:
                        with preserved_rng():
                            reply, _ = self.generator.generate(
                                plan_messages(self.question, []),
                                max_new_tokens=220, do_sample=False, temperature=None,
                            )
                        self.phase5_plan = parse_facet_plan(self.question, reply, [])
                        self.phase5_plan_calls = 1
                    facets = (self.phase5_plan or {}).get("facets", [])
                    self.phase5_signals = score_episode(
                        self.question, self.phase5_observations, facets,
                        coverage_weight=options.facet_coverage_weight,
                        answerability_weight=options.answerability_weight,
                    )
                    self.transitions = enrich_transitions(self.transitions, self.phase5_signals)
                    # Make the auxiliary reward breakdown auditable, without
                    # ever exposing it to ReAct or the action selector.
                    for event, shaped in zip(self.phase3_search_events,
                                             self.phase5_signals, strict=True):
                        event["phase5_auxiliary_reward"] = shaped["auxiliary_reward"]
                        event["phase5_facet_delta"] = shaped["delta_facet_coverage"]
                        event["phase5_alignment_delta"] = shaped["delta_answerability_proxy"]
                self.phase6_credit_rows = controller.finish(self.transitions, correct)
                # Shadow calls run AFTER the complete real ReAct trajectory and
                # its ordinary Q-learning update. They cannot enter the LLM
                # observation history or change earlier policy decisions.
                if options.cf_weight > 0 and self.phase4_prefixes:
                    self.run_phase4_probes(qid)
            # Eval labels are consulted only AFTER all search and answer actions.
            # No labels enter the policy state or the LLM prompt.
            if training:
                diagnostic_em = float(correct)
                diagnostic_score_error = None
            else:
                try:
                    audit_gold = audit_answers[qid]
                    if audit_gold is None:
                        raise ValueError("Missing gold numeric answer for posthoc scoring")
                    if isinstance(audit_gold, dict):
                        audit_gold = audit_gold["value"]
                    diagnostic_em = float(soft_exact_match(prediction, audit_gold, decimals=3)["exact_match"])
                    diagnostic_score_error = None
                except Exception as exc:
                    diagnostic_em = None
                    diagnostic_score_error = str(exc)
            for event, step in zip(
                self.searches, (step for step in path if step.get("action_type") == "search"),
                strict=True,
            ):
                if options.mode != "baseline":
                    step["controller"] = event
                counts["searches"] += 1
                counts[event["action"]] += 1
                counts["applied_facets"] += event["action"] == "facet" and event["executed_query"] != event["proposed_query"]
            counts["questions"] += 1
            counts["phase4_comparisons"] += len(self.phase4_comparisons)
            counts["phase4_shadow_e5_calls"] += self.phase4_shadow_e5_calls
            counts["phase4_shadow_qwen_calls"] += self.phase4_shadow_qwen_calls
            counts["phase4_preference_updates"] += self.phase4_preference_updates
            counts["phase5_plan_calls"] += self.phase5_plan_calls
            counts["phase6_credit_updates"] += len(self.phase6_credit_rows)
            counts["phase5_auxiliary_total"] += sum(
                row["auxiliary_reward"] for row in self.phase5_signals if row["eligible_decision"]
            )
            counts["controller_decisions"] += sum(e["state"] is not None for e in self.searches)
            counts["questions_with_decisions"] += any(e["state"] is not None for e in self.searches)
            save_progress()
            # Each record is written only AFTER an episode finishes. This does
            # not participate in action selection or Q-learning updates.
            for event in self.phase3_search_events:
                event["qid"] = str(qid)
                event["mode"] = options.mode
            append_jsonl(output / "phase3_searches.jsonl", self.phase3_search_events)
            if self.phase4_comparisons:
                append_jsonl(output / "phase4_pairs.jsonl", self.phase4_comparisons)
            if self.phase5_signals:
                append_jsonl(output / "phase5_rewards.jsonl", [
                    {"qid": str(qid), "mode": options.mode, **row}
                    for row in self.phase5_signals
                ])
            if self.phase6_credit_rows:
                append_jsonl(output / "phase6_credit.jsonl", [
                    {"qid": str(qid), "mode": options.mode, **row}
                    for row in self.phase6_credit_rows
                ])
            changes = changed_action_values(controller.values, self.transitions, q_before) if training else []
            for row in changes:
                row["qid"] = str(qid)
                row["mode"] = options.mode
            append_jsonl(output / "phase3_q_changes.jsonl", changes)
            if self.facet_plan is not None:
                append_jsonl(output / "phase3_plans.jsonl", [{
                    "qid": str(qid), "mode": options.mode,
                    "plan": self.facet_plan,
                    "raw_generation": str(self.facet_plan_raw),
                    "used_facet_names": sorted(self.facet_used),
                }])
            append_jsonl(output / "phase3_episodes.jsonl", [{
                "qid": str(qid), "mode": options.mode,
                "final_prediction": str(prediction),
                "final_exact_match": diagnostic_em,
                "posthoc_scoring_error": diagnostic_score_error,
                "search_count": len(self.searches),
                "controller_opportunities": sum(e["state"] is not None for e in self.searches),
                "facet_selected": sum(e["action"] == "facet" for e in self.searches),
                "facet_executed": sum(e["action"] == "facet" and
                                       e["executed_query"] != e["proposed_query"]
                                       for e in self.searches),
                "facet_plan_generations": self.facet_plan_generations,
                "facet_plan_status": self.facet_plan.get("status") if self.facet_plan else None,
                "facet_names_used": sorted(self.facet_used),
                "unique_passages_seen": len(self.seen_passages),
                "final_low_novelty_streak": self.low_novelty_streak,
                "q_updates_this_episode": controller.updates - updates_before,
                "phase4_probes": len(self.phase4_comparisons),
                "phase4_shadow_e5_calls": self.phase4_shadow_e5_calls,
                "phase4_shadow_qwen_calls": self.phase4_shadow_qwen_calls,
                "phase4_preference_updates": self.phase4_preference_updates,
                "phase5_plan_calls": self.phase5_plan_calls,
                "phase6_credit_assignment": options.credit_assignment,
                "phase6_reward_aggregation": options.reward_aggregation,
                "phase6_credit_updates": len(self.phase6_credit_rows),
                "phase6_effective_intermediate_reward": sum(
                    r["effective_intermediate_reward"] for r in self.phase6_credit_rows
                ),
                "phase5_plan_status": self.phase5_plan.get("status") if self.phase5_plan else None,
                "phase5_eligible_auxiliary_reward": sum(
                    r["auxiliary_reward"] for r in self.phase5_signals if r["eligible_decision"]
                ),
                "q_table": q_table_summary(controller.values),
            }])
            return path, prediction


        def run_phase4_probes(self, qid):
            """Training-only shadow search; no ReAct observations or online action changes.

            A shadow facet uses exactly the prior history/titles and the facet
            plan, if one existed, at the relevant decision. Neither future
            passages nor gold labels can influence candidate generation.
            """
            chosen = select_probes(self.phase4_prefixes, str(qid),
                                   options.cf_probes_per_question)
            with preserved_rng():
                for prefix in chosen:
                    proposed = prefix["proposed_query"]
                    selected = prefix["selected_action"]
                    executed = prefix["executed_query"]
                    actual_ids = list(prefix["actual_ids"])
                    facet_info = None
                    source = "selected_action"
                    if selected == "facet":
                        facet_query = executed
                        facet_ids = actual_ids
                        keep_query = proposed
                    else:
                        keep_query = proposed
                        keep_ids = actual_ids
                        plan = prefix["facet_plan_before"]
                        source = "cached_before_decision"
                        if plan is None:
                            # This plan is generated from the SAME information
                            # that would have been visible at the decision.
                            reply, _ = self.generator.generate(
                                plan_messages(self.question, prefix["prior_titles"]),
                                max_new_tokens=220, do_sample=False, temperature=None,
                            )
                            self.phase4_shadow_qwen_calls += 1
                            plan = parse_facet_plan(self.question, reply,
                                                    prefix["prior_titles"])
                            source = "shadow_generated_from_prefix"
                        facet_info = select_unused_facet(
                            plan, proposed, prefix["previous_queries"],
                            set(prefix["used_facets_before"]),
                        )
                        facet_query = facet_info["query"] if facet_info else proposed
                        if facet_query == proposed:
                            facet_ids = keep_ids
                        else:
                            docs = self.retriever.search(
                                facet_query, num=TOP_K, return_score=False, qid=qid,
                            )
                            self.phase4_shadow_e5_calls += 1
                            facet_ids = [str(d["id"]) for d in docs]
                    if selected == "facet":
                        if keep_query == facet_query:
                            keep_ids = facet_ids
                        else:
                            docs = self.retriever.search(
                                keep_query, num=TOP_K, return_score=False, qid=qid,
                            )
                            self.phase4_shadow_e5_calls += 1
                            keep_ids = [str(d["id"]) for d in docs]
                    pair = score_pair(
                        prior_ids=prefix["prior_ids"],
                        keep_ids=keep_ids, facet_ids=facet_ids,
                        gold_entities=self.gold_entities,
                        entity_id=extract_entity_id, recall_weight=RECALL_WEIGHT,
                        selected=selected,
                    )
                    # The recorded actual-trajectory reward must match the
                    # counterfactual scorer for the selected action.
                    if abs(pair["selected_reward"] - prefix["actual_reward"]) > 1e-8:
                        raise RuntimeError(
                            "Phase 4 selected-arm reward mismatch; refusing "
                            f"auxiliary update for {qid} search {prefix['search_number']}"
                        )
                    adjustment = apply_pairwise_preference(
                        controller.values, prefix["state"], pair,
                        options.cf_weight, actions=ACTIONS,
                    )
                    if adjustment["updated"]:
                        counterfactual_updates[0] += 1
                        self.phase4_preference_updates += 1
                    self.phase4_comparisons.append({
                        "qid": str(qid), "mode": "train", "search_number": prefix["search_number"],
                        "state": prefix["state"], "selected_action": selected,
                        "prior_history_length": len(prefix["previous_queries"]),
                        "proposed_query": proposed, "executed_query": executed,
                        "keep_query": keep_query, "facet_query": facet_query,
                        "facet_name": facet_info["name"] if facet_info else None,
                        "facet_source": source,
                        "facet_identical_to_keep": normalize(facet_query) == normalize(keep_query),
                        "actual_visible_passage_ids": sorted(map(str, actual_ids)),
                        "shadow_visible_passage_ids": sorted(map(
                            str, facet_ids if selected == "keep" else keep_ids)),
                        **pair,
                        "pairwise_update": adjustment,
                        "counterfactual_weight": options.cf_weight,
                        "credit_assignment": "pairwise_immediate_only_no_shadow_bellman",
                    })

        def facet_query(self, proposed):
            """Use a cached, question-specific facet plan; no gold/answer access."""
            if self.facet_plan is None:
                # Lazy: no extra Qwen planning calls for ordinary keep/baseline.
                titles = list(self.last_titles[:5])
                reply, _ = self.generator.generate(
                    plan_messages(self.question, titles),
                    max_new_tokens=220, do_sample=False, temperature=None,
                )
                self.facet_plan_raw = reply
                self.facet_plan = parse_facet_plan(self.question, reply, titles)
                self.facet_plan_generations += 1

            candidate = select_unused_facet(
                self.facet_plan, proposed,
                [item["executed_query"] for item in self.searches],
                self.facet_used,
            )
            if candidate is None:
                return proposed, {
                    "facet_name": None,
                    "facet_plan_status": self.facet_plan["status"],
                    "facet_fallback": "no_eligible_unused_facet",
                }
            self.facet_used.add(candidate["name"])
            return candidate["query"], {
                "facet_name": candidate["name"],
                "facet_plan_status": self.facet_plan["status"],
                "facet_fallback": None,
            }

        def get_observation(self, action_text):
            kind, proposed = self.extract_action_type_entity(action_text)
            if kind != "search":
                return super().get_observation(action_text)

            state = None
            selected = "keep"
            executed = proposed
            # Snapshot pre-decision features before the existing selection call.
            phase2_prior_searches = len(self.searches)
            phase2_prior_passages = len(self.seen_passages)
            phase2_proposed_repeated = normalize(proposed) in self.seen_queries
            phase2_q_before = None
            facet_details = None
            decision_features = None
            prior_streak = self.low_novelty_streak
            prior_overlap = self.last_overlap
            shadow_prefix = None
            if options.mode != "baseline" and self.searches:
                decision_features = state_features(
                    search_number=len(self.searches) + 1,
                    proposed_query=proposed,
                    seen_queries=self.seen_queries,
                    previous_overlap=self.last_overlap,
                    low_novelty_streak=self.low_novelty_streak,
                    facet_plan=self.facet_plan,
                    used_facets=self.facet_used,
                    previous_queries=[e["executed_query"] for e in self.searches],
                )
                state = state_key(decision_features)
                phase2_q_before = q_values_for(controller.values, state)
                if training and options.cf_weight > 0:
                    # Snapshot BEFORE facet_query() can lazily generate a plan
                    # or mark a facet as used. No gold or answer data here.
                    shadow_prefix = {
                        "search_number": len(self.searches) + 1,
                        "state": state,
                        "proposed_query": proposed,
                        "prior_ids": sorted(map(str, self.seen_passages)),
                        "prior_titles": list(self.last_titles[:5]),
                        "previous_queries": [e["executed_query"] for e in self.searches],
                        "used_facets_before": sorted(self.facet_used),
                        "facet_plan_before": copy.deepcopy(self.facet_plan),
                    }
                selected = "facet" if options.mode == "always_facet" else controller.choose(state)
                if selected == "facet":
                    executed, facet_details = self.facet_query(proposed)

            phase2_executed_repeated = normalize(executed) in self.seen_queries
            executed_action = action_text if executed == proposed else f"Search[{executed}]"
            kind, _, docs, ranking, obs, done = super().get_observation(executed_action)
            doc_ids = {doc["id"] for doc in docs}
            phase2_gold_before = len(self.covered_gold)
            progress = observation_update(self.low_novelty_streak, self.seen_passages, doc_ids)
            self.last_novelty = progress["new_visible_passages"]
            self.last_overlap = progress["overlap_fraction"]
            self.low_novelty_streak = progress["low_novelty_streak"]
            self.last_titles = [doc.get("title", "") for doc in docs]
            self.seen_passages.update(doc_ids)
            self.seen_queries.update((normalize(proposed), normalize(executed)))
            if training and (options.facet_coverage_weight > 0 or options.answerability_weight > 0):
                # Record only what the real retrieval returned, with IDs to
                # avoid repeated-passage bonuses. Never include gold labels.
                self.phase5_observations.append({
                    "search_number": phase2_prior_searches + 1,
                    "eligible_decision": state is not None,
                    "documents": [
                        {"id": str(doc["id"]), "title": str(doc.get("title", "")),
                         "text": evidence_text(doc)} for doc in docs
                    ],
                })
            if training and self.gold_entities:
                hits = {extract_entity_id(pid) for pid in doc_ids} & self.gold_entities
                reward = RECALL_WEIGHT * len(hits - self.covered_gold) / len(self.gold_entities)
                self.covered_gold.update(hits)
            else:
                reward = 0.0
            if training and state is not None:
                self.transitions.append((state, selected, reward))
                if shadow_prefix is not None:
                    shadow_prefix.update({
                        "selected_action": selected,
                        "executed_query": executed,
                        "actual_ids": sorted(map(str, doc_ids)),
                        "actual_reward": reward,
                    })
                    self.phase4_prefixes.append(shadow_prefix)
            self.searches.append({
                "state": state, "action": selected, "proposed_query": proposed,
                "executed_query": executed, "new_visible_passages": self.last_novelty,
            })
            self.phase3_search_events.append({
                "search_number": phase2_prior_searches + 1,
                "eligible_decision": state is not None,
                "state": state,
                "state_features": features_dict(decision_features),
                "state_schema": STATE_SCHEMA if state is not None else None,
                "prior_overlap_fraction": prior_overlap,
                "prior_low_novelty_streak": prior_streak,
                "observed_overlap_fraction": progress["overlap_fraction"],
                "observed_novelty_fraction": progress["novelty_fraction"],
                "low_novelty_streak_after": self.low_novelty_streak,
                "selected_action": selected,
                "q_values_before_action": phase2_q_before,
                "proposed_query": proposed,
                "executed_query": executed,
                "facet_changed_query": selected == "facet" and executed != proposed,
                "facet_noop": selected == "facet" and executed == proposed,
                "facet_name": facet_details.get("facet_name") if facet_details else None,
                "facet_plan_status": facet_details.get("facet_plan_status") if facet_details else None,
                "facet_fallback": facet_details.get("facet_fallback") if facet_details else None,
                "proposed_query_seen_before": phase2_proposed_repeated,
                "executed_query_seen_before": phase2_executed_repeated,
                "visible_passages": len(doc_ids),
                "new_visible_passages": self.last_novelty,
                "overlapping_visible_passages": len(doc_ids) - self.last_novelty,
                "passages_seen_before_search": phase2_prior_passages,
                "visible_passage_ids": sorted(str(pid) for pid in doc_ids),
                "visible_passage_titles": [str(doc.get("title", "")) for doc in docs],
                # Unlike rewards, these values are NOT used for policy updates.
                "training_new_gold_entities": (
                    len(self.covered_gold) - phase2_gold_before if training else None
                ),
                "training_gold_entity_total": len(self.gold_entities) if training else None,
                "training_intermediate_reward": reward if training else None,
                "recorded_rl_transition": training and state is not None,
            })
            if executed != proposed:
                # A verification facet may surface excluded/non-answer entities.
                # Do not silently treat search results as qualifying answers.
                if facet_details and facet_details.get("facet_name"):
                    obs = (
                        f"Evidence-discovery facet: {facet_details['facet_name']}. "
                        "Retrieved items are evidence/candidates only; apply ALL "
                        "conditions of the original question before answering.\n"
                        f"Executed search query: {executed}\n{obs}"
                    )
                else:
                    obs = f"Executed search query: {executed}\n{obs}"
            return kind, executed, docs, ranking, obs, done

    save_progress()
    argv = [
        sys.argv[0], "--pipeline", "generation", "--generation_method", "deep_research",
        "--deep_research_model", "react", "--dataset", "qald10_quest", "--subset", options.split,
        "--dataset_file", str(queries), "--qrel_file", str(dataset_qrels),
        "--model", "Qwen/Qwen2.5-7B-Instruct", "--retriever", "e5",
        "--corpus_path", str(setup.CORPUS), "--retrieval_topk", str(TOP_K),
        "--retrieval_eval_ks", "3", "10", "100", "1000", "--max_iter", str(MAX_ITER),
        "--devices", "0", "--seed", str(SEED), "--output_dir", str(output),
    ]
    with patch.object(runner, "ReAct_Model", ClusterReAct), patch.object(sys, "argv", argv):
        status = runner.main()
    if status == 0 and training and controller.updates == 0:
        print("No controller decisions to learn from. Try more training questions with multiple searches.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
