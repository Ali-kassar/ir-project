import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

course = Path("/vol/csedu-nobackup/course/I00041_informationretrieval")
shared = course / "shared"
work = Path(__file__).resolve().parent
repo = work / "total-recall-qa"
wiki2 = repo / "dataset/TRQA/wiki2"
corpus = shared / "trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
id_to_row = corpus.with_name(f"id2idx_{corpus.stem}.json")
qwen = shared / "Qwen2.5-7B-Instruct"
e5 = (work / ".hf_cache/hub/models--intfloat--e5-base-v2/snapshots" / "f52bf8ec8c7124536f0efb74aca902b2995e5bcd")
index = shared / "trqa_experiments/indices/wiki_partial/e5_partial/e5_Flat.index"
saved_runs = course / "users/haseebishaq-group20/total-recall-qa/run_output/full"

def main():
    parser = argparse.ArgumentParser(description="Run single-step Qwen or ReAct on Wiki2.")
    parser.add_argument("--mode", choices=("single", "react"), default="single")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int, default=3, help="0 runs the full split")
    options = parser.parse_args()
    if options.limit < 0:
        parser.error("--limit cannot be negative")
    split = options.split
    split_dir = wiki2 / ("validation" if split == "val" else "test")
    queries = split_dir / f"queries_wiki2_{split}.jsonl"
    qrels = split_dir / f"trec_qrels_wiki2_{split}.txt"
    ranking = saved_runs / f"qald10_quest_{split}/retrieval_e5/evaluation_results.txt"

    # Set up the cache and repo
    os.environ.setdefault("HF_HOME", str(work / ".hf_cache"))
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.dont_write_bytecode = True

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from c5_task_evaluation import run_evalution as runner
    from c5_task_evaluation.methods.retrieval_augmented_models import (BasicRAG, ReAct_Model, SingleRetrieval)
    from c5_task_evaluation.src import retrieval_models_local as retrieval
    from c5_task_evaluation.src.llm_generator import LLMGenerator_hf_local

    def load_qwen(args):
        config = json.loads((qwen / "config.json").read_text(encoding="utf-8"))
        layer_count = config["num_hidden_layers"]
        halfway = layer_count // 2
        # Split one model across the two GPUs.
        device_map = { 
            "model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1,
        }
        for layer in range(layer_count):
            device_map[f"model.layers.{layer}"] = 0 if layer < halfway else 1
        model = AutoModelForCausalLM.from_pretrained(qwen, dtype=torch.float16, device_map=device_map, local_files_only=True,).eval()
        model.generation_config.top_p = 0.9
        tokenizer = AutoTokenizer.from_pretrained(qwen, local_files_only=True)
        input_device = model.get_input_embeddings().weight.device
        print("Qwen loaded on both GPUs", flush=True)
        return LLMGenerator_hf_local(model, tokenizer, input_device, args)

    class SavedE5(retrieval.PrecomputedRetriever):
        def _build_id2idx(self):
            with id_to_row.open(encoding="utf-8") as file:
                self._id2idx = json.load(file)

        def _search(self, query, num=None, return_score=False, qid=None):
            k = self.topk if num is None else num
            entries = self._run.get(qid, [])[:k]
            if len({passage_id for passage_id, _ in entries}) != k:
                raise ValueError(f"{qid}: expected {k} distinct passages")
            # Use the titles and text from the corpus
            passages = []
            for passage_id, _ in entries:
                passage = self.corpus[int(self._id2idx[passage_id])]
                passages.append(passage)
            if return_score:
                return passages, [score for _, score in entries]
            return passages

    class ClusterSingleRetrieval(SingleRetrieval):
        def __init__(self, device, args):
            if not args.precomputed_retrieval_path:
                raise FileNotFoundError(ranking)
            self.args = args
            self.user_prompt_template = "<information>{documents}</information>\n\nQuestion: {user_query}"
            self.generator = load_qwen(args)
            self.retriever = SavedE5(args, args.precomputed_retrieval_path)

    def load_react_models(agent, device, args):
        agent.args = args
        agent.generator = load_qwen(args)
        args.index_dir = str(index.parent)
        print(f"E5 loading from {e5}", flush=True)
        with patch.dict(retrieval.MODEL2PATH, {"e5": str(e5)}):
            agent.retriever = retrieval.DenseRetriever(args)

    class ClusterReAct(ReAct_Model):
        def __init__(self, device, args):
            with patch.object(BasicRAG, "__init__", load_react_models):
                super().__init__(device, args)

    if options.mode == "single":
        runner.SingleRetrieval = ClusterSingleRetrieval
        method_args = [
            "--generation_method", "single_retrieval", "--retrieval_topk", "50", "--retrieval_results_file", str(ranking),
        ]
    else:
        runner.ReAct_Model = ClusterReAct
        method_args = [
            "--generation_method", "deep_research", "--deep_research_model", "react", "--qrel_file", str(qrels), "--retrieval_topk", "3", "--max_iter", "20",
            "--retrieval_eval_ks", "3", "10", "100", "1000",
        ]

    output_dir = tempfile.mkdtemp(prefix=f"qwen-{options.mode}-{split}.", dir=work)
    print(f"Results directory: {output_dir}", flush=True)
    sys.argv = [
        sys.argv[0], "--pipeline", "generation", *method_args,
        "--dataset", "qald10_quest", "--subset", split, "--dataset_file", str(queries),
        "--model", "Qwen/Qwen2.5-7B-Instruct", "--retriever", "e5", "--corpus_path", str(corpus),
        "--devices", "0", "--seed", "42", "--limit", str(options.limit),
        "--output_dir", output_dir,
    ]
    return runner.main()

if __name__ == "__main__":
    raise SystemExit(main())
