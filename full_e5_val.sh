#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH --job-name=e5_val
#SBATCH --output=logs/%x_%j.out

W=/vol/csedu-nobackup/course/I00041_informationretrieval/users/haseebishaq-group20
S=/vol/csedu-nobackup/course/I00041_informationretrieval/shared
cd $W/total-recall-qa
source .venv/bin/activate
export HF_HOME=$W/.hf_cache

python c5_task_evaluation/run_evalution.py \
  --pipeline retrieval --dataset qald10_quest --subset val \
  --dataset_file dataset/TRQA/wiki2/validation/queries_wiki2_val.jsonl \
  --qrel_file dataset/TRQA/wiki2/validation/trec_qrels_wiki2_val.txt \
  --retriever e5 --index_dir corpus_datasets/corpus \
  --corpus_path $S/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl \
  --retrieval_eval_ks 3 10 100 1000 --run full
