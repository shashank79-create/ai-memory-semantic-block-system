# Evaluation

| File | What it measures |
|---|---|
| `locomo_benchmark.py` | Search quality on LoCoMo: Recall@5/10, Hit@10, MRR@10 for every method, with bootstrap confidence intervals. Results: `results/locomo_results.json`. |
| `locomo_answer_eval.py` | Answer accuracy with Gemini on a LoCoMo sample: no memory vs full context vs memory search (LLM judge + token F1). Results: `results/locomo_answers.json` once run. |
| `retrieval_eval.py` | Small hand-written test: recall, precision and whether unrelated questions get no memories. `--sweep` / `--sweep-hybrid` tune settings on `dataset.json`. |
| `dataset.json` | Tuning set (36 memories, 47 questions). |
| `test_set.json` | Held-out set (29 memories, 38 questions). |

`data/` (the LoCoMo download) and `results/answer_cache/` (Gemini responses) are not committed.
