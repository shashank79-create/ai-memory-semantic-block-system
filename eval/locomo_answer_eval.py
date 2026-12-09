"""Does memory search make Gemini's answers better? End-to-end test on LoCoMo.

For a random sample of LoCoMo questions (categories 1-4), Gemini answers each question
three ways:
- no memory: the question alone
- full context: the whole conversation (every turn, with session dates) in the prompt
- memory search: the 10 turns semantic_memory finds for the question (its default
  hybrid search), with their session dates

Each answer is then judged CORRECT or WRONG against LoCoMo's reference answer by an LLM
judge (as in the Mem0 paper's LoCoMo evaluation), and also scored by token F1 (word
overlap with the reference, no LLM involved). Latency is measured per answer, including
the Gemini call and, for memory search, the search itself.

Run from the repo root (your key is read from the environment, never printed or saved):
  PowerShell:  $env:GEMINI_API_KEY = "..."; python eval/locomo_answer_eval.py
  bash:        GEMINI_API_KEY=... python eval/locomo_answer_eval.py
Options: --n 200 (questions), --model gemini-2.5-flash, --rpm 10 (requests per minute),
--fake (no API calls; a stand-in model, for checking the pipeline).

Every Gemini response is cached in eval/results/answer_cache/ (git-ignored), so an
interrupted run, or one stopped by a daily quota, resumes where it left off.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import string
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from locomo_benchmark import (CATEGORY_NAMES, bootstrap_ci, evidence_of,  # noqa: E402
                              load_locomo, paired_diff_ci)
from semantic_memory import SemanticMemoryStore  # noqa: E402

CACHE_DIR = ROOT / "eval" / "results" / "answer_cache"
RESULTS = ROOT / "eval" / "results" / "locomo_answers.json"
METHODS = ["No memory", "Full context", "Memory search (top 10)"]
SEARCH_K = 10

ANSWER_PROMPT = """You are answering a question about a long conversation between {a} and {b}.
Use only the conversation below. Dates in brackets are when each session took place;
resolve relative times ("last week", "yesterday") against them.
Answer in a short phrase of a few words. If the conversation does not contain the answer,
say "I don't know".

Conversation:
{context}

Question: {question}
Answer:"""

NO_MEMORY_PROMPT = """Answer the question in a short phrase of a few words.
If you don't know, say "I don't know".

Question: {question}
Answer:"""

JUDGE_PROMPT = """You are grading an answer to a question about a conversation.
Compare the generated answer with the reference answer.
Label it CORRECT if it gives the same information as the reference, even if worded
differently or with extra detail. For dates and times, count it CORRECT if it refers to
the same date or period, even in a different format. Label it WRONG if it contradicts the
reference, misses the key information, or says it doesn't know.

Question: {question}
Reference answer: {gold}
Generated answer: {answer}

Reply with exactly one word: CORRECT or WRONG."""


# ----- data -------------------------------------------------------------------------

def dated_turns(sample) -> list:
    """(dia_id, line) for every turn, each line starting with its session date."""
    conv = sample["conversation"]
    sessions = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
    out = []
    for key in sessions:
        date = conv.get(f"{key}_date_time", "")
        for t in conv[key]:
            text = f"{t['speaker']}: {t['text']}"
            if t.get("blip_caption"):
                text += f" [shares an image: {t['blip_caption']}]"
            out.append((t["dia_id"], date, text))
    return out


def sample_questions(data, n: int, seed: int) -> list:
    """(conversation index, qa) pairs: a fixed random sample of scorable questions."""
    pool = []
    for ci, sample in enumerate(data):
        valid = {d for d, _, _ in dated_turns(sample)}
        for q in sample["qa"]:
            if q.get("category") in CATEGORY_NAMES and "answer" in q and evidence_of(q, valid):
                pool.append((ci, q))
    rng = random.Random(seed)
    return rng.sample(pool, min(n, len(pool)))


# ----- scoring ----------------------------------------------------------------------

def normalize(text: str) -> list:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return [w for w in text.split() if w not in {"a", "an", "the"}]


def token_f1(answer: str, gold: str) -> float:
    a, g = normalize(answer), normalize(gold)
    common = sum((Counter(a) & Counter(g)).values())
    if not a or not g or not common:
        return 0.0
    precision, recall = common / len(a), common / len(g)
    return 2 * precision * recall / (precision + recall)


# ----- models -----------------------------------------------------------------------

class Cache:
    """Responses keyed by (model, prompt), stored as JSON lines, so runs can resume."""

    def __init__(self, model: str):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.jsonl"
        self.items = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.items[row["key"]] = row

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()

    def get(self, key):
        return self.items.get(key)

    def put(self, row: dict):
        self.items[row["key"]] = row
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


class Gemini:
    """google-genai client with throttling, retries on rate limits, and caching."""

    def __init__(self, model: str, rpm: float):
        from google import genai
        from google.genai import types
        self.client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment
        self.types = types
        self.model = model
        self.interval = 60.0 / rpm
        self._last = 0.0
        config = {"temperature": 0.0}
        if "2.5" in model:  # answer directly; thinking adds latency and tokens
            config["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        self.config = types.GenerateContentConfig(**config)

    def __call__(self, prompt: str) -> dict:
        for attempt in range(8):
            wait = self._last + self.interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            start = time.perf_counter()
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt,
                                                               config=self.config)
            except Exception as exc:
                message = str(exc)
                if any(code in message for code in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE")):
                    if "PerDay" in message or "per day" in message.lower():
                        raise SystemExit("Daily Gemini quota reached. Progress is cached; "
                                         "run the same command again later to continue.") from exc
                    delay = min(120, 5 * 2 ** attempt)
                    print(f"  rate limited or unavailable, retrying in {delay}s", flush=True)
                    time.sleep(delay)
                    continue
                raise
            usage = getattr(response, "usage_metadata", None)
            return {"text": (response.text or "").strip(),
                    "seconds": time.perf_counter() - start,
                    "prompt_tokens": getattr(usage, "prompt_token_count", None)}
        raise SystemExit("Gemini kept failing; progress is cached, try again later.")


class FakeModel:
    """Stand-in for Gemini to check the pipeline without an API key.

    It answers correctly only when one of the question's evidence turns is in the prompt,
    so the three methods should differ the way real ones might. It is not a measurement.
    """

    model = "fake"

    def __init__(self, data):
        self.by_question = {}
        for sample in data:
            text = {d: t for d, _, t in dated_turns(sample)}
            for q in sample["qa"]:
                if "answer" in q:
                    evidence = evidence_of(q, set(text))
                    self.by_question[q["question"]] = (str(q["answer"]), [text[e] for e in evidence])

    def __call__(self, prompt: str) -> dict:
        if prompt.startswith("You are grading"):
            gold = re.search(r"Reference answer: (.*)", prompt).group(1)
            answer = re.search(r"Generated answer: (.*)", prompt).group(1)
            return {"text": "CORRECT" if token_f1(answer, gold) >= 0.5 else "WRONG",
                    "seconds": 0.0, "prompt_tokens": None}
        question = re.search(r"Question: (.*)", prompt).group(1)
        gold, evidence = self.by_question[question]
        found = any(e in prompt for e in evidence)
        return {"text": gold if found else "I don't know", "seconds": 0.001 * len(prompt) / 1000,
                "prompt_tokens": len(prompt) // 4}


def ask(model, cache: Cache, prompt: str) -> dict:
    key = Cache.key(model.model, prompt)
    hit = cache.get(key)
    if hit is not None:
        return hit
    result = model(prompt)
    row = {"key": key, **result}
    cache.put(row)
    return row


# ----- main -------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="questions to sample (default 200)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model for answers and judging")
    parser.add_argument("--rpm", type=float, default=10, help="max Gemini requests per minute (default 10)")
    parser.add_argument("--fake", action="store_true", help="no API calls: check the pipeline with a stand-in")
    args = parser.parse_args()

    data = load_locomo()
    chosen = sample_questions(data, args.n, args.seed)
    model = FakeModel(data) if args.fake else Gemini(args.model, args.rpm)
    cache = Cache(model.model)
    calls = len(chosen) * len(METHODS) * 2
    cached = sum(1 for _ in cache.items)
    print(f"{len(chosen)} questions x {len(METHODS)} methods, answer + judge = up to {calls} model calls "
          f"({cached} cached). Model: {model.model}", flush=True)

    by_conv = defaultdict(list)
    for ci, q in chosen:
        by_conv[ci].append(q)

    rows = []
    for ci in sorted(by_conv):
        sample = data[ci]
        conv = sample["conversation"]
        a, b = conv["speaker_a"], conv["speaker_b"]
        turns = dated_turns(sample)
        line = {d: f"[{date}] {text}" for d, date, text in turns}
        full_context = "\n".join(line[d] for d, _, _ in turns)

        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store = SemanticMemoryStore(storage_path=tmp.name, query_cache_size=4096)  # the default setup
        created = store.add_many([{"content": text, "skip_duplicates": False} for _, _, text in turns], "u")
        to_dia = {m.id: d for m, (d, _, _) in zip(created, turns)}
        print(f"{sample['sample_id']}: {len(by_conv[ci])} questions", flush=True)

        for q in by_conv[ci]:
            question, gold = q["question"], str(q["answer"])
            start = time.perf_counter()
            found = store.search(question, "u", k=SEARCH_K)
            search_seconds = time.perf_counter() - start
            # Show retrieved turns in conversation order, so dates read naturally.
            order = {d: i for i, (d, _, _) in enumerate(turns)}
            retrieved = sorted((to_dia[m.id] for m in found), key=order.get)
            contexts = {
                "No memory": None,
                "Full context": full_context,
                "Memory search (top 10)": "\n".join(line[d] for d in retrieved) or "(no relevant memories)",
            }
            row = {"conversation": sample["sample_id"], "category": q["category"], "question": question,
                   "gold": gold, "evidence": evidence_of(q, set(line)), "retrieved": retrieved, "methods": {}}
            for method in METHODS:
                context = contexts[method]
                prompt = (NO_MEMORY_PROMPT.format(question=question) if context is None else
                          ANSWER_PROMPT.format(a=a, b=b, context=context, question=question))
                answer = ask(model, cache, prompt)
                verdict = ask(model, cache, JUDGE_PROMPT.format(question=question, gold=gold,
                                                                answer=answer["text"]))
                seconds = answer["seconds"] + (search_seconds if method.startswith("Memory") else 0.0)
                row["methods"][method] = {
                    "answer": answer["text"],
                    "correct": verdict["text"].strip().upper().startswith("CORRECT"),
                    "f1": token_f1(answer["text"], gold),
                    "seconds": seconds,
                    "prompt_tokens": answer.get("prompt_tokens"),
                }
            rows.append(row)
        store.backend.close()
        tmp.cleanup()

    report(rows, model.model, args)


def report(rows: list, model_name: str, args):
    n = len(rows)
    print(f"\nModel: {model_name}; {n} LoCoMo questions (seed {args.seed}); judge: same model.\n")
    print("| Method | Accuracy (LLM judge) | Token F1 | Median seconds / answer | Mean prompt tokens |")
    print("|---|---:|---:|---:|---:|")
    summary = {}
    for method in METHODS:
        acc = bootstrap_ci([1.0 if r["methods"][method]["correct"] else 0.0 for r in rows])
        f1 = bootstrap_ci([r["methods"][method]["f1"] for r in rows])
        seconds = statistics.median(r["methods"][method]["seconds"] for r in rows)
        tokens = [r["methods"][method]["prompt_tokens"] for r in rows if r["methods"][method]["prompt_tokens"]]
        mean_tokens = statistics.mean(tokens) if tokens else None
        summary[method] = {"accuracy": acc, "f1": f1, "median_seconds": seconds, "mean_prompt_tokens": mean_tokens}
        print(f"| {method} | {acc[0]:.1%} ({acc[1]:.1%}–{acc[2]:.1%}) | {f1[0]:.3f} | {seconds:.2f} | "
              + (f"{mean_tokens:,.0f}" if mean_tokens else "–") + " |")

    cats = sorted({r["category"] for r in rows})
    print("\nAccuracy by question category:\n")
    print("| Method | " + " | ".join(f"{CATEGORY_NAMES[c]} (n={sum(r['category'] == c for r in rows)})"
                                    for c in cats) + " |")
    print("|---|" + "---:|" * len(cats))
    by_cat = {}
    for method in METHODS:
        vals = [statistics.mean(1.0 if r["methods"][method]["correct"] else 0.0 for r in rows if r["category"] == c)
                for c in cats]
        by_cat[method] = dict(zip((CATEGORY_NAMES[c] for c in cats), vals))
        print(f"| {method} | " + " | ".join(f"{v:.1%}" for v in vals) + " |")

    def correct(method):
        return [1.0 if r["methods"][method]["correct"] else 0.0 for r in rows]

    print("\nPaired differences in accuracy (95% CI; an interval excluding 0 is a real difference):\n")
    diffs = {}
    for a, b in [("Memory search (top 10)", "Full context"), ("Memory search (top 10)", "No memory"),
                 ("Full context", "No memory")]:
        mean, lo, hi = paired_diff_ci(correct(a), correct(b))
        diffs[f"{a} vs {b}"] = (mean, lo, hi)
        print(f"- {a} vs {b}: {mean:+.1%} ({lo:+.1%} to {hi:+.1%})")

    found = [bool(set(r["retrieved"]) & set(r["evidence"])) for r in rows]
    ms = "Memory search (top 10)"
    hit_correct = [r["methods"][ms]["correct"] for r, f in zip(rows, found) if f]
    miss_correct = [r["methods"][ms]["correct"] for r, f in zip(rows, found) if not f]
    print(f"\nMemory search found an answering turn for {sum(found)} of {n} questions. "
          f"Accuracy when found: {statistics.mean(hit_correct) if hit_correct else 0:.1%}; "
          f"when not found: {statistics.mean(miss_correct) if miss_correct else 0:.1%}.")

    if model_name == "fake":
        print("\n(--fake run: a stand-in model, not a measurement. Results not saved.)")
        return
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({"model": model_name, "questions": n, "seed": args.seed,
                                   "summary": summary, "accuracy_by_category": by_cat,
                                   "paired_accuracy_diffs": diffs, "rows": rows}, indent=1),
                       encoding="utf-8")
    print(f"\nSaved {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
