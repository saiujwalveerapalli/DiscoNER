"""How good is the local LLM of DiscoNER on CADEC, compared with the model trained on CADEC?

The LLM (backend/llm.py, run with Ollama) annotates the TEST posts of the same 70/15/15 split
used by training/train_cadec_model.ipynb, so its scores can be compared with the trained
model's test scores. Scoring (backend/w2ner.score, identical for both models):
  strict         type and every fragment must match exactly
  fragments      the fragments must match, the type is ignored
  discontinuous  strict, restricted to entities with 2 or more fragments
Fragments separated only by spaces are merged before comparing (CADEC sometimes splits
"uterine cramping" into two adjacent fragments). The LLM runs zero-shot (k=0) and few-shot
(k annotated examples in the prompt, taken from the TRAINING posts).

Usage (Ollama running, `ollama pull qwen2.5:7b` done):
    python3 evaluate_model.py /path/to/cadec --n 188 --k 0 3
    (the folder contains text/ and original/; results are written to model_eval.json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import llm, w2ner                            # noqa: E402

CADEC_TYPES = [
    {"name": "ADR", "color": "#d64545", "description": "adverse drug reaction: an unwanted effect the patient attributes to the drug"},
    {"name": "Drug", "color": "#2f6fde", "description": "name of a medicine (brand or generic)"},
    {"name": "Disease", "color": "#8a4fd8", "description": "the illness the drug is taken for"},
    {"name": "Symptom", "color": "#d9900b", "description": "a symptom of that illness, not caused by the drug"},
    {"name": "Finding", "color": "#12937f", "description": "any other clinical finding or concept that is not an ADR, disease or symptom"},
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cadec")
    ap.add_argument("--n", type=int, default=188, help="number of test posts (the test split has 188)")
    ap.add_argument("--k", type=int, nargs="+", default=[0, 3], help="numbers of few-shot examples to try")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="model_eval.json")
    args = ap.parse_args()

    st = llm.status()
    if not st["available"]:
        sys.exit(st["hint"])
    posts = w2ner.load_brat_folder(args.cadec)
    pool, _, test = w2ner.split_posts(posts, seed=args.seed)     # same split as the training notebook
    test = test[:args.n]
    # few-shot examples: the training posts with the most discontinuous entities (never test posts)
    pool.sort(key=lambda p: (-sum(len(e["spans"]) > 1 for e in p["entities"]), p["name"]))
    examples = [ex for ex in (llm.example_from(p["text"], p["entities"], CADEC_TYPES) for p in pool[:30]) if ex]
    print(f"{len(posts)} CADEC posts: {len(test)} test posts; examples from the training posts; model {st['model']}")

    results = {"model": st["model"], "n_test": len(test), "seed": args.seed, "runs": {}}
    for k in args.k:
        pairs, preds, t0, dropped = [], {}, time.time(), 0
        for i, post in enumerate(test, 1):
            ents, info = llm.predict(post["text"], CADEC_TYPES, examples[:k])
            pairs.append((ents, post["entities"], post["text"]))
            preds[post["name"]] = ents
            dropped += info["n_dropped"]
            print(f"\r  k={k}: {i}/{len(test)} posts", end="", flush=True)
        sc = w2ner.score(pairs, [t["name"] for t in CADEC_TYPES])
        results["runs"][f"k={k}"] = {"scores": sc, "seconds": round(time.time() - t0), "dropped_fragments": dropped,
                                    "predictions": preds}
        print(f"\r  k={k}: done in {time.time() - t0:.0f}s, {dropped} predicted entities not found in the text")
    print(f"\n{'':16}" + "".join(f"{r:>22}" for r in results["runs"]))
    for metric in ["strict", "fragments", "discontinuous"] + ["type " + t["name"] for t in CADEC_TYPES]:
        row = "".join(f"  P {s['scores'][metric]['p']:.2f} R {s['scores'][metric]['r']:.2f} F1 {s['scores'][metric]['f1']:.2f}"
                      for s in results["runs"].values())
        print(f"{metric:16}{row}")
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
