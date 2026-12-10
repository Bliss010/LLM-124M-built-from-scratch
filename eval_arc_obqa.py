"""Benchmarks from the project proposal: ARC-Challenge and OpenBookQA.

Uses the same scoring code as eval_hellaswag.py (imported from it), so the numbers are directly
comparable with the HellaSwag and ARC-Easy results. It does not change any existing file.

    python eval_arc_obqa.py --download_only                     # once, needs internet
    python eval_arc_obqa.py --gpt2                              # OpenAI GPT-2 124M only
    python eval_arc_obqa.py --gpt2 --ckpt PATH/step_004769.pt   # GPT-2 and our final model
    python eval_arc_obqa.py --gpt2 --limit 50 --device cpu      # quick check

Random guessing: 25% on both (OpenBookQA always has 4 options; ARC-Challenge almost always 4).
Standard metrics: ARC-Challenge -> acc, OpenBookQA -> acc_norm. Both are reported.
Results are appended to --out (default results_arc_obqa.jsonl); finished entries are skipped.
"""
import argparse
import json
import os
import time

import torch

from eval_hellaswag import score_examples

TASKS = ["arc_challenge", "openbookqa"]
RANDOM_BASELINE = {"arc_challenge": 0.25, "openbookqa": 0.25}


def _write(path, rows):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    paths = {t: os.path.join(data_dir, f"{t}_test.jsonl") for t in TASKS}
    if os.path.exists(paths["arc_challenge"]) and os.path.exists(paths["openbookqa"]):
        return paths
    from datasets import load_dataset

    if not os.path.exists(paths["arc_challenge"]):
        print("downloading allenai/ai2_arc ARC-Challenge test")
        rows = []
        for ex in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"):
            labels = list(ex["choices"]["label"])
            if ex["answerKey"] not in labels:
                continue
            rows.append({"ctx": f"Question: {ex['question']}\nAnswer:",
                         "endings": list(ex["choices"]["text"]),
                         "label": labels.index(ex["answerKey"])})
        _write(paths["arc_challenge"], rows)

    if not os.path.exists(paths["openbookqa"]):
        print("downloading allenai/openbookqa test")
        rows = []
        for ex in load_dataset("allenai/openbookqa", "main", split="test"):
            labels = list(ex["choices"]["label"])
            if ex["answerKey"] not in labels:
                continue
            # question_stem is usually an unfinished sentence, so the answer just continues it
            rows.append({"ctx": ex["question_stem"],
                         "endings": list(ex["choices"]["text"]),
                         "label": labels.index(ex["answerKey"])})
        _write(paths["openbookqa"], rows)
    return paths


def load_task(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="*", default=[], help="our checkpoint/snapshot .pt files")
    p.add_argument("--gpt2", action="store_true", help="also evaluate OpenAI GPT-2 124M")
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--limit", type=int, default=0, help="first N questions only (0 = all)")
    p.add_argument("--data_dir", default=os.environ.get("EVAL_DATA_DIR", "data/eval"))
    p.add_argument("--out", default="results_arc_obqa.jsonl")
    p.add_argument("--batch_rows", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--download_only", action="store_true")
    args = p.parse_args()

    paths = download(args.data_dir)
    if args.download_only:
        for t in TASKS:
            print(f"{t}: {len(load_task(paths[t]))} questions in {paths[t]}")
        return

    import tiktoken
    from model import GPT, load_checkpoint_model
    enc = tiktoken.get_encoding("gpt2")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else (
        torch.float16 if device == "cuda" else None)

    models = [("gpt2", None)] if args.gpt2 else []
    models += [(os.path.splitext(os.path.basename(f))[0], f) for f in args.ckpt]
    assert models, "nothing to evaluate: give --gpt2 and/or --ckpt"

    data = {t: load_task(paths[t]) for t in args.tasks}
    if args.limit:
        data = {t: d[:args.limit] for t, d in data.items()}

    done = set()
    if os.path.exists(args.out) and not args.force:
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model"], r["task"], r["n"]))

    for name, path in models:
        todo = [t for t in args.tasks if (name, t, len(data[t])) not in done]
        if not todo:
            print(f"{name}: already evaluated")
            continue
        if path is None:
            model, info = GPT.from_pretrained("gpt2").to(device).eval(), {"step": None, "tokens": None}
        else:
            model, info = load_checkpoint_model(path, device)
        for t in todo:
            t0 = time.time()
            exs = data[t]
            c, cn = score_examples(model, enc, exs, device, args.batch_rows, amp)
            rec = {"model": name, "path": path, "step": info["step"], "tokens": info["tokens"], "task": t,
                   "n": len(exs), "acc": c / len(exs), "acc_norm": cn / len(exs),
                   "random": RANDOM_BASELINE[t], "seconds": round(time.time() - t0, 1)}
            print(f"{name:>14} | {t:13} | n={len(exs):5d} | acc {rec['acc']:.4f} | "
                  f"acc_norm {rec['acc_norm']:.4f} | {rec['seconds']:.0f}s", flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        del model
    print(f"results in {args.out}")


if __name__ == "__main__":
    main()
