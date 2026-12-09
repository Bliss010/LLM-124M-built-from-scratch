"""Multiple-choice evaluation: HellaSwag (main) and ARC-Easy (optional), for our checkpoints
and for OpenAI's GPT-2 124M, through exactly the same code.

    python eval_hellaswag.py --download_only                       # on a login node (needs internet)
    python eval_hellaswag.py --run_dir RUN --gpt2                  # every snapshot + the GPT-2 baseline
    python eval_hellaswag.py --run_dir RUN --tasks hellaswag arc_easy --last
    python eval_hellaswag.py --ckpt RUN/snapshots/step_004769.pt --limit 500

Scoring: for each answer, the model's log-likelihood of the answer tokens given the context.
  acc       = the answer with the highest total log-likelihood
  acc_norm  = the answer with the lowest *average per-token* loss (length-normalized)
This is the completion-style scoring of Karpathy's build-nanogpt eval; with it, GPT-2 124M gets
about 29.5% acc_norm on HellaSwag val. lm-evaluation-harness normalizes by characters instead and
reports about 31%, so always compare models scored by this same script. Random guessing is 25%.

Results are appended to RUN/eval_results.jsonl (or --out); a model and task already in the file
is skipped unless --force, so the job can be rerun after it is interrupted.
"""
import argparse
import glob
import json
import os
import time

import torch
import torch.nn.functional as F

HELLASWAG_HF = "Rowan/hellaswag"  # same 10,042 validation questions as the original release
RANDOM_BASELINE = {"hellaswag": 0.25, "arc_easy": 0.25}  # ARC-Easy: almost all questions have 4 options


# ---------------------------------------------------------------------------------------
# data: every task becomes {"ctx": str, "endings": [str, ...], "label": int}


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    from datasets import load_dataset
    hs = os.path.join(data_dir, "hellaswag_val.jsonl")
    if not os.path.exists(hs):
        print("downloading Rowan/hellaswag validation (10,042 questions)")
        ds = load_dataset(HELLASWAG_HF, split="validation")
        with open(hs + ".tmp", "w", encoding="utf-8") as f:
            for ex in ds:
                f.write(json.dumps({"ctx": ex["ctx"], "endings": list(ex["endings"]),
                                    "label": int(ex["label"])}) + "\n")
        os.replace(hs + ".tmp", hs)
    arc = os.path.join(data_dir, "arc_easy_test.jsonl")
    if not os.path.exists(arc):
        print("downloading allenai/ai2_arc ARC-Easy test")
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        with open(arc + ".tmp", "w", encoding="utf-8") as f:
            for ex in ds:
                labels = list(ex["choices"]["label"])
                if ex["answerKey"] not in labels:
                    continue
                f.write(json.dumps({"ctx": f"Question: {ex['question']}\nAnswer:",
                                    "endings": list(ex["choices"]["text"]),
                                    "label": labels.index(ex["answerKey"])}) + "\n")
        os.replace(arc + ".tmp", arc)
    return {"hellaswag": hs, "arc_easy": arc}


def load_task(task, paths):
    out = []
    with open(paths[task], encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            out.append({"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])})
    return out


# ---------------------------------------------------------------------------------------
# scoring


@torch.no_grad()
def score_examples(model, enc, examples, device, batch_rows=64, autocast_dtype=None):
    """Returns (n_correct_sum, n_correct_norm). One row per (example, ending)."""
    block = model.config.block_size
    vocab_limit = 50257  # ignore padded vocab rows
    rows = []  # (example index, tokens, number of answer tokens)
    for i, ex in enumerate(examples):
        ctx = enc.encode_ordinary(ex["ctx"])
        for end in ex["endings"]:
            e = enc.encode_ordinary(" " + end.strip())
            toks = (ctx + e)[-block:]  # keep the end if too long (never happens for these tasks)
            rows.append((i, toks, min(len(e), len(toks) - 1)))
    sums = torch.empty(len(rows))
    means = torch.empty(len(rows))
    ctx_mgr = (torch.autocast(device_type=device, dtype=autocast_dtype) if autocast_dtype
               else torch.autocast(device_type=device, enabled=False))
    for start in range(0, len(rows), batch_rows):
        chunk = rows[start:start + batch_rows]
        L = max(len(t) for _, t, _ in chunk)
        tok = torch.zeros(len(chunk), L, dtype=torch.long)
        mask = torch.zeros(len(chunk), L)
        for j, (_, t, n_ans) in enumerate(chunk):
            tok[j, :len(t)] = torch.tensor(t)
            mask[j, len(t) - n_ans:len(t)] = 1  # answer positions; right padding is never attended
        tok, mask = tok.to(device), mask.to(device)
        with ctx_mgr:
            logits, _ = model(tok)
        logits = logits[:, :-1, :vocab_limit].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tok[:, 1:].reshape(-1), reduction="none")
        loss = loss.view(len(chunk), L - 1) * mask[:, 1:]
        s = loss.sum(1)
        sums[start:start + len(chunk)] = s.cpu()
        means[start:start + len(chunk)] = (s / mask[:, 1:].sum(1)).cpu()
    correct, correct_norm, r = 0, 0, 0
    for i, ex in enumerate(examples):
        k = len(ex["endings"])
        correct += int(sums[r:r + k].argmin().item() == ex["label"])
        correct_norm += int(means[r:r + k].argmin().item() == ex["label"])
        r += k
    return correct, correct_norm


# ---------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", help="evaluate RUN/snapshots/*.pt")
    p.add_argument("--ckpt", nargs="*", default=[], help="checkpoint/snapshot files or globs")
    p.add_argument("--last", action="store_true", help="with --run_dir: only the latest snapshot")
    p.add_argument("--gpt2", action="store_true", help="also evaluate OpenAI GPT-2 124M (HuggingFace 'gpt2')")
    p.add_argument("--tasks", nargs="+", default=["hellaswag"], choices=["hellaswag", "arc_easy"])
    p.add_argument("--limit", type=int, default=0, help="first N examples only (0 = all)")
    p.add_argument("--data_dir", default=os.environ.get("EVAL_DATA_DIR", "data/eval"))
    p.add_argument("--out", help="results file (default RUN/eval_results.jsonl)")
    p.add_argument("--batch_rows", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true", help="re-evaluate entries already in the results file")
    p.add_argument("--download_only", action="store_true")
    args = p.parse_args()

    paths = download(args.data_dir)
    if args.download_only:
        from transformers import GPT2LMHeadModel  # cache GPT-2 weights too, for offline compute nodes
        GPT2LMHeadModel.from_pretrained("gpt2")
        print("eval data and GPT-2 weights cached")
        return

    import tiktoken
    from model import GPT, load_checkpoint_model
    enc = tiktoken.get_encoding("gpt2")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else (
        torch.float16 if device == "cuda" else None)

    files = []
    if args.run_dir:
        snaps = sorted(glob.glob(os.path.join(args.run_dir, "snapshots", "step_*.pt")))
        files += snaps[-1:] if args.last else snaps
    for g in args.ckpt:
        files += sorted(glob.glob(g)) or [g]
    models = [("gpt2", None)] if args.gpt2 else []
    models += [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    assert models, "nothing to evaluate: give --run_dir, --ckpt or --gpt2"

    if args.out:
        out = args.out
    elif args.run_dir:
        out = os.path.join(args.run_dir, "eval_results.jsonl")
    elif files:
        d = os.path.dirname(os.path.abspath(files[0]))
        d = os.path.dirname(d) if os.path.basename(d) == "snapshots" else d
        out = os.path.join(d, "eval_results.jsonl")
    else:
        out = "eval_results.jsonl"
    done = set()
    if os.path.exists(out) and not args.force:
        with open(out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model"], r["task"], r["n"]))

    task_data = {t: load_task(t, paths) for t in args.tasks}
    for t in task_data:
        if args.limit:
            task_data[t] = task_data[t][:args.limit]

    for name, path in models:
        todo = [t for t in args.tasks if (name, t, len(task_data[t])) not in done]
        if not todo:
            print(f"{name}: already evaluated ({', '.join(args.tasks)})")
            continue
        if path is None:
            model, info = GPT.from_pretrained("gpt2").to(device).eval(), {"step": None, "tokens": None}
        else:
            model, info = load_checkpoint_model(path, device)
        for t in todo:
            t0 = time.time()
            exs = task_data[t]
            c, cn = score_examples(model, enc, exs, device, args.batch_rows, amp)
            rec = {"model": name, "path": path, "step": info["step"], "tokens": info["tokens"], "task": t,
                   "n": len(exs), "acc": c / len(exs), "acc_norm": cn / len(exs),
                   "random": RANDOM_BASELINE[t], "seconds": round(time.time() - t0, 1)}
            print(f"{name:>14} | {t:9} | n={len(exs):5d} | acc {rec['acc']:.4f} | acc_norm {rec['acc_norm']:.4f} "
                  f"| {rec['seconds']:.0f}s", flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        del model
    print(f"results in {out}")


if __name__ == "__main__":
    main()
