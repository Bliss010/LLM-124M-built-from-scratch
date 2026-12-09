"""CPU smoke test: runs locally in a few minutes, no GPU needed.

    python smoke_test.py            # model checks + tiny training, resume, eval, samples, plots
    python smoke_test.py --quick    # model checks + 10 training steps (~30 s)
    python smoke_test.py --gpt2 200 # also: OpenAI GPT-2 on the first 200 HellaSwag questions (downloads ~550 MB)

What it checks:
  1. our model reproduces HuggingFace's GPT2LMHeadModel exactly (same logits from the same weights),
     and the full config has GPT-2 small's 124,439,808 parameters (with the unpadded vocab)
  2. a tiny GPT trains on synthetic text and the loss falls far below ln(50257)
  3. stop + resume gives exactly the same losses as an uninterrupted run (data position, optimizer),
     log lines from after the checkpoint are dropped on resume, and a finished run is not restarted
  4. eval_hellaswag.py (HellaSwag + ARC-Easy, 20 questions each; needs internet once), sample.py, plot.py
Tiny files go to runs/smoke/ (deleted at the start of each run).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.path.join(HERE, "runs", "smoke")
PY = sys.executable


def run(args, **kw):
    print("  $ python " + " ".join(args), flush=True)
    r = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", **kw)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(args)} (exit {r.returncode})")
    return r.stdout


def read_log(run_dir):
    with open(os.path.join(run_dir, "log.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def check_model():
    from transformers import GPT2Config, GPT2LMHeadModel

    from model import GPT, GPTConfig
    torch.manual_seed(0)
    hc = GPT2Config(n_layer=2, n_head=4, n_embd=64, n_positions=128, vocab_size=1000,
                    resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    hf = GPT2LMHeadModel(hc).eval()
    ours = GPT(GPTConfig(block_size=128, vocab_size=1000, n_layer=2, n_head=4, n_embd=64)).eval()
    ours.load_hf_gpt2_state_dict(hf.state_dict())
    x = torch.randint(0, 1000, (3, 50))
    with torch.no_grad():
        diff = (ours(x)[0] - hf(x).logits).abs().max().item()
    assert diff < 1e-4, f"logits differ from HuggingFace GPT-2 by {diff}"
    print(f"  ok: same logits as HuggingFace GPT2LMHeadModel (max diff {diff:.1e})")
    n = GPT(GPTConfig(vocab_size=50257)).num_params()
    assert n == 124_439_808, n
    n_pad = GPT(GPTConfig()).num_params()
    print(f"  ok: GPT-2 small has {n:,} parameters ({n_pad:,} with the vocab padded to 50304)")


def make_synthetic_data(data_dir, n_train=200_000, n_val=20_000):
    """Simple templated English, so a tiny model can learn it in a minute."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    rng = np.random.default_rng(0)
    subj = ["The cat", "A dog", "My teacher", "The student", "A robot", "The bird", "Our team", "The model"]
    verb = ["sees", "likes", "finds", "reads", "builds", "trains", "draws", "moves"]
    obj = ["the ball", "a book", "the apple", "a house", "the code", "a song", "the data", "a map"]

    def tokens(n):
        out, total = [], 0
        while total < n:
            sents = [f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}." for _ in range(rng.integers(3, 8))]
            k = int(rng.integers(1, 6))
            doc = " ".join(sents) + " Counting: " + " ".join(str(k + i) for i in range(6)) + "."
            ids = np.asarray([enc.eot_token] + enc.encode_ordinary(doc), dtype=np.uint16)
            out.append(ids)
            total += len(ids)
        return np.concatenate(out)[:n]

    os.makedirs(data_dir, exist_ok=True)
    tr = tokens(n_train)
    tr[: n_train // 2].tofile(os.path.join(data_dir, "train_000001.bin"))
    tr[n_train // 2:].tofile(os.path.join(data_dir, "train_000002.bin"))
    tokens(n_val).tofile(os.path.join(data_dir, "val_000000.bin"))


def tiny_args(data_dir, out_dir, steps, extra=()):
    return ["train.py", "--data_dir", data_dir, "--out_dir", out_dir,
            "--n_layer", "2", "--n_head", "2", "--n_embd", "64", "--seq_len", "64",
            "--total_batch", "2048", "--micro_batch", "8", "--token_budget", str(steps * 2048),
            "--warmup_steps", "10", "--lr", "3e-3", "--eval_every", "20", "--val_tokens", "4096",
            "--ckpt_every", "20", "--snapshot_every", "20", "--snapshot_steps", "5",
            "--log_every", "20", "--compile", "off", "--device", "cpu", *extra]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--data_dir", help="use these token shards instead of synthetic data")
    p.add_argument("--gpt2", type=int, default=0, help="HellaSwag questions to score with OpenAI GPT-2 (0 = skip)")
    p.add_argument("--offline", action="store_true", help="skip the steps that download eval data")
    args = p.parse_args()
    t_start = time.time()
    shutil.rmtree(SMOKE, ignore_errors=True)

    print("1. model", flush=True)
    check_model()

    print("2. training a tiny GPT on CPU", flush=True)
    data_dir = args.data_dir or os.path.join(SMOKE, "data")
    if not args.data_dir:
        make_synthetic_data(data_dir)
    run_a = os.path.join(SMOKE, "run_a")
    steps = 10 if args.quick else 60
    run(tiny_args(data_dir, run_a, steps))
    log_a = read_log(run_a)
    val = [r["val_loss"] for r in log_a if "val_loss" in r]
    train_a = {r["step"]: r["train_loss"] for r in log_a if "train_loss" in r}
    assert len(train_a) == steps and os.path.exists(os.path.join(run_a, "DONE"))
    assert abs(val[0] - math.log(50257)) < 0.5, f"initial val loss {val[0]:.2f}, expected about 10.8"
    print(f"  ok: val loss {val[0]:.2f} at step 0 -> {val[-1]:.2f} at step {steps}")
    if args.quick:
        print(f"QUICK SMOKE TEST PASSED in {time.time() - t_start:.0f}s")
        return
    assert val[-1] < val[0] - 4, "loss did not fall enough"
    out = run(tiny_args(data_dir, run_a, steps))
    assert "already finished" in out, "a finished run should not restart"
    print("  ok: rerunning a finished run does nothing")

    print("3. stop and resume", flush=True)
    run_b = os.path.join(SMOKE, "run_b")
    run(tiny_args(data_dir, run_b, steps, ["--max_steps", "25"]))
    assert os.path.exists(os.path.join(run_b, "ckpt.pt"))
    with open(os.path.join(run_b, "log.jsonl"), "a") as f:  # as if the job died after step 25
        f.write(json.dumps({"step": 26, "tokens": 0, "train_loss": 99.0}) + "\n")
    out = run(tiny_args(data_dir, run_b, steps))
    assert "resumed from" in out and "at step 25" in out
    log_b = read_log(run_b)
    train_b = [(r["step"], r["train_loss"]) for r in log_b if "train_loss" in r]
    assert [s for s, _ in train_b] == list(range(1, steps + 1)), "log steps not continuous after resume"
    worst = max(abs(train_a[s] - l) for s, l in train_b)
    assert worst < 1e-5, f"resumed run differs from uninterrupted run by {worst}"
    print(f"  ok: stop at 25 + resume == uninterrupted run (max loss diff {worst:.1e}); stale log line dropped")

    print("4. eval, samples, plots", flush=True)
    eval_dir = os.path.join(HERE, "data", "eval")
    if not args.offline:
        run(["eval_hellaswag.py", "--run_dir", run_a, "--tasks", "hellaswag", "arc_easy", "--limit", "20",
             "--data_dir", eval_dir, "--device", "cpu"])
        res = [json.loads(l) for l in open(os.path.join(run_a, "eval_results.jsonl"))]
        assert len(res) == 2 * len(os.listdir(os.path.join(run_a, "snapshots"))), "missing eval results"
        out = run(["eval_hellaswag.py", "--run_dir", run_a, "--tasks", "hellaswag", "arc_easy", "--limit", "20",
                   "--data_dir", eval_dir, "--device", "cpu"])
        assert "already evaluated" in out
        print(f"  ok: eval_hellaswag.py scored {len(res)} (snapshot, task) pairs; reruns skip finished ones")
        if args.gpt2:
            out = run(["eval_hellaswag.py", "--gpt2", "--tasks", "hellaswag", "--limit", str(args.gpt2),
                       "--data_dir", eval_dir, "--device", "cpu", "--out", os.path.join(run_a, "eval_results.jsonl")])
            print("  " + [l for l in out.splitlines() if "gpt2" in l][-1].strip())
    run(["sample.py", "--run_dir", run_a, "--max_new_tokens", "20", "--device", "cpu"])
    with open(os.path.join(run_a, "samples.md"), encoding="utf-8") as f:
        assert f.read().count("**step_") == 12  # 4 prompts x 3 checkpoints
    print("  ok: sample.py wrote samples for 4 prompts x 3 checkpoints")
    run(["plot.py", "--run_dir", run_a])
    pngs = sorted(os.listdir(os.path.join(run_a, "plots")))
    assert {"loss.png", "perplexity.png", "throughput.png"} <= set(pngs), pngs
    print(f"  ok: plot.py wrote {', '.join(pngs)}")
    print(f"SMOKE TEST PASSED in {time.time() - t_start:.0f}s  (outputs in {SMOKE})")


if __name__ == "__main__":
    main()
