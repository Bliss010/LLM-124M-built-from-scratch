"""Plots for the presentation, from RUN/log.jsonl and RUN/eval_results.jsonl.

    python plot.py --run_dir RUN          # writes RUN/plots/*.png and prints a summary table

  loss.png         train loss (raw and smoothed) and validation loss vs tokens
  perplexity.png   validation perplexity vs tokens (log scale)
  hellaswag.png    HellaSwag acc_norm per snapshot vs GPT-2 124M and the 25% random baseline
  arc_easy.png     the same for ARC-Easy (plain acc, its standard metric), if it was evaluated
  throughput.png   training tokens/s and MFU per step
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS = "#257de0"      # series 1 (blue): our model
REF = "#f47230"       # series 2 (orange): OpenAI GPT-2 / validation loss
MUTED = "#8a8a8a"     # baselines and raw curves
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def smooth(xs):
    """Centered moving average over ~1% of the run (no lag, unlike an EMA)."""
    h = max(1, len(xs) // 200)
    csum = [0.0]
    for x in xs:
        csum.append(csum[-1] + x)
    return [(csum[min(len(xs), i + h + 1)] - csum[max(0, i - h)]) / (min(len(xs), i + h + 1) - max(0, i - h))
            for i in range(len(xs))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--dpi", type=int, default=160)
    args = p.parse_args()
    out_dir = os.path.join(args.run_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    log = read_jsonl(os.path.join(args.run_dir, "log.jsonl"))
    by_step = {}
    for r in log:  # last record wins if a step was logged twice
        by_step[("val" if "val_loss" in r else "train", r["step"])] = r
    train = sorted((r for (k, _), r in by_step.items() if k == "train"), key=lambda r: r["step"])
    val = sorted((r for (k, _), r in by_step.items() if k == "val"), key=lambda r: r["step"])
    written = []

    # --- loss
    if train or val:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if train:
            x = [r["tokens"] / 1e9 for r in train]
            y = [r["train_loss"] for r in train]
            ax.plot(x, y, color=MUTED, lw=0.6, alpha=0.35, label="train (per step)")
            ys = smooth(y)
            ax.plot(x, ys, color=OURS, lw=2, label="train (smoothed)")
        if val:
            vx = [r["tokens"] / 1e9 for r in val]
            vy = [r["val_loss"] for r in val]
            ax.plot(vx, vy, color=REF, lw=2, marker="o", ms=4, label="validation")
        # end labels; pushed apart vertically, since train and val loss end up nearly equal
        above = bool(val) and (not train or vy[-1] >= ys[-1])
        if train:
            end_label(ax, x[-1], ys[-1], f"train {ys[-1]:.2f}", OURS, dy=-9 if above else 9)
        if val:
            end_label(ax, vx[-1], vy[-1], f"val {vy[-1]:.2f}", REF, dy=9 if above else -9)
        lo = min([r["train_loss"] for r in train] + [r["val_loss"] for r in val])
        ax.set_ylim(max(0, lo - 0.3), min(11.5, lo + 5))
        style(ax, "Training and validation loss", "tokens seen (billions)", "cross-entropy loss (nats/token)")
        ax.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "loss.png"), dpi=args.dpi)
        plt.close(fig)
        written.append("loss.png")

    # --- perplexity
    if val:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        vx = [r["tokens"] / 1e9 for r in val]
        vp = [math.exp(r["val_loss"]) for r in val]
        ax.plot(vx, vp, color=OURS, lw=2, marker="o", ms=4)
        ax.set_yscale("log")
        end_label(ax, vx[-1], vp[-1], f"{vp[-1]:.1f}", OURS)
        style(ax, "Validation perplexity (FineWeb-Edu held-out shard)", "tokens seen (billions)",
              "perplexity = exp(val loss), log scale")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "perplexity.png"), dpi=args.dpi)
        plt.close(fig)
        written.append("perplexity.png")

    # --- multiple-choice evals
    results = read_jsonl(os.path.join(args.run_dir, "eval_results.jsonl"))
    # Each task's usual metric: HellaSwag acc_norm (length-normalized; GPT-2 29.55%),
    # ARC-Easy plain acc (GPT-2 43.81%, the lm-eval-harness number; per-token
    # normalization lowers it to 38.2% because short wrong answers win).
    tasks = {"hellaswag": ("acc_norm", "HellaSwag accuracy (acc_norm, {n:,} val questions)"),
             "arc_easy": ("acc", "ARC-Easy accuracy (acc, {n:,} test questions)")}
    summary = []
    for task, (metric, title) in tasks.items():
        rs = [r for r in results if r["task"] == task]
        if not rs:
            continue
        n_full = max(r["n"] for r in rs)
        rs = [r for r in rs if r["n"] == n_full]  # ignore quick --limit runs
        ours = sorted((r for r in rs if r["model"] != "gpt2" and r["tokens"] is not None), key=lambda r: r["tokens"])
        gpt2 = [r for r in rs if r["model"] == "gpt2"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        xmax = max([r["tokens"] / 1e9 for r in ours] or [1.0])
        if ours:
            x = [r["tokens"] / 1e9 for r in ours]
            y = [100 * r[metric] for r in ours]
            ax.plot(x, y, color=OURS, lw=2, marker="o", ms=5, label="our GPT-2 (124M)")
            end_label(ax, x[-1], y[-1], f"ours {y[-1]:.1f}%", OURS)
        if gpt2:
            g = 100 * gpt2[-1][metric]
            ax.axhline(g, color=REF, lw=2, ls="--", label="OpenAI GPT-2 124M")
            ax.annotate(f"OpenAI GPT-2 124M {g:.1f}%", (0, g), xytext=(0, 5), textcoords="offset points",
                        fontsize=9, color=TEXT)
        rnd = 100 * rs[0]["random"]
        ax.axhline(rnd, color=MUTED, lw=1.5, ls=":", label="random guessing")
        ax.annotate(f"random {rnd:.0f}%", (xmax, rnd), xytext=(0, 5), textcoords="offset points",
                    fontsize=9, color=TEXT2, ha="right")
        ax.set_xlim(left=0, right=xmax * 1.15)
        top = max([100 * r[metric] for r in rs] + [rnd])
        ax.set_ylim(rnd - 3, top + 3)
        style(ax, title.format(n=n_full), "tokens seen (billions)", "accuracy (%)")  # lines are labeled directly
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{task}.png"), dpi=args.dpi)
        plt.close(fig)
        written.append(f"{task}.png")
        if ours:
            summary.append((task, "ours (final)", ours[-1]["acc"], ours[-1]["acc_norm"], n_full))
        if gpt2:
            summary.append((task, "OpenAI GPT-2", gpt2[-1]["acc"], gpt2[-1]["acc_norm"], n_full))

    # --- throughput
    steady = [r for r in train if r["step"] > 1]
    if steady:
        fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
        x = [r["step"] for r in steady]
        axes[0].plot(x, [r["tok_per_s"] / 1e3 for r in steady], color=OURS, lw=1)
        style(axes[0], "Training throughput", "", "thousand tokens/s")
        axes[1].plot(x, [100 * r["mfu"] for r in steady], color=OURS, lw=1)
        style(axes[1], "Model FLOPs utilization", "optimizer step", "MFU (%)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "throughput.png"), dpi=args.dpi)
        plt.close(fig)
        written.append("throughput.png")

    print(f"wrote {', '.join(written) or 'nothing (no logs yet)'} to {out_dir}")
    if val:
        print(f"final val loss {val[-1]['val_loss']:.4f}, perplexity {math.exp(val[-1]['val_loss']):.2f} "
              f"at {val[-1]['tokens'] / 1e9:.2f}B tokens")
    if steady:
        tail = steady[-200:]
        print(f"median throughput {sorted(r['tok_per_s'] for r in tail)[len(tail) // 2] / 1e3:.0f}k tok/s, "
              f"MFU {100 * sorted(r['mfu'] for r in tail)[len(tail) // 2]:.1f}% (last {len(tail)} steps)")
    for task, who, acc, accn, n in summary:
        print(f"{task:9} | {who:13} | acc {100 * acc:.2f}% | acc_norm {100 * accn:.2f}% | n={n}")


if __name__ == "__main__":
    main()
