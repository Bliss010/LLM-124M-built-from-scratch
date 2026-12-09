"""Generate text from a few prompts at early, middle and final checkpoints (and GPT-2).

    python sample.py --run_dir RUN                 # first, middle and last snapshot -> RUN/samples.md
    python sample.py --run_dir RUN --gpt2          # plus OpenAI GPT-2 124M for comparison
    python sample.py --ckpt RUN/snapshots/step_002000.pt --prompt "The mitochondria is"

Every checkpoint gets the same random seed per prompt, so differences come from the weights.
"""
import argparse
import glob
import os

import tiktoken
import torch

from model import GPT, load_checkpoint_model

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Photosynthesis is the process by which",
    "In machine learning, overfitting means",
    "Once upon a time, a young girl",
]


def pick_snapshots(run_dir):
    snaps = sorted(glob.glob(os.path.join(run_dir, "snapshots", "step_*.pt")))
    if len(snaps) <= 3:
        return snaps
    return [snaps[0], snaps[len(snaps) // 2], snaps[-1]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir")
    p.add_argument("--ckpt", nargs="*", default=[])
    p.add_argument("--gpt2", action="store_true")
    p.add_argument("--prompt", action="append", help="repeat for several prompts (default: 4 built-in)")
    p.add_argument("--max_new_tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", help="markdown output (default RUN/samples.md)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    enc = tiktoken.get_encoding("gpt2")
    prompts = args.prompt or DEFAULT_PROMPTS
    files = (pick_snapshots(args.run_dir) if args.run_dir and not args.ckpt else [])
    for g in args.ckpt:
        files += sorted(glob.glob(g)) or [g]
    models = [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    if args.gpt2:
        models.append(("OpenAI GPT-2 124M", None))
    assert models, "nothing to sample from: give --run_dir, --ckpt or --gpt2"

    results = {pr: [] for pr in prompts}
    for name, path in models:
        if path is None:
            model, label = GPT.from_pretrained("gpt2").to(device).eval(), name
        else:
            model, info = load_checkpoint_model(path, device)
            tok = info["tokens"]
            label = (name if tok is None else
                     f"{name} ({tok / 1e9:.2f}B tokens)" if tok >= 1e8 else f"{name} ({tok / 1e6:.1f}M tokens)")
        for i, pr in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(args.seed + i)
            idx = torch.tensor([enc.encode_ordinary(pr)], device=device)
            out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k, generator=g)
            text = enc.decode(out[0, idx.size(1):].tolist())
            results[pr].append((label, text))
            print(f"--- {label} | {pr!r}\n{pr}{text}\n", flush=True)
        del model

    out_path = args.out or os.path.join(args.run_dir or ".", "samples.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Text samples\n\ntemperature {args.temperature}, top-k {args.top_k}, "
                f"{args.max_new_tokens} new tokens, seed {args.seed} (same seed for every checkpoint)\n")
        for pr, rows in results.items():
            f.write(f"\n## \"{pr}\"\n")
            for label, text in rows:
                clean = text.replace("<|endoftext|>", " ⏎ ").replace("\n", " ").strip()
                f.write(f"\n**{label}:** {pr} *{clean}*\n")
    print(f"samples written to {out_path}")


if __name__ == "__main__":
    main()
