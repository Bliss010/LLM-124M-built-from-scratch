"""Train GPT-2 small on tokenized FineWeb-Edu shards (from prepare_data.py).

    python train.py --data_dir DATA --out_dir RUN                 # full run: 2.5B tokens
    python train.py --data_dir DATA --out_dir RUN --token_budget 1e9

Resuming is automatic: rerunning the same command continues from RUN/ckpt.pt (model,
optimizer, step and the exact data position). On Slurm, the job script forwards SIGUSR1
before the time limit; training then saves a checkpoint and exits cleanly. SIGTERM
(scancel, preemption) does the same. When the token budget is reached, RUN/DONE is written.

Outputs in RUN/:
  log.jsonl              one line per step (train loss, lr, grad norm, tokens/s, MFU) and per eval (val loss)
  ckpt.pt                latest full checkpoint (~1.5 GB, overwritten atomically)
  snapshots/step_*.pt    weights-only snapshots for eval and samples (~0.5 GB each)
"""
import argparse
import glob
import json
import math
import os
import signal
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True, help="folder with train_*.bin and val_*.bin")
    p.add_argument("--out_dir", required=True)
    # model (defaults: GPT-2 small)
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--vocab_size", type=int, default=50304)
    # budget and batch
    p.add_argument("--token_budget", type=float, default=2.5e9, help="training tokens; sets the number of steps")
    p.add_argument("--total_batch", type=int, default=2 ** 19, help="tokens per optimizer step (~0.5M)")
    p.add_argument("--micro_batch", type=int, default=0, help="sequences per forward pass; 0 = pick from GPU memory")
    p.add_argument("--max_steps", type=int, default=0,
                   help="stop (with a checkpoint) once this step is reached; for tests. The LR schedule still "
                        "follows --token_budget")
    # optimizer
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr_frac", type=float, default=0.1, help="cosine decays to lr * this")
    p.add_argument("--warmup_steps", type=int, default=250)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # eval, logging, checkpoints
    p.add_argument("--eval_every", type=int, default=250, help="steps between validation-loss evals")
    p.add_argument("--val_tokens", type=int, default=5 * 2 ** 20, help="validation tokens per eval (fixed set)")
    p.add_argument("--ckpt_every", type=int, default=250, help="steps between full checkpoints")
    p.add_argument("--snapshot_every", type=int, default=500, help="steps between weights-only snapshots")
    p.add_argument("--snapshot_steps", default="100,250", help="extra early snapshot steps, comma separated")
    p.add_argument("--log_every", type=int, default=10, help="steps between printed lines (log.jsonl gets every step)")
    # system
    p.add_argument("--device", default="auto", help="auto, cuda or cpu")
    p.add_argument("--dtype", default="auto", help="auto (bf16 on Ampere+, fp16 on older GPUs, fp32 on CPU), "
                                                   "bfloat16, float16 or float32")
    p.add_argument("--compile", default="auto", choices=["auto", "on", "off"],
                   help="torch.compile; auto = on for CUDA, falls back to eager if compiling fails")
    p.add_argument("--peak_tflops", type=float, default=0, help="GPU peak for MFU; 0 = guess from the GPU name")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------
# data


class ShardLoader:
    """Reads contiguous (B, T) batches from uint16 token shards.

    The shard order is a seeded permutation, redrawn each epoch; inside a shard, reading is
    sequential. The position (epoch, shard index, token offset) is part of the checkpoint,
    so a resumed run sees exactly the tokens an uninterrupted run would have seen."""

    def __init__(self, files, seed):
        assert files, "no shards found"
        self.files = sorted(files)
        self.seed = seed
        self.epoch, self.shard_i, self.pos = 0, 0, 0
        self._order = self._perm(0)
        self._open = (None, None)

    def _perm(self, epoch):
        return np.random.default_rng(self.seed + epoch).permutation(len(self.files)).tolist()

    def _tokens(self, i):
        if self._open[0] != i:
            self._open = (i, np.memmap(self.files[i], dtype=np.uint16, mode="r"))
        return self._open[1]

    def next_batch(self, B, T):
        n = B * T + 1
        while True:
            toks = self._tokens(self._order[self.shard_i])
            if self.pos + n <= len(toks):
                break
            self.shard_i, self.pos = self.shard_i + 1, 0  # rest of this shard is too short: next shard
            if self.shard_i == len(self.files):
                self.epoch, self.shard_i = self.epoch + 1, 0
                self._order = self._perm(self.epoch)
                print(f"[data] all training shards used: starting epoch {self.epoch} (data repeats)", flush=True)
        buf = torch.from_numpy(toks[self.pos:self.pos + n].astype(np.int64))
        self.pos += B * T
        return buf[:-1].view(B, T), buf[1:].view(B, T)

    def state_dict(self):
        return {"epoch": self.epoch, "shard_i": self.shard_i, "pos": self.pos,
                "files": [os.path.basename(f) for f in self.files]}

    def load_state_dict(self, s):
        if s["files"] != [os.path.basename(f) for f in self.files]:
            print("[data] WARNING: the shard list changed since the checkpoint; data order will differ", flush=True)
        self.epoch, self.shard_i, self.pos = s["epoch"], s["shard_i"], s["pos"]
        self._order = self._perm(self.epoch)


def load_val_tokens(data_dir, n):
    files = sorted(glob.glob(os.path.join(data_dir, "val_*.bin")))
    assert files, f"no val_*.bin in {data_dir}"
    toks = np.concatenate([np.memmap(f, dtype=np.uint16, mode="r") for f in files])
    if len(toks) < n + 1:
        print(f"[data] val set has only {len(toks):,} tokens; using all of it", flush=True)
        n = len(toks) - 1
    return torch.from_numpy(toks[:n + 1].astype(np.int64))


# ---------------------------------------------------------------------------------------
# helpers


def lr_at(step, total_steps, args):
    """Linear warmup, then cosine decay to min_lr_frac * lr at the last step."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
    min_lr = args.lr * args.min_lr_frac
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (args.lr - min_lr)


def guess_peak_flops(dtype):
    """Dense peak FLOP/s of the GPU for the training dtype, for the MFU estimate."""
    name = torch.cuda.get_device_name()
    table = [("H200", 989e12), ("H100", 989e12), ("A100", 312e12), ("L40S", 362e12), ("A40", 150e12),
             ("A6000", 155e12), ("A5000", 111e12), ("L4", 121e12), ("V100", 125e12), ("T4", 65e12),
             ("P100", 19e12)]
    for key, flops in table:
        if key in name:
            return flops if dtype != torch.float32 else flops / 16
    print(f"[mfu] unknown GPU '{name}': assuming 312 TFLOPS; pass --peak_tflops", flush=True)
    return 312e12


def auto_micro_batch(seq_len, device):
    if device != "cuda":
        return 4
    gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    b = 64 if gb >= 75 else 32 if gb >= 38 else 16 if gb >= 20 else 8
    return max(1, b * 1024 // seq_len)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def truncate_log(path, step):
    """After a resume, drop log lines written after the checkpoint (they will be redone)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = [l for l in f if l.strip() and json.loads(l).get("step", 0) <= step]
    with open(path, "w") as f:
        f.writelines(lines)


# ---------------------------------------------------------------------------------------
# main


def main(argv=None):
    args = get_args(argv)
    os.makedirs(os.path.join(args.out_dir, "snapshots"), exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    log_path = os.path.join(args.out_dir, "log.jsonl")
    done_path = os.path.join(args.out_dir, "DONE")
    if os.path.exists(done_path):
        print(f"{done_path} exists: training already finished. Nothing to do.")
        return 0

    # --- device and precision
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.dtype == "auto":
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name()}  "
              f"({torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB)", flush=True)
    autocast = (torch.autocast(device_type=device, dtype=dtype) if dtype != torch.float32 else nullcontext())
    scaler = torch.amp.GradScaler(device, enabled=(dtype == torch.float16))

    # --- batch geometry
    T = args.seq_len
    B = args.micro_batch or auto_micro_batch(T, device)
    assert args.total_batch % (B * T) == 0, f"total_batch {args.total_batch} must be a multiple of B*T = {B * T}"
    accum = args.total_batch // (B * T)
    total_steps = math.ceil(args.token_budget / args.total_batch)
    print(f"micro batch {B} x {T}, grad accumulation {accum}, {args.total_batch:,} tokens/step, "
          f"{total_steps:,} steps = {total_steps * args.total_batch / 1e9:.3f}B tokens, dtype {dtype}", flush=True)

    # --- model, optimizer, data
    cfg = GPTConfig(block_size=T, vocab_size=args.vocab_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd)
    raw_model = GPT(cfg).to(device)
    print(f"model: {raw_model.num_params() / 1e6:.2f}M parameters", flush=True)
    optimizer = raw_model.configure_optimizer(args.lr, args.weight_decay, (args.beta1, args.beta2), device)
    train_files = sorted(glob.glob(os.path.join(args.data_dir, "train_*.bin")))
    loader = ShardLoader(train_files, args.seed)
    n_train = sum(os.path.getsize(f) // 2 for f in train_files)
    print(f"data: {len(train_files)} train shards, {n_train / 1e9:.3f}B tokens", flush=True)
    if n_train < args.token_budget:
        print(f"[data] WARNING: budget {args.token_budget / 1e9:.2f}B > data {n_train / 1e9:.2f}B; "
              f"some data will repeat", flush=True)
    val_tokens = load_val_tokens(args.data_dir, args.val_tokens)

    # --- resume
    step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        loader.load_state_dict(ck["loader"])
        step = ck["step"]
        if ck["args"].get("token_budget") != args.token_budget:
            print(f"WARNING: token_budget changed from {ck['args'].get('token_budget')} to {args.token_budget}; "
                  f"the LR schedule changes from here on", flush=True)
        truncate_log(log_path, step)
        print(f"resumed from {ckpt_path} at step {step}", flush=True)
        del ck

    # --- compile (with eager fallback)
    model = raw_model
    use_compile = args.compile == "on" or (args.compile == "auto" and device == "cuda")
    if use_compile:
        try:
            t0 = time.time()
            model = torch.compile(raw_model)
            x = y = torch.zeros(B, T, dtype=torch.long)  # dummy batch: compile now, consume no data
            with autocast:
                _, loss = model(x.to(device), y.to(device))
            loss.backward()
            optimizer.zero_grad(set_to_none=True)
            print(f"torch.compile OK ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001 - any compiler failure: train eager instead
            print(f"torch.compile failed ({type(e).__name__}: {str(e)[:300]}); continuing without it", flush=True)
            model = raw_model
            optimizer.zero_grad(set_to_none=True)

    # --- signals: checkpoint and exit at the next step boundary
    stop = {"sig": None}

    def on_signal(signum, _frame):
        stop["sig"] = signal.Signals(signum).name
        print(f"received {stop['sig']}: will checkpoint after this step and exit", flush=True)

    for name in ("SIGUSR1", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)

    flops_per_step = raw_model.flops_per_token() * args.total_batch
    peak = (args.peak_tflops * 1e12 if args.peak_tflops else guess_peak_flops(dtype)) if device == "cuda" else 0
    snapshot_steps = {int(s) for s in args.snapshot_steps.split(",") if s.strip()}
    log_f = open(log_path, "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    @torch.no_grad()
    def evaluate_val():
        model.eval()
        n_batches = max(1, (len(val_tokens) - 1) // (B * T))
        total = torch.zeros((), device=device)
        for i in range(n_batches):
            chunk = val_tokens[i * B * T: (i + 1) * B * T + 1]
            x, y = chunk[:-1].view(B, T).to(device), chunk[1:].view(B, T).to(device)
            with autocast:
                _, loss = model(x, y)
            total += loss.float()
        model.train()
        return (total / n_batches).item()

    def save_snapshot():
        path = os.path.join(args.out_dir, "snapshots", f"step_{step:06d}.pt")
        atomic_save({"model": raw_model.state_dict(), "config": asdict(cfg), "step": step,
                     "tokens": step * args.total_batch}, path)

    def save_ckpt():
        t0 = time.time()
        atomic_save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                     "loader": loader.state_dict(), "step": step, "config": asdict(cfg), "args": vars(args)},
                    ckpt_path)
        print(f"checkpoint saved at step {step} ({time.time() - t0:.1f}s)", flush=True)

    if step == 0:
        vl = evaluate_val()
        print(f"step 0 | val loss {vl:.4f} (ln(50257) = {math.log(50257):.4f} for a uniform guess)", flush=True)
        log({"step": 0, "tokens": 0, "val_loss": vl})

    # --- training loop
    model.train()
    dts = []
    while step < total_steps:
        if stop["sig"] or (args.max_steps and step >= args.max_steps):
            break
        t0 = time.time()
        lr = lr_at(step, total_steps, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss_sum = torch.zeros((), device=device)
        for _ in range(accum):
            x, y = loader.next_batch(B, T)
            if device == "cuda":
                x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
            with autocast:
                _, loss = model(x, y)
            loss = loss / accum
            loss_sum += loss.detach().float()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        step += 1

        train_loss = loss_sum.item()
        if not math.isfinite(train_loss):
            print(f"step {step}: loss is {train_loss}; stopping without overwriting the checkpoint", flush=True)
            return 1
        tok_s = args.total_batch / dt
        mfu = flops_per_step / dt / peak if peak else 0.0
        dts.append(dt)
        log({"step": step, "tokens": step * args.total_batch, "train_loss": train_loss, "lr": lr,
             "grad_norm": norm.item(), "dt": dt, "tok_per_s": tok_s, "mfu": mfu})
        if step % args.log_every == 0 or step == 1:
            avg = sum(dts[-50:]) / len(dts[-50:])
            eta_h = (total_steps - step) * avg / 3600
            print(f"step {step:5d}/{total_steps} | loss {train_loss:.4f} | lr {lr:.2e} | norm {norm.item():.3f} | "
                  f"{dt * 1000:.0f} ms | {tok_s / 1e3:.0f}k tok/s | MFU {mfu * 100:.1f}% | ETA {eta_h:.2f} h",
                  flush=True)

        if step % args.eval_every == 0 or step == total_steps:
            vl = evaluate_val()
            print(f"step {step} | val loss {vl:.4f} | ppl {math.exp(vl):.2f}", flush=True)
            log({"step": step, "tokens": step * args.total_batch, "val_loss": vl})
        if step in snapshot_steps or step % args.snapshot_every == 0 or step == total_steps:
            save_snapshot()
        if step % args.ckpt_every == 0 or step == total_steps:
            save_ckpt()

    if step == total_steps:
        with open(done_path, "w") as f:
            json.dump({"step": step, "tokens": step * args.total_batch}, f)
        print(f"training finished: {step} steps, {step * args.total_batch / 1e9:.3f}B tokens", flush=True)
    else:
        save_ckpt()
        why = stop["sig"] or f"--max_steps {args.max_steps}"
        print(f"stopped at step {step}/{total_steps} ({why}); rerun the same command to resume", flush=True)
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
