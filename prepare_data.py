"""Stream FineWeb-Edu (sample-10BT) from HuggingFace and tokenize it into uint16 shards.

    python prepare_data.py --out_dir DATA                       # 10M val + 2.6B train tokens (~5.2 GB)
    python prepare_data.py --out_dir DATA --train_tokens 2e6    # tiny, for a local test

Streaming means only the documents actually used are downloaded (no 25+ GB parquet cache).
Each document is tokenized with the GPT-2 tokenizer (tiktoken) and preceded by <|endoftext|>.
Output in DATA/:
  val_000000.bin         the first --val_tokens tokens (whole documents), held out
  train_000001.bin ...   --shard_tokens tokens each, until --train_tokens are written
  meta.json              counts and settings; written last, so its presence means "complete"
The .bin files are raw uint16 arrays (GPT-2 ids < 65536) with no header: np.memmap reads them.
If the job dies, rerun it: it starts over (about an hour on 16 CPUs) unless meta.json exists.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import time

import numpy as np

_ENC = None


def _init_worker():
    global _ENC
    import tiktoken
    _ENC = tiktoken.get_encoding("gpt2")


def tokenize_docs(texts):
    """List of documents -> list of uint16 arrays, each starting with <|endoftext|>."""
    eot = _ENC.eot_token
    out = []
    for t in texts:
        ids = [eot] + _ENC.encode_ordinary(t)
        out.append(np.asarray(ids, dtype=np.uint16))  # GPT-2 vocab (50257) fits in uint16
    return out


def write_bin(path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(arr.astype(np.uint16, copy=False).tobytes())
    os.replace(tmp, path)


def doc_batches(args):
    from datasets import load_dataset
    ds = load_dataset(args.dataset, name=args.name, split="train", streaming=True)
    ds = ds.select_columns(["text"])
    batch = []
    for ex in ds:
        batch.append(ex["text"])
        if len(batch) == args.docs_per_task:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--name", default="sample-10BT")
    p.add_argument("--train_tokens", type=float, default=2.6e9, help="a little over the 2.5B training budget")
    p.add_argument("--val_tokens", type=float, default=1e7)
    p.add_argument("--shard_tokens", type=float, default=1e8, help="tokens per train shard (200 MB)")
    p.add_argument("--num_proc", type=int, default=max(1, min(32, (os.cpu_count() or 2) - 1)))
    p.add_argument("--docs_per_task", type=int, default=512)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "meta.json")
    if os.path.exists(meta_path):
        print(f"{meta_path} exists: data already prepared. Delete the folder to redo it.")
        return
    train_target, val_target, shard_size = int(args.train_tokens), int(args.val_tokens), int(args.shard_tokens)

    t0 = time.time()
    n_docs = 0
    val_parts, val_count = [], 0
    buf = np.empty(shard_size, dtype=np.uint16)
    fill, shard_idx, train_count = 0, 1, 0
    done = False

    def flush_train(n):
        nonlocal fill, shard_idx, train_count
        path = os.path.join(args.out_dir, f"train_{shard_idx:06d}.bin")
        write_bin(path, buf[:n])
        train_count += n
        rate = (val_count + train_count) / (time.time() - t0)
        print(f"wrote {os.path.basename(path)}: {n:,} tokens | train total {train_count / 1e9:.3f}B | "
              f"{n_docs:,} docs | {rate / 1e6:.2f}M tok/s | {(time.time() - t0) / 60:.1f} min", flush=True)
        shard_idx += 1
        fill = 0

    print(f"streaming {args.dataset}/{args.name} with {args.num_proc} tokenizer processes", flush=True)
    with mp.Pool(args.num_proc, initializer=_init_worker) as pool:
        pending = collections.deque()
        batches = doc_batches(args)
        exhausted = False
        while not done:
            # keep a bounded number of tasks in flight (Pool.imap would read the whole stream ahead)
            while not exhausted and len(pending) < 2 * args.num_proc:
                try:
                    pending.append(pool.apply_async(tokenize_docs, (next(batches),)))
                except StopIteration:
                    exhausted = True
            if not pending:
                print("dataset exhausted before the token target", flush=True)
                break
            for doc in pending.popleft().get():
                n_docs += 1
                if val_count < val_target:  # validation: whole documents only
                    val_parts.append(doc)
                    val_count += len(doc)
                    if val_count >= val_target:
                        write_bin(os.path.join(args.out_dir, "val_000000.bin"), np.concatenate(val_parts))
                        print(f"wrote val_000000.bin: {val_count:,} tokens", flush=True)
                        val_parts = []
                    continue
                pos = 0  # training: documents may span shard boundaries
                while pos < len(doc):
                    take = min(len(doc) - pos, shard_size - fill, train_target - train_count - fill)
                    buf[fill:fill + take] = doc[pos:pos + take]
                    fill += take
                    pos += take
                    if train_count + fill >= train_target:
                        flush_train(fill)
                        done = True
                        break
                    if fill == shard_size:
                        flush_train(fill)
                if done:
                    break
        batches.close()  # stop the HTTP stream cleanly
        pool.terminate()
    if not done:  # stream ended early: keep what we have
        if val_parts:
            write_bin(os.path.join(args.out_dir, "val_000000.bin"), np.concatenate(val_parts))
        if fill:
            flush_train(fill)

    meta = {"dataset": f"{args.dataset}/{args.name}", "tokenizer": "gpt2 (tiktoken)", "dtype": "uint16",
            "val_tokens": val_count, "train_tokens": train_count, "train_shards": shard_idx - 1,
            "documents": n_docs, "minutes": round((time.time() - t0) / 60, 1)}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
