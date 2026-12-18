"""One bounded pass over a balanced index. Export initialization weights only."""

import argparse
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch

from ws20.model import Policy, imitation_loss


def dataset(data, index, extra=None, cache=None, workers=16):
    index_bytes = index.read_bytes()
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    payload = json.loads(index_bytes.decode("utf8"))
    if (
        hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
        != payload["manifest"]
    ):
        raise ValueError("index and source manifest differ")
    sources = {
        s: data for s in json.loads((data / "manifest.json").read_text("utf8"))["seeds"]
    }
    hashes = payload.get("extra_manifests", [])
    if "extra_manifest" in payload:
        hashes = [payload["extra_manifest"]]
    if len(extra or ()) != len(hashes):
        raise ValueError("expected the same supplementary datasets as the index")
    for directory, expected in zip(extra or (), hashes):
        if (
            hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError("missing or mismatched supplementary dataset")
        for s in json.loads((directory / "manifest.json").read_text("utf8"))["seeds"]:
            if s in sources:
                raise ValueError("duplicate seed")
            sources[s] = directory
    samples = payload["samples"]
    if not 0 < len(samples) <= 262144 or len(set(map(tuple, samples))) != len(samples):
        raise ValueError("expected 1..262144 unique demonstrations")
    if payload["report"]["missing_cores"]:
        raise ValueError("missing activated cores, collect more games")

    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as cached:
            if (
                "index_sha256" in cached
                and str(cached["index_sha256"].item()) == index_sha
                and cached["frames"].shape == (len(samples), TACTICAL_BIN_BYTES)
                and cached["labels"].shape == (len(samples), 4)
            ):
                return cached["frames"], cached["labels"]

    positions = defaultdict(list)
    for pos, (seed, i) in enumerate(samples):
        positions[seed].append((pos, i))
    frames = np.empty((len(samples), TACTICAL_BIN_BYTES), dtype=np.uint8)
    labels = np.empty((len(samples), 4), dtype=np.int32)

    def load_seed(pair):
        seed, items = pair
        dest, src = map(list, zip(*items))
        source = sources[seed]
        meta = json.loads((source / f"{seed}.json").read_text("utf8"))
        actions = [d for d in meta["history"] if d["learn"]]
        edits = Counter(d["r"] for d in actions if d["label"] == "move")
        if not meta["stats"]["assault_cleared"] or meta["seed"] != seed or min(src) < 0:
            raise ValueError("invalid demonstration")
        with np.load(source / f"{seed}.npz", allow_pickle=False) as arr:
            seed_frames = arr["frames"][src]
            seed_labels = arr["labels"][src]
        frames[dest] = seed_frames
        labels[dest, :3] = seed_labels
        for pos, i in items:
            d = actions[i]
            if (
                d["changed"]
                or d["timeout"]
                or d["label"] in {"commandChoice", "band"}
                or tuple(labels[pos, :3])
                != (d["action"], d["r"], d["label"] == "field")
            ):
                raise ValueError("record and training label differ")
            labels[pos, 3] = edits[d["r"]]

    n_workers = max(1, min(workers, len(positions)))
    if n_workers == 1:
        for pair in positions.items():
            load_seed(pair)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for _ in pool.map(load_seed, positions.items()):
                pass

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            frames=frames,
            labels=labels,
            index_sha256=np.array(index_sha),
        )
        tmp.replace(cache)
    return frames, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--extra", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.0,
        help="seed-level held-out fraction for best-val early selection",
    )
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache", type=Path, help="optional packed .npz dataset cache")
    p.add_argument("--no-cache", action="store_true", help="disable default dataset cache")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if (
        a.out.exists()
        or a.batch_size < 1
        or a.workers < 1
        or a.epochs < 1
        or a.lr <= 0
        or a.weight_decay < 0
        or not (0.0 <= a.val_frac < 0.5)
    ):
        p.error("invalid checkpoint path or hyperparameters")
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    cache = None if a.no_cache else (a.cache or a.index.with_suffix(".cache.npz"))
    frames, labels = dataset(a.data, a.index, a.extra, cache=cache, workers=a.workers)

    rng = np.random.default_rng(a.seed)
    if a.val_frac > 0:
        sample_seeds = np.array(
            [s for s, _ in json.loads(a.index.read_text("utf8"))["samples"]]
        )
        uniq = np.unique(sample_seeds)
        n_val = max(1, int(round(len(uniq) * a.val_frac)))
        val_set = set(rng.choice(uniq, size=n_val, replace=False).tolist())
        is_val = np.array([s in val_set for s in sample_seeds])
        train_ids = np.flatnonzero(~is_val)
        val_ids = np.flatnonzero(is_val)
    else:
        train_ids = np.arange(len(labels))
        val_ids = np.empty(0, dtype=np.int64)

    model = Policy().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=a.weight_decay
    )
    use_bf16 = device.type == "cuda"
    total_steps = a.epochs * math.ceil(len(train_ids) / a.batch_size)
    step_no = 0
    best_val = float("inf")
    best_epoch = a.epochs
    best_state = None
    print(
        "seed",
        a.seed,
        "device",
        device,
        "train",
        len(train_ids),
        "val",
        len(val_ids),
        "epochs",
        a.epochs,
        flush=True,
    )
    for ep in range(1, a.epochs + 1):
        model.train()
        order = train_ids if a.epochs == 1 else train_ids[rng.permutation(len(train_ids))]
        tr_sum = 0.0
        for i in range(0, len(order), a.batch_size):
            if a.epochs > 1:
                prog = step_no / max(1, total_steps - 1)
                cur_lr = a.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            sl = order[i : i + a.batch_size]
            x = unpack_tactical_binary_batch(frames[sl], device)
            y = torch.as_tensor(labels[sl], device=device).long()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                joint, kind, _, mask, groups = model(x)
                if not mask.gather(1, y[:, :1]).all():
                    raise ValueError("teacher action missing from model mask")
                loss = imitation_loss(
                    joint, y[:, 0], y[:, 2].bool(), kind, y[:, 3], groups
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            step_no += 1
            tr_sum += loss.item() * len(y)
            if a.epochs == 1 and (
                i % (10 * a.batch_size) == 0 or i + a.batch_size >= len(order)
            ):
                print(
                    json.dumps(
                        {
                            "samples": i + len(y),
                            "loss": loss.item(),
                            "norm": norm.item(),
                        }
                    ),
                    flush=True,
                )
        tr_loss = tr_sum / len(order)
        if len(val_ids) > 0:
            model.eval()
            val_sum = 0.0
            t_ok, t_tot = Counter(), Counter()
            with torch.inference_mode():
                for i in range(0, len(val_ids), 256):
                    sl = val_ids[i : i + 256]
                    x = unpack_tactical_binary_batch(frames[sl], device)
                    y = torch.as_tensor(labels[sl], device=device).long()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        joint, kind, _, mask, groups = model(x)
                        vloss = imitation_loss(
                            joint, y[:, 0], y[:, 2].bool(), kind, y[:, 3], groups
                        )
                    val_sum += vloss.item() * len(sl)
                    true_t = groups.gather(1, y[:, :1])[:, 0]
                    pred_t = kind.argmax(1)
                    for tid in (0, 1, 2, 4, 8, 9, 11):
                        sel = true_t == tid
                        if sel.any():
                            t_ok[tid] += int((pred_t[sel] == tid).sum())
                            t_tot[tid] += int(sel.sum())
            val_loss = val_sum / len(val_ids)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())
            acc = {
                k: round(t_ok[tid] / max(1, t_tot[tid]), 3)
                for k, tid in (
                    ("buy", 0),
                    ("ref", 1),
                    ("upg", 2),
                    ("sell", 4),
                    ("dep", 8),
                    ("mov", 9),
                    ("rdy", 11),
                )
            }
            print(
                json.dumps(
                    {
                        "epoch": ep,
                        "train_loss": round(tr_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "best_epoch": best_epoch,
                        "acc": acc,
                    }
                ),
                flush=True,
            )
        elif a.epochs > 1:
            print(
                json.dumps({"epoch": ep, "train_loss": round(tr_loss, 4)}),
                flush=True,
            )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    torch.save(
        {
            "model": best_state if best_state is not None else model.state_dict(),
            "seed": a.seed,
            "samples": len(labels),
            "epochs": a.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val if best_state is not None else None,
            "index_sha256": hashlib.sha256(a.index.read_bytes()).hexdigest(),
        },
        tmp,
    )
    tmp.replace(a.out)


if __name__ == "__main__":
    main()
