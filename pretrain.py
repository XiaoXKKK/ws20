"""One bounded pass over a balanced index. Export initialization weights only."""

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch
from torch.nn.parallel import DistributedDataParallel as DDP

from ws20.model import Policy, hierarchical_entropy, imitation_loss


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
    if not 0 < len(samples) <= 4_000_000 or len(set(map(tuple, samples))) != len(samples):
        raise ValueError("expected 1..4000000 unique demonstrations")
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
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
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
        or a.ent_coef < 0
        or not (0.0 <= a.ema_decay < 1.0)
        or not (0.0 <= a.warmup_frac < 0.5)
        or not (0.0 <= a.val_frac < 0.5)
    ):
        p.error("invalid checkpoint path or hyperparameters")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(a.device)

    try:
        torch.manual_seed(a.seed + rank)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        cache = None if a.no_cache else (a.cache or a.index.with_suffix(".cache.npz"))
        if is_ddp:
            if rank == 0:
                frames, labels = dataset(
                    a.data, a.index, a.extra, cache=cache, workers=a.workers
                )
            dist.barrier()
            if rank != 0:
                frames, labels = dataset(
                    a.data, a.index, a.extra, cache=cache, workers=a.workers
                )
        else:
            frames, labels = dataset(
                a.data, a.index, a.extra, cache=cache, workers=a.workers
            )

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

        torch.manual_seed(a.seed)
        raw_model = Policy().to(device)
        ema_model = copy.deepcopy(raw_model) if a.ema_decay > 0 else None
        model = (
            DDP(
                raw_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
            if is_ddp
            else raw_model
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=a.lr, weight_decay=a.weight_decay
        )
        use_bf16 = device.type == "cuda"
        global_batch = a.batch_size * world_size
        steps_per_ep = (
            len(train_ids) // global_batch
            if is_ddp
            else math.ceil(len(train_ids) / a.batch_size)
        )
        total_steps = max(1, a.epochs * max(1, steps_per_ep))
        warmup_steps = int(total_steps * a.warmup_frac) if a.epochs > 1 else 0
        step_no = 0
        best_val = float("inf")
        best_epoch = a.epochs
        best_state = None
        if rank == 0:
            print(
                "seed",
                a.seed,
                "device",
                device,
                "world_size",
                world_size,
                "global_batch",
                global_batch,
                "train",
                len(train_ids),
                "val",
                len(val_ids),
                "epochs",
                a.epochs,
                "lr",
                a.lr,
                flush=True,
            )
        for ep in range(1, a.epochs + 1):
            model.train()
            order = (
                train_ids
                if a.epochs == 1
                else train_ids[rng.permutation(len(train_ids))]
            )
            if is_ddp:
                usable = (len(order) // global_batch) * global_batch
                rank_order = order[:usable][rank::world_size]
            else:
                rank_order = order
            tr_sum = 0.0
            tr_cnt = 0
            for i in range(0, len(rank_order), a.batch_size):
                if a.epochs > 1:
                    if warmup_steps > 0 and step_no < warmup_steps:
                        cur_lr = a.lr * float(step_no + 1) / float(warmup_steps)
                    else:
                        prog = (step_no - warmup_steps) / max(
                            1, total_steps - warmup_steps - 1
                        )
                        prog = min(1.0, max(0.0, prog))
                        cur_lr = a.lr * (
                            0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                        )
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                sl = rank_order[i : i + a.batch_size]
                x = unpack_tactical_binary_batch(frames[sl], device)
                y = torch.as_tensor(labels[sl], device=device).long()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    joint, kind, _, mask, groups = model(x)
                    if not mask.gather(1, y[:, :1]).all():
                        raise ValueError("teacher action missing from model mask")
                    ce_loss = imitation_loss(
                        joint, y[:, 0], y[:, 2].bool(), kind, y[:, 3], groups
                    )
                    if a.ent_coef > 0.0:
                        ht, hc = hierarchical_entropy(joint, kind, mask, groups)
                        loss = ce_loss - a.ent_coef * (ht + hc)
                    else:
                        loss = ce_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                if ema_model is not None:
                    with torch.no_grad():
                        for p_e, p_m in zip(ema_model.parameters(), raw_model.parameters()):
                            p_e.lerp_(p_m, 1.0 - a.ema_decay)
                        for b_e, b_m in zip(ema_model.buffers(), raw_model.buffers()):
                            b_e.copy_(b_m)
                step_no += 1
                tr_sum += ce_loss.item() * len(y)
                tr_cnt += len(y)
                if (
                    rank == 0
                    and a.epochs == 1
                    and (
                        i % (10 * a.batch_size) == 0
                        or i + a.batch_size >= len(rank_order)
                    )
                ):
                    print(
                        json.dumps(
                            {
                                "samples": (i + len(y)) * world_size,
                                "loss": loss.item(),
                                "norm": norm.item(),
                            }
                        ),
                        flush=True,
                    )
            if is_ddp:
                t_tr = torch.tensor([tr_sum, float(tr_cnt)], device=device)
                dist.all_reduce(t_tr, op=dist.ReduceOp.SUM)
                tr_loss = float(t_tr[0].item() / max(1.0, t_tr[1].item()))
            else:
                tr_loss = tr_sum / max(1, tr_cnt)

            if len(val_ids) > 0:
                eval_model = ema_model if ema_model is not None else raw_model
                eval_model.eval()
                val_rank_ids = val_ids[rank::world_size] if is_ddp else val_ids
                val_sum = 0.0
                val_cnt = 0
                val_min_lp = 0.0
                val_ent_t_sum = 0.0
                val_ent_c_sum = 0.0
                buy_slot_ok = 0
                buy_slot_tot = 0
                track_tids = (0, 1, 2, 4, 8, 9, 11)
                t_ok = [0] * len(track_tids)
                t_tot = [0] * len(track_tids)
                with torch.inference_mode():
                    for i in range(0, len(val_rank_ids), 256):
                        sl = val_rank_ids[i : i + 256]
                        x = unpack_tactical_binary_batch(frames[sl], device)
                        y = torch.as_tensor(labels[sl], device=device).long()
                        with torch.amp.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=use_bf16
                        ):
                            joint, kind, _, mask, groups = eval_model(x)
                            vloss = imitation_loss(
                                joint, y[:, 0], y[:, 2].bool(), kind, y[:, 3], groups
                            )
                            ht, hc = hierarchical_entropy(joint, kind, mask, groups)
                        val_sum += vloss.item() * len(sl)
                        val_ent_t_sum += ht.item() * len(sl)
                        val_ent_c_sum += hc.item() * len(sl)
                        val_cnt += len(sl)
                        batch_min = float(joint[mask].min().item())
                        if batch_min < val_min_lp:
                            val_min_lp = batch_min
                        true_t = groups.gather(1, y[:, :1])[:, 0]
                        pred_t = kind.argmax(1)
                        for idx_t, tid in enumerate(track_tids):
                            sel = true_t == tid
                            if sel.any():
                                t_ok[idx_t] += int((pred_t[sel] == tid).sum())
                                t_tot[idx_t] += int(sel.sum())
                        # Track conditional shop slot accuracy on multi-item buy states.
                        buy_mask = mask[:, :5]
                        multi_buy = (true_t == 0) & (buy_mask.sum(1) > 1)
                        if multi_buy.any():
                            pred_buy = joint[multi_buy, :5].argmax(1)
                            buy_slot_ok += int((pred_buy == y[multi_buy, 0]).sum())
                            buy_slot_tot += int(multi_buy.sum())
                if is_ddp:
                    stats_t = torch.tensor(
                        [
                            val_sum,
                            val_ent_t_sum,
                            val_ent_c_sum,
                            float(val_cnt),
                            float(buy_slot_ok),
                            float(buy_slot_tot),
                            *t_ok,
                            *t_tot,
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                    min_lp_t = torch.tensor([val_min_lp], dtype=torch.float64, device=device)
                    dist.all_reduce(min_lp_t, op=dist.ReduceOp.MIN)
                    val_min_lp = float(min_lp_t.item())
                    denom_v = max(1.0, stats_t[3].item())
                    val_loss = float(stats_t[0].item() / denom_v)
                    val_ent_t = float(stats_t[1].item() / denom_v)
                    val_ent_c = float(stats_t[2].item() / denom_v)
                    buy_slot_ok = int(stats_t[4].item())
                    buy_slot_tot = int(stats_t[5].item())
                    t_ok = [int(stats_t[6 + k].item()) for k in range(len(track_tids))]
                    t_tot = [
                        int(stats_t[6 + len(track_tids) + k].item())
                        for k in range(len(track_tids))
                    ]
                else:
                    denom_v = max(1, val_cnt)
                    val_loss = val_sum / denom_v
                    val_ent_t = val_ent_t_sum / denom_v
                    val_ent_c = val_ent_c_sum / denom_v
                if val_loss < best_val:
                    best_val = val_loss
                    best_epoch = ep
                    if rank == 0:
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in eval_model.state_dict().items()
                        }
                if rank == 0:
                    acc = {
                        k: round(t_ok[idx_t] / max(1, t_tot[idx_t]), 3)
                        for idx_t, k in enumerate(
                            ("buy", "ref", "upg", "sell", "dep", "mov", "rdy")
                        )
                    }
                    acc["buy_slot"] = round(buy_slot_ok / max(1, buy_slot_tot), 3)
                    head_norms = {
                        "norm": round(float(eval_model.norm.weight.detach().float().norm().item()), 2),
                        "buy": round(float(eval_model.single["buy"].weight.detach().float().norm().item()), 2),
                        "choice": round(float(eval_model.single["choice"].weight.detach().float().norm().item()), 2),
                    }
                    print(
                        json.dumps(
                            {
                                "epoch": ep,
                                "train_loss": round(tr_loss, 4),
                                "val_loss": round(val_loss, 4),
                                "min_logp": round(val_min_lp, 1),
                                "ent_type": round(val_ent_t, 4),
                                "ent_cond": round(val_ent_c, 4),
                                "head_norms": head_norms,
                                "best_epoch": best_epoch,
                                "acc": acc,
                            }
                        ),
                        flush=True,
                    )
            elif rank == 0 and a.epochs > 1:
                print(
                    json.dumps({"epoch": ep, "train_loss": round(tr_loss, 4)}),
                    flush=True,
                )

        if rank == 0:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.out.with_suffix(".tmp")
            torch.save(
                {
                    "model": (
                        best_state
                        if best_state is not None
                        else (ema_model if ema_model is not None else raw_model).state_dict()
                    ),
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
    finally:
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
