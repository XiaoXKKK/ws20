"""Read-only rollout summary and optional first-upgrade probe on A1 demonstration states."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def summarize(name, games):
    def stuck(g):
        return (
            g["band_id"] == "band_sarkazb"
            and g["final_shop_level"] == 1
            and any(g["actions"].get(str(i), 0) for i in range(5))
        )

    print(
        name, len(games),
        sum(g["band_id"] == "band_sarkazb" for g in games),
        sum(g["final_shop_level"] == 1 for g in games),
        sum(map(stuck, games)),
        f'{mean(g["rounds_passed"] for g in games):.3f}',
        sum(g["rounds_passed"] >= 13 for g in games),
        sum(g["boss_pool_progress"] > 0 for g in games),
        sum(g["assault_cleared"] for g in games),
        sum(g["timeouts"] > 0 for g in games),
    )


def probe(data, checkpoints, device):
    import numpy as np
    import torch
    from ash_core.tactical_schema import TACTICAL_DTYPE, unpack_tactical_binary_batch

    from ws20.model import Policy

    # Reconstruct A1's seed split. Read every eligible decision in those games,
    # including decisions omitted by the core-balanced sampler.
    index = (data / "training.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != "2df16af56f0210ef32a24b7ef916f5110e5830c8049e682a91d3f253b0728f09":
        raise ValueError("Expected the original A1 training index")
    meta = json.loads(index)
    seeds = np.unique([s for s, _ in meta["samples"]])
    val = set(np.random.default_rng(20261223).choice(seeds, 193, replace=False))
    frames, labels = [], []
    for name, digest in zip(
        ("data", "rare", "high"), [meta["manifest"], *meta["extra_manifests"]], strict=True
    ):
        folder = data / name
        manifest = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != digest:
            raise ValueError(f"Manifest mismatch in {folder}")
        for seed in json.loads(manifest)["seeds"]:
            if seed not in val:
                continue
            with np.load(folder / f"{seed}.npz", allow_pickle=False) as shard:
                x, y = shard["frames"], shard["labels"]
                obs = x.view(TACTICAL_DTYPE)[:, 0]
                keep = (obs["primary_mask"][:, 6] == 1) & (obs["global_vec"][:, 11] < 0.2)
                frames.append(x[keep])
                labels.append(y[keep, 0] == 6)
            val.remove(seed)
    if val:
        raise ValueError("Missing A1 validation shards")
    x, positive = np.concatenate(frames), np.concatenate(labels)
    device = torch.device(device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = Policy().to(device).eval()
    print("checkpoint weights teacher n greedy_upgrade mean_p_upgrade mean_p_buy")
    with torch.inference_mode():
        for path in checkpoints:
            state = torch.load(path, map_location="cpu", weights_only=True)
            for key in ("model", "ema_model"):
                if key not in state:
                    continue
                model.load_state_dict(state[key])
                probs = []
                for i in range(0, len(x), 64):
                    _, kind, _, legal, _ = model(unpack_tactical_binary_batch(x[i:i+64], device))
                    if not legal[:, 6].all():
                        raise ValueError("Upgrade unavailable in a probe state")
                    probs.append(kind.exp().cpu().numpy())
                pred = np.vstack(probs)
                for name, mask in (("upgrade", positive), ("other", ~positive)):
                    pr = pred[mask]
                    print(path.name, key, name, len(pr), (pr.argmax(1) == 2).sum(),
                          f"{pr[:, 2].mean():.6f}", f"{pr[:, 0].mean():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ppo", type=Path, help="directory of batch-*.json files")
    parser.add_argument("--a1-data", type=Path, help="original ws20-20261218 directory")
    parser.add_argument("--checkpoints", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if bool(args.a1_data) != bool(args.checkpoints):
        parser.error("--a1-data and --checkpoints must be supplied together")
    batches = sorted(args.ppo.glob("batch-*.json"))
    if not batches:
        parser.error("no batch files found")
    print("batch n goliath tier1 goliath_tier1_buy mean_rounds r14 boss_positive won timeout_games")
    all_games = []
    for i in range(0, len(batches), 10):
        chunk = batches[i:i+10]
        games = [g for p in chunk for g in json.loads(p.read_bytes())["games"]]
        summarize(f"{chunk[0].stem[6:]}-{chunk[-1].stem[6:]}", games)
        all_games.extend(games)
    summarize("total", all_games)
    for path in sorted(args.ppo.glob("dev-*.json")):
        summarize(path.stem, json.loads(path.read_bytes())["games"])
    if args.a1_data:
        probe(args.a1_data, args.checkpoints, args.device)


if __name__ == "__main__":
    main()
