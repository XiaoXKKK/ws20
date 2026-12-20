"""Read-only comparison of matching WS20 training and development batches."""

import argparse
import json
from pathlib import Path
from statistics import mean

import yaml


def metrics(games):
    def count(key):
        # Older runs may not have logged the hidden round.
        return sum(g[key] for g in games) if all(g.get(key) is not None for g in games) else "-"

    return (
        len(games),
        sum(g["rounds_passed"] >= 13 for g in games),
        sum(g["assault_cleared"] for g in games),
        count("hidden_reached"),
        count("hidden_cleared"),
        sum(g["timeouts"] > 0 for g in games),
        sum(g["shop_levels"].get("5") == 1 for g in games),
        sum(g["shop_levels"].get("8", 0) >= 4 for g in games),
        mean(sum(n for k, n in g["actions"].items() if 37 <= int(k) <= 62) for g in games),
    )


def compare(runs, prefix, window, online=False):
    files = {r: {p.name for p in r.glob(f"{prefix}-*.json")} for r in runs}
    common = sorted(set.intersection(*files.values()))[-window:]
    if not common:
        print(f"暂无共同的 {prefix} 批次")
        return
    key = "online_games" if online else "games"
    seeds, origins, networks = {}, set(), set()
    rows = []
    for run in runs:
        games = []
        for name in common:
            data = json.loads((run / name).read_text(encoding="utf8"))
            if prefix == "dev":
                networks.add("online" if online or not data["use_ema"] else "EMA")
            else:
                networks.add("训练采样")
                origins.add(data["origin"])
            batch = data[key]
            current = [g["seed"] for g in batch]
            if current != seeds.setdefault(name, current):
                raise ValueError(f"{run / name} 逐局种子与其他组不一致")
            games.extend(batch)
        rows.append((run.name, *metrics(games)))
    if len(networks) != 1 or len(origins) > 1:
        raise ValueError("权重类型或初始化不同，请分开比较")
    print(f"\n{networks.pop()}  {common[0]} … {common[-1]}")
    print("组别       局数  到R14  过R14  到R15  过R15  超时局   R5一级  R8≥四级  场均调阵")
    for group, n, r14, wins, r15, hidden, timeout, low, high, edits in rows:
        print(f"{group:<8} {n:>5} {r14:>6} {wins:>6} {r15:>6} {hidden:>6} "
              f"{timeout:>6} {low:>7} {high:>8} {edits:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of the experiment directories")
    parser.add_argument("--window", type=int, default=10, help="latest shared training batches")
    parser.add_argument("--online", action="store_true", help="show online development games")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    runs = sorted(p.parent for p in args.root.glob("*/config.yaml"))
    if not runs:
        parser.error("no experiment directories with config.yaml")
    configs = {r: yaml.safe_load((r / "config.yaml").read_text(encoding="utf8")) for r in runs}
    differing = sorted(k for k in set.union(*(set(c) for c in configs.values()))
                       if len({c.get(k) for c in configs.values()}) > 1)
    for run, config in configs.items():
        progress = len(list(run.glob("batch-*.json")))
        diff = " ".join(f"{k}={config.get(k)}" for k in differing)
        print(f"{run.name}  {progress}/{config['schedule_batches']}  {diff}")
    compare(runs, "batch", args.window)
    compare(runs, "dev", 1, args.online)


if __name__ == "__main__":
    main()
