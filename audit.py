"""Check complete data shards against Gym action masks and the acquisition log."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ash_core.tactical_schema import TACTICAL_DTYPE, TACTICAL_F32_COUNT
from ash_sim.ai_env import decode_action


def inspect(path):
    meta = json.loads(path.read_text("utf8"))
    if int(path.stem) != meta["seed"]:
        raise ValueError(f"unexpected seed in {path}")
    expected = [
        (d["action"], d["r"], d["label"] == "field")
        for d in meta["history"]
        if d["learn"]
    ]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        raw, y = data["frames"], data["labels"]
    if (
        raw.dtype != np.uint8
        or raw.shape != (len(expected), TACTICAL_DTYPE.itemsize)
        or not np.array_equal(y, expected)
        or meta["samples"] != len(y)
    ):
        raise ValueError(f"label or frame mismatch at {path}")
    if not np.isfinite(raw[:, : 4 * TACTICAL_F32_COUNT].copy().view("<f4")).all():
        raise ValueError(f"non-finite feature at {path}")
    x = raw.view(TACTICAL_DTYPE).reshape(-1)
    i = np.arange(len(y))
    p, t, _ = np.asarray([decode_action(int(a)) for a in y[:, 0]]).T
    equip = (p >= 32) & (p < 37)
    place = (p >= 37) & (p < 55)
    if (
        not x["primary_mask"][i, p].all()
        or (p == 31).any()
        or not x["place_tile_mask"][i[place], p[place] - 37, t[place]].all()
        or not x["equip_target_mask"][i[equip], p[equip] - 32, t[equip]].all()
    ):
        raise ValueError(f"invalid recorded action at {path}")
    return Counter(
        games=1,
        actions=len(meta["history"]),
        labels=len(y),
        replay=meta["replay"],
        cleared=meta["stats"]["assault_cleared"],
        hidden=meta["stats"]["hidden_cleared"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    manifest = json.loads((a.data / "manifest.json").read_text("utf8"))
    seeds = manifest["seeds"]
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate seeds")
    paths = [a.data / f"{s}.json" for s in seeds]
    total = Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, stat in enumerate(pool.map(inspect, paths, chunksize=8)):
            if i < manifest["verify"] and not stat["replay"]:
                raise ValueError(f"unverified game {seeds[i]}")
            total.update(stat)
    print(json.dumps(total))


if __name__ == "__main__":
    main()
