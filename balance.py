"""Build a round-balanced, softly debiased BC index covering R1-R15."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text("utf8"))


def catalog():
    chess = read(ROOT / "sp/data/versions/act3autochess-v3_1_1/chess.json")
    diy = read(ROOT / "loadouts/mumu-v3_1_1/diy.json")
    return {
        k: diy.get(x["baseId"], {}).get("charId") or x.get("charId") or x["baseId"]
        for k, x in chess.items()
        if x["baseId"] in diy or (x.get("visible") and not x.get("isDiy"))
    }


def classify(row, cores, names):
    active = {k: v for k, v in row["active"].items() if k in cores}
    # Ties use a stable ordering, independent of the requested teacher target.
    main = min(active, key=lambda b: (-active[b], b), default="none")
    units = tuple(sorted({names[p["id"]] for p in row["board"] if p["id"] in names}))
    return main, active.get(main, 0), units


@dataclass
class Board:
    seed: int
    round: int
    core: str
    layers: int
    units: tuple
    steps: list
    econ_steps: tuple = ()


def boards(data, seeds, cores, names):
    counts = Counter()
    rows = []
    for seed in seeds:
        game = read(data / f"{seed}.json")
        if game["seed"] != seed or not (data / f"{seed}.npz").is_file():
            raise ValueError(f"missing shard or wrong seed: {seed}")
        counts["games"] += 1
        counts["verified"] += game["replay"]
        counts["guided"] += game["target"] is not None
        counts["assault"] += game["stats"]["assault_cleared"]
        counts["hidden"] += game["stats"]["hidden_cleared"]
        by_round = defaultdict(list)
        by_round_meta = defaultdict(list)
        ix = 0
        for d in game["history"]:
            counts["actions"] += 1
            counts["interventions"] += d["changed"]
            if d["learn"]:
                if (
                    d["changed"]
                    or d["timeout"]
                    or d["label"] in ("band", "commandChoice")
                ):
                    raise ValueError("unsafe imitation label")
                by_round[d["r"]].append(ix)
                by_round_meta[d["r"]].append((ix, d["label"], d["action"]))
                ix += 1
        if ix != game["samples"]:
            raise ValueError("inconsistent sample index")
        counts["eligible"] += ix
        # Keep all games on disk. Use successful runs for the warm start.
        if not game["stats"]["assault_cleared"]:
            continue
        counts["winning_steps"] += ix
        for row in game["rounds"]:
            r_no = row["round"]
            steps = by_round.pop(r_no, [])
            meta_r = by_round_meta.pop(r_no, [])
            if steps:
                econ = []
                seen_e = set()
                for pos, (step_ix, lbl, act) in enumerate(meta_r):
                    if lbl == "level" or act == 6:
                        # Include preceding negative (if any), the upgrade itself, and
                        # up to 2 immediate post-upgrade follow-up decisions.
                        lo = max(0, pos - 1)
                        hi = min(len(meta_r), pos + 3)
                        for k in range(lo, hi):
                            s_ix = meta_r[k][0]
                            if s_ix not in seen_e:
                                seen_e.add(s_ix)
                                econ.append(s_ix)
                rows.append(
                    Board(
                        seed,
                        r_no,
                        *classify(row, cores, names),
                        steps,
                        tuple(econ),
                    )
                )
        counts["no_board"] += sum(map(len, by_round.values()))
    return rows, counts


def _waterfill_quotas(capacities: dict[int, int], total: int) -> dict[int, int]:
    """Allocate `total` evenly across keys, spilling excess from scarce keys."""
    quotas = {k: 0 for k in capacities}
    rem = min(total, sum(capacities.values()))
    active = [k for k in sorted(capacities) if capacities[k] > 0]
    while rem > 0 and active:
        share = max(1, rem // len(active))
        next_active = []
        for k in active:
            if rem <= 0:
                break
            room = capacities[k] - quotas[k]
            take = min(room, share, rem)
            quotas[k] += take
            rem -= take
            if quotas[k] < capacities[k]:
                next_active.append(k)
        active = next_active
    return quotas


def select(rows, budget, rng, per_round=6, econ_frac=0.15):
    """Round-balanced sampling with non-bottlenecked econ reservation and soft diversity.

    Distributes `budget` evenly across all present rounds (R1..R15) so early-game
    economy and late-game R14/R15 boss rounds are equally represented, without letting
    a single rare core bond truncate total dataset size or strangle econ transitions.
    """
    raw, selected, raw_ops, ops, by_round_sel = (Counter() for _ in range(5))
    by_round = defaultdict(list)
    for row in rows:
        by_round[row.round].append(row)
        raw[row.core] += len(row.steps)
        for name in row.units:
            raw_ops[name] += len(row.steps)

    # Cap each game-round board to at most `per_round` regular steps (plus any econ steps)
    # so samples spread broadly across distinct games rather than over-sampling long rounds.
    round_caps = {}
    for r_no, r_rows in by_round.items():
        cap = 0
        for row in r_rows:
            econ_set = set(getattr(row, "econ_steps", ()))
            non_econ = len(row.steps) - len(econ_set)
            cap += len(econ_set) + min(non_econ, per_round)
        round_caps[r_no] = cap

    round_quotas = _waterfill_quotas(round_caps, budget)
    target_total = sum(round_quotas.values())
    exposure_target = max(1, target_total // 256)

    # Allocate econ_frac proportionally across rounds that actually contain upgrades,
    # capping each round's econ share at 45% so every round keeps ample non-upgrade negatives.
    econ_quotas = {r_no: 0 for r_no in by_round}
    if econ_frac > 0 and target_total > 0:
        econ_avail = {}
        for r_no, r_rows in by_round.items():
            tot_e = sum(len(getattr(row, "econ_steps", ())) for row in r_rows)
            econ_avail[r_no] = min(tot_e, int(round_quotas[r_no] * 0.45))
        econ_total_avail = sum(econ_avail.values())
        econ_target = min(int(round(target_total * econ_frac)), econ_total_avail)
        if econ_target > 0 and econ_total_avail > 0:
            rem_e = econ_target
            for r_no in sorted(econ_avail):
                share = int(econ_target * econ_avail[r_no] / econ_total_avail)
                take = min(econ_avail[r_no], share, rem_e)
                econ_quotas[r_no] = take
                rem_e -= take
            # Distribute rounding remainder across rounds with room.
            if rem_e > 0:
                room_rounds = [r for r in sorted(econ_avail) if econ_quotas[r] < econ_avail[r]]
                idx = 0
                while rem_e > 0 and room_rounds:
                    r_no = room_rounds[idx % len(room_rounds)]
                    if econ_quotas[r_no] < econ_avail[r_no]:
                        econ_quotas[r_no] += 1
                        rem_e -= 1
                    else:
                        room_rounds.remove(r_no)
                        continue
                    idx += 1

    chosen_set = set()
    result = []
    econ_selected = 0

    for r_no in sorted(by_round):
        r_quota = round_quotas[r_no]
        if r_quota <= 0:
            continue
        r_rows = by_round[r_no]

        # Stage 1: Econ-transition reservation within round r_no (soft core water-fill).
        e_quota = econ_quotas[r_no]
        if e_quota > 0:
            ep_by_core = defaultdict(list)
            for row in r_rows:
                for step in getattr(row, "econ_steps", ()):
                    ep_by_core[row.core].append((row, step))
            for ep in ep_by_core.values():
                rng.shuffle(ep)
            taken_e = 0
            while taken_e < e_quota:
                active_cores = [k for k, v in ep_by_core.items() if v]
                if not active_cores:
                    break
                rng.shuffle(active_cores)
                for core in active_cores:
                    if taken_e >= e_quota:
                        break
                    pool = ep_by_core[core]
                    while pool:
                        row, step = pool.pop()
                        pair = (row.seed, step)
                        if pair not in chosen_set:
                            chosen_set.add(pair)
                            ops.update(row.units)
                            selected[core] += 1
                            by_round_sel[r_no] += 1
                            econ_selected += 1
                            taken_e += 1
                            result.append(pair)
                            break

        # Stage 2: Fill remaining quota of round r_no randomly with soft core & operator diversity.
        rem_r = r_quota - by_round_sel[r_no]
        if rem_r <= 0:
            continue
        pools = defaultdict(list)
        for row in r_rows:
            econ_tuple = getattr(row, "econ_steps", ())
            econ_set = set(econ_tuple)
            non_econ = [
                s
                for s in row.steps
                if s not in econ_set and (row.seed, s) not in chosen_set
            ]
            unpicked_econ = [
                s for s in econ_tuple if (row.seed, s) not in chosen_set
            ]
            row_steps = (
                rng.sample(non_econ, min(len(non_econ), per_round)) + unpicked_econ
            )
            for step in row_steps:
                pools[row.core].append((row, step))
        priority = {}
        for core, pool in pools.items():
            rng.shuffle(pool)
            first = {}
            for i, (row, _) in enumerate(pool):
                for u in row.units:
                    first.setdefault(u, i)
            priority[core] = sorted(first.items(), key=lambda x: -raw_ops[x[0]])

        taken_r = 0
        while taken_r < rem_r:
            active_cores = [k for k, v in pools.items() if v]
            if not active_cores:
                break
            rng.shuffle(active_cores)
            for core in active_cores:
                if taken_r >= rem_r:
                    break
                pool = pools[core]
                if not pool:
                    continue

                def cost(i, pool=pool):
                    units = pool[i][0].units
                    counts = [ops[u] for u in units]
                    return (
                        min(exposure_target, min(counts, default=exposure_target)),
                        sum(counts) / len(counts) if counts else float("inf"),
                    )

                pending = priority[core]
                while pending and ops[pending[-1][0]]:
                    pending.pop()
                if pending:
                    _, best = pending.pop()
                else:
                    best = min(
                        rng.sample(range(len(pool)), min(32, len(pool))), key=cost
                    )
                if pending:
                    pending[:] = [
                        (u, best if pos == len(pool) - 1 else pos)
                        for u, pos in pending
                    ]
                pool[best], pool[-1] = pool[-1], pool[best]
                row, step = pool.pop()
                pair = (row.seed, step)
                if pair in chosen_set:
                    continue
                chosen_set.add(pair)
                ops.update(row.units)
                selected[core] += 1
                by_round_sel[r_no] += 1
                taken_r += 1
                result.append(pair)

    rng.shuffle(result)

    def top10(counts):
        return sum(v for _, v in counts.most_common(10)) / max(1, sum(counts.values()))

    return result, {
        "raw": raw,
        "selected": selected,
        "by_round": {str(k): by_round_sel[k] for k in sorted(by_round_sel)},
        "econ_selected": econ_selected,
        "raw_operators": raw_ops,
        "operators": ops,
        "exposure_target": exposure_target,
        "top10_before": top10(raw_ops),
        "top10_after": top10(ops),
    }


def build(data, budget, seed, games=None, extra=None, per_round=6, econ_frac=0.15):
    manifest = read(data / "manifest.json")
    seeds = manifest["seeds"][:games]
    if len(set(seeds)) != len(seeds) or (games and len(seeds) != games):
        raise ValueError("invalid seed list")
    names = catalog()
    rows, counts = boards(data, seeds, manifest["cores"], names)
    extra_manifests = []
    seen = set(manifest["seeds"])
    if len(seen) != len(manifest["seeds"]):
        raise ValueError("duplicate seed in primary manifest")
    for directory in extra or ():
        second = read(directory / "manifest.json")
        other = second["seeds"]
        if (
            not second.get("focus")
            or seen.intersection(other)
            or len(set(other)) != len(other)
            or second["cores"] != manifest["cores"]
        ):
            raise ValueError("invalid supplementary manifest")
        seen.update(other)
        # Supplemental collection may change only the teacher adapter and driver.
        allowed = {
            "alpha-ark/training/gym/loader.mjs",
            "alpha-ark/training/gym/policy.mjs",
            "ws20/collect.py",
        }
        for k in (manifest["sha256"].keys() | second["sha256"].keys()) - allowed:
            if second["sha256"].get(k) != manifest["sha256"].get(k):
                raise ValueError(f"mixed simulation inputs: {k}")
        more, additional = boards(directory, other, manifest["cores"], names)
        rows.extend(more)
        counts.update(additional)
        counts["supplemental"] += len(other)
        extra_manifests.append(
            hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
        )
    result, report = select(
        rows, budget, random.Random(seed), per_round=per_round, econ_frac=econ_frac
    )
    report["counts"] = counts
    report["missing_cores"] = sorted(set(manifest["cores"]) - report["selected"].keys())
    report["missing_operators"] = sorted(
        set(names.values()) - report["operators"].keys()
    )
    report["round14"] = Counter(r.core for r in rows if r.round == 14)
    report["round15"] = Counter(r.core for r in rows if r.round == 15)
    return {
        "seed": seed,
        "report": report,
        "samples": result,
        "extra_manifests": extra_manifests,
        "manifest": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--games", type=int)
    p.add_argument(
        "--extra", type=Path, nargs="+", help="disjoint operator-focused collections"
    )
    p.add_argument("--budget", type=int, default=65536)
    p.add_argument("--per-round", type=int, default=6)
    p.add_argument("--econ-frac", type=float, default=0.15)
    a = p.parse_args()
    if (
        a.budget < 1
        or a.per_round < 1
        or not (0.0 <= a.econ_frac <= 0.5)
        or (a.games is not None and a.games < 1)
    ):
        p.error("expected positive budget, per-round, valid econ-frac and game count")
    payload = build(
        a.data, a.budget, a.seed, a.games, a.extra, a.per_round, a.econ_frac
    )
    if not payload["samples"]:
        raise ValueError("no training data")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
    tmp.replace(a.out)
    print(
        json.dumps({k: v for k, v in payload["report"].items() if "operators" not in k})
    )
    print(
        "operators",
        len(payload["report"]["operators"]),
        "samples",
        len(payload["samples"]),
    )


if __name__ == "__main__":
    main()
