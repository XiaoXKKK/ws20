"""Generate replayable public demonstrations, keeping interventions out of BC."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from ash_core.tactical_schema import TACTICAL_DTYPE
from ash_sim.ai_env import StrongholdEnv, encode_action
from ash_sim.referees import installed_protocol

from ws20.catalog import catalog_id
from ws20.train import fixed_band_action

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "alpha-ark/training/gym"))
from baseline import input_hashes, write
from evaluate import HERE as EVAL_HERE, AlphaWorker, boss_stats, record, replay


class CollectAlphaWorker(AlphaWorker):
    """Honor command_actions=False so observations match ws20's StrongholdEnv bit-for-bit."""

    def _ensure_started(self, *, continuing_match=False):
        if self._command_actions:
            return super()._ensure_started(continuing_match=continuing_match)
        if self._proc is not None or continuing_match:
            if self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("AlphaArk worker exited during collection")
            return self._proc
        env = os.environ.copy()
        for key in ("NODE_OPTIONS", "OPEN32_EVENTS", "ASH_MATCH_LIBRARY", "ASH_WORK_REPORT", "ASH_EXPECTED_PIN"):
            env.pop(key, None)
        env.update(
            ASH_GAME_VERSION=self._game_version,
            ASH_AI_RUNTIME=self._runtime,
            ASH_PROTOCOL_ROOT=str(installed_protocol(self._solo_twenty).resolve()),
            ASH_EXACT_FIELD_THREADS="0",
        )
        modules = [EVAL_HERE / "loader.mjs", self._script.with_name("ai_runtime.mjs")]
        self._proc = subprocess.Popen(
            [self._node_bin, *("--import=" + path.as_uri() for path in modules), str(self._script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
        self.runtime_info = self._read_header(self._proc)
        if self.runtime_info.get("profile") != self._runtime:
            raise RuntimeError("Unexpected Gym runtime")
        return self._proc

VERSION = ROOT / "sp/data/versions/act3autochess-v3_1_1"
CORES = sorted(
    k
    for k, b in json.loads((VERSION / "bonds.json").read_text("utf8")).items()
    if b["isCore"]
)


def episode(
    game,
    seed,
    guided,
    verify,
    focus=(),
    high_tier=False,
    fixed_band_id=0,
    command_actions=True,
):
    rng = random.Random(seed)
    cores = rng.sample(CORES, len(CORES)) if guided else []
    obs, info = game.reset(seed=seed)
    if info["mode_id"] != "mode_single_20" or info["seed"] != seed:
        raise ValueError(info)
    query = game._game._backend.rpc_raw
    history, frames, labels = [], [], []
    digest = hashlib.sha256()
    record(digest, obs, info, 0)
    target = None
    for _ in range(4096):
        # Only the Gym observation enters training. No teacher plans, internal IDs or scores.
        frame = game.unwrapped._frame.copy()
        if (
            frame.nbytes != TACTICAL_DTYPE.itemsize
            or not np.isfinite(frame.view(TACTICAL_DTYPE)["global_vec"]).all()
        ):
            raise ValueError("invalid observation")
        legal = np.flatnonzero(obs["action_mask"])
        forced_band = fixed_band_action(frame, fixed_band_id) if fixed_band_id else None
        if forced_band is not None:
            action = forced_band
            d = {"label": "band", "r": info["round"], "intervention": True}
        else:
            d = query(
                {
                    "cmd": "alpha_propose",
                    "cores": cores,
                    "focus": focus,
                    "highTier": high_tier,
                }
            )
            if cores:
                target = d["target"]
                cores = [target]
            action = encode_action(*d["tuple"])
            if d["label"] == "band" and guided:
                action = int(rng.choice(legal))
                d["intervention"] = True
        if not obs["action_mask"][action]:
            raise ValueError(d)
        obs, reward, done, truncated, info = game.step(action)
        if not info["exec_ok"] or truncated:
            raise RuntimeError(info)
        record(digest, obs, info, reward)
        timeout = info["prep_timed_out"]
        learn = (
            len(legal) > 1
            and not d.get("intervention")
            and not timeout
            and not d.get("unfinished")
            and not d.get("fallback")
            and d["label"] not in {"commandChoice", "band"}
        )
        history.append(
            {
                "action": action,
                "label": d["label"],
                "r": d["r"],
                "timeout": timeout,
                "changed": bool(d.get("intervention")),
                "learn": learn,
            }
        )
        if learn:
            frames.append(frame)
            labels.append((action, d["r"], d["label"] == "field"))
        if done:
            break
    else:
        raise RuntimeError("decision limit")
    if not frames:
        raise RuntimeError("empty game")
    rounds = query({"cmd": "alpha_rounds"})["rounds"]
    if verify:
        if command_actions:
            replay("solo", seed, history, digest.hexdigest())
        else:
            with StrongholdEnv("solo", field_threads=0, command_actions=False) as check:
                trace = hashlib.sha256()
                c_obs, c_info = check.reset(seed=seed)
                record(trace, c_obs, c_info, 0)
                for step_i, dec in enumerate(history, 1):
                    act = dec["action"]
                    if not c_obs["action_mask"][act]:
                        raise RuntimeError(f"Replay rejected step {step_i}")
                    c_obs, c_rew, c_done, c_trunc, c_info = check.step(act)
                    if c_trunc or not c_info["exec_ok"] or c_done != (step_i == len(history)):
                        raise RuntimeError(f"Replay diverged at step {step_i}")
                    record(trace, c_obs, c_info, c_rew)
                if trace.hexdigest() != digest.hexdigest():
                    raise RuntimeError("Replay observations, rewards or match details diverged")
    meta = {
        "seed": seed,
        "guided": bool(guided),
        "target": target,
        "history": history,
        "rounds": rounds,
        "stats": boss_stats(info),
        "trace": digest.hexdigest(),
        "replay": verify,
        "samples": len(frames),
    }
    return meta, np.stack(frames), np.asarray(labels, dtype=np.int32)


def batch(out, tasks, fixed_band_id=0, command_actions=True):
    with StrongholdEnv("solo", field_threads=0, command_actions=command_actions) as game:
        game._game._backend = CollectAlphaWorker(runtime="fast", command_actions=command_actions)
        for seed, guided, verify, focus, high_tier in tasks:
            try:
                meta, frames, labels = episode(
                    game,
                    seed,
                    guided,
                    verify,
                    focus,
                    high_tier,
                    fixed_band_id=fixed_band_id,
                    command_actions=command_actions,
                )
                tmp = out / f"{seed}.tmp.npz"
                np.savez_compressed(tmp, frames=frames, labels=labels)
                tmp.replace(out / f"{seed}.npz")
                write(out / f"{seed}.json", meta)
            except Exception:  # noqa: BLE001 - isolate failures, report missing seeds at the end
                (out / f"{seed}.error").write_text(
                    traceback.format_exc(), encoding="utf8"
                )
                print(f"Failed seed {seed}", flush=True)
                game.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=5000)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument(
        "--verify", type=int, default=10, help="independently replay first N"
    )
    p.add_argument(
        "--focus-from", type=Path, help="supplement scarce operators in a prior index"
    )
    p.add_argument(
        "--high-tier",
        action="store_true",
        help="prioritize shop upgrades for tier 6 coverage",
    )
    p.add_argument(
        "--fixed-band",
        default="",
        help="force a single band during BAND_DRAFT (e.g. band_transfer)",
    )
    p.add_argument(
        "--no-command",
        action="store_true",
        help="disable active band command actions (matches ws20 RL env)",
    )
    p.add_argument(
        "--guided-frac",
        type=float,
        default=-1.0,
        help="fraction of core-guided games in [0, 1]; default -1 keeps legacy 0.9",
    )
    a = p.parse_args()
    if a.high_tier and not a.focus_from:
        p.error("--high-tier requires --focus-from")
    if not 0 < a.count <= 100_000_000 or a.workers < 1 or a.verify < 0:
        p.error("invalid count, workers or verify")
    if a.guided_frac != -1.0 and not (0.0 <= a.guided_frac <= 1.0):
        p.error("--guided-frac must be in [0, 1]")
    fixed_band_id = 0
    if a.fixed_band:
        fixed_band_id = catalog_id("band", a.fixed_band)
        if fixed_band_id < 2:
            p.error(f"unknown band id: {a.fixed_band}")
    command_actions = not a.no_command
    a.out.mkdir(exist_ok=True, parents=True)
    # Disjoint from B0 (100M..200M), PPO (300M..400M) and development (400M..500M).
    focus = []
    if a.focus_from:
        from ws20.balance import catalog

        prior = json.loads(a.focus_from.read_text("utf8"))["report"]
        names = catalog()
        scarce = sorted(
            set(names.values()), key=lambda k: (prior["raw_operators"].get(k, 0), k)
        )
        focus = sorted(
            k for k, v in names.items() if k.endswith("_a") and v in scarce[:32]
        )
        if a.high_tier:
            chess = json.loads((VERSION / "chess.json").read_text("utf8"))
            focus = [k for k in focus if chess[k]["tier"] == 6]
        if not focus:
            p.error("no matching operators to focus on")
    low = 600_000_000 if a.high_tier else 500_000_000 if focus else 200_000_000
    seeds = random.Random(a.seed).sample(range(low, low + 100_000_000), a.count)
    hashes = input_hashes()
    hashes["ws20/collect.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = {
        "seed": a.seed,
        "seeds": seeds,
        "verify": a.verify,
        "cores": CORES,
        "focus": focus,
        "high_tier": a.high_tier,
        "fixed_band": a.fixed_band,
        "command_actions": command_actions,
        "guided_frac": a.guided_frac,
        "sha256": hashes,
        "node": subprocess.check_output(["node", "-v"], text=True).strip(),
        "python": sys.version,
        "numpy": np.__version__,
        "session": os.getenv("WS20_SESSION"),
    }
    path = a.out / "manifest.json"
    if path.exists():
        prior = json.loads(path.read_text("utf8"))
        prior["session"] = manifest["session"]
        if prior != manifest:
            raise RuntimeError(
                "Collection inputs changed. Choose a fresh output directory."
            )
    elif any(a.out.iterdir()):
        raise RuntimeError("Expected a fresh output directory")
    else:
        write(path, manifest)

    def complete(s):
        return all((a.out / f"{s}.{ext}").is_file() for ext in ("npz", "json"))

    def is_guided(i):
        if focus:
            return False
        if a.guided_frac >= 0.0:
            return int((i + 1) * a.guided_frac + 1e-12) > int(i * a.guided_frac + 1e-12)
        return i % 10 != 0

    tasks = [
        (s, is_guided(i), i < a.verify, focus, a.high_tier)
        for i, s in enumerate(seeds)
        if not complete(s)
    ]
    print(
        f"{len(tasks)} pending, {a.workers} workers, seed {a.seed}, "
        f"fixed_band={a.fixed_band or 'none'}, command_actions={command_actions}, "
        f"guided={sum(1 for t in tasks if t[1])}/{len(tasks)}",
        flush=True,
    )
    if tasks:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as pool:
            jobs = [
                pool.submit(
                    batch,
                    a.out,
                    tasks[i :: a.workers],
                    fixed_band_id,
                    command_actions,
                )
                for i in range(min(a.workers, len(tasks)))
            ]
            for job in as_completed(jobs):
                job.result()
    missing = [s for s in seeds if not complete(s)]
    if missing:
        raise RuntimeError(f"{len(missing)} missing, inspect errors: {missing[:20]}")
    print(f"Complete: {len(seeds)} games", flush=True)


if __name__ == "__main__":
    main()
