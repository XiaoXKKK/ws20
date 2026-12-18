"""Teacher-free on-policy PPO, with a separate deterministic development stream."""

import argparse
import copy
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from ash_core.tactical_schema import TACTICAL_DTYPE, unpack_tactical_binary_batch
from ash_sim.ai_env import StrongholdEnv, decode_action, encode_action
from torch.nn import functional as F

from ws20.catalog import catalog_id
from ws20.model import Policy, hierarchical_entropy
from ws20.tracker import PrepTracker


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "ws20/catalog.py",
        root / "ws20/model.py",
        root / "ws20/tracker.py",
        root / "tools/stronghold-gym/action-ms.json",
        root / "loadouts/mumu-v3_1_1/loadout.json",
        root / "loadouts/mumu-v3_1_1/diy.json",
    ]
    for mod in ("ash_core", "ash_sim"):
        files.extend(
            sorted(
                p
                for p in (root / "gym/src" / mod).rglob("*")
                if p.suffix in (".py", ".json", ".mjs")
            )
        )
    # SP is validated separately by the worker against protocol_pin.mjs.
    return hashlib.sha256(
        b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)
    ).hexdigest()


ASSAULT_ROUND = 14
HIDDEN_ROUND = 15
MAX_ROUND = HIDDEN_ROUND
ROUND_SQ_SUM = sum(r * r for r in range(1, ASSAULT_ROUND + 1))


def board_quality(frame):
    """Route-2 deployed quality in [0, 1]: 40% board fill + 60% Top-3 carry quality.

    Rewards filling all deploy slots while evaluating carry tier/golden only on the
    top-3 deployed chess units, leaving remaining slots penalty-free for low-tier
    synergy, support, or bond-stacking operators.
    """
    obs = frame.view(TACTICAL_DTYPE)[0]
    board = obs["unit_tokens"][10:18]
    # col 2: on board; col 4: 1.0 chess, 0.5 token, 0.0 empty; col 5: tier/6; col 6: golden.
    chess = (board[:, 2] > 0.5) & (board[:, 4] > 0.75)
    if not chess.any():
        return 0.0
    cap_raw = float(obs["global_vec"][20]) * 8.0
    deploy_cap = max(1.0, round(cap_raw)) if cap_raw > 0.5 else 8.0
    fill_score = min(1.0, float(chess.sum()) / deploy_cap)
    tier = np.clip(np.rint(board[chess, 5] * 6.0), 1.0, 6.0)
    golden = (board[chess, 6] > 0.5).astype(np.float32)
    scores = np.sort(tier * (1.0 + 0.5 * golden))[::-1]
    top3_score = float(np.clip(scores[:3].sum() / 22.5, 0.0, 1.0))
    return float(0.40 * fill_score + 0.60 * top3_score)


def active_bond_layers(frame):
    """Sum of layers across currently activated bonds from public bond_tokens."""
    obs = frame.view(TACTICAL_DTYPE)[0]
    active = (obs["bond_mask"] > 0) & (obs["bond_tokens"][:, 10] > 0.5)
    if not active.any():
        return 0.0
    return float((obs["bond_tokens"][active, 3] * 60.0).sum())


def round_potential(frame, board_coef=0.12, layer_coef=0.08):
    """Bounded combat-state potential Phi(s) for round-boundary PBRS."""
    bq = board_quality(frame)
    layers = active_bond_layers(frame)
    ls = float(np.clip(np.log1p(max(0.0, layers)) / np.log1p(400.0), 0.0, 1.0))
    return float(board_coef * bq + layer_coef * ls)


def assault_boss_progress(stats):
    """R14 assault boss progress in [0, 1], isolated from R15 hidden boss pool."""
    fights = stats.get("boss_fights")
    if isinstance(fights, dict):
        assault = fights.get("assault")
        if isinstance(assault, dict) and assault.get("progress") is not None:
            return float(np.clip(assault["progress"], 0.0, 1.0))
    return float(np.clip(stats.get("boss_pool_progress", 0.0), 0.0, 1.0))


def hidden_boss_progress(stats):
    """R15 hidden boss progress in [0, 1], strictly isolated from R14 assault pool."""
    fights = stats.get("boss_fights")
    if isinstance(fights, dict):
        hidden = fights.get("hidden")
        if isinstance(hidden, dict) and hidden.get("progress") is not None:
            return float(np.clip(hidden["progress"], 0.0, 1.0))
    if stats.get("hidden_cleared"):
        return 1.0
    return 0.0


def hidden_speed_bonus(stats, speed_weight=0.5, ref_s=120.0):
    """Bounded [0, speed_weight] bonus rewarding faster R15 hidden boss kills."""
    if not stats.get("hidden_cleared") or speed_weight <= 0 or ref_s <= 0:
        return 0.0
    kill_s = stats.get("hidden_kill_s")
    if kill_s is None or not np.isfinite(float(kill_s)):
        return 0.0
    return float(speed_weight * np.clip(1.0 - float(kill_s) / float(ref_s), 0.0, 1.0))


def round_clear_reward(round_no, kill_ratio=1.0, round_clear_total=0.5):
    """Convex late-weighted round clear reward gated by combat kill_ratio."""
    if not (1 <= round_no <= ASSAULT_ROUND) or round_clear_total <= 0:
        return 0.0
    weight = round_clear_total * (round_no * round_no) / ROUND_SQ_SUM
    kr = float(np.clip(kill_ratio, 0.0, 1.0))
    return float(weight * (0.15 + 0.85 * kr * kr))


def fixed_band_action(frame, band_id):
    """Return the legal PICK_OPTION action for exact `band_id` during BAND_DRAFT, else None."""
    if not band_id:
        return None
    obs = frame.view(TACTICAL_DTYPE)[0]
    if obs["global_vec"][4] <= 0.5:
        return None
    ids = obs["choice_ids"]
    mask = obs["primary_mask"]
    for i in range(64):
        if mask[64 + i] and int(ids[i]) == band_id:
            return encode_action(64 + i)
    raise RuntimeError(f"Fixed band id {band_id} unavailable in BAND_DRAFT")


def load_handoff_pool(data_dirs, handoff_round, workers=16):
    """Load no-command winning demonstrations for endgame curriculum handoff at `handoff_round`."""
    tasks = []
    for folder in data_dirs:
        manifest = json.loads((folder / "manifest.json").read_text("utf8"))
        for seed in manifest["seeds"]:
            path = folder / f"{seed}.json"
            if path.is_file():
                tasks.append((int(seed), path))

    def _read_one(pair):
        seed, path = pair
        meta = json.loads(path.read_text("utf8"))
        if not meta.get("stats", {}).get("assault_cleared"):
            return None
        hist = meta.get("history") or []
        if any(
            d.get("label") in ("command", "commandChoice")
            or int(d.get("action", -1)) == 31
            for d in hist
        ):
            return None
        prefix = [int(d["action"]) for d in hist if int(d["r"]) < handoff_round]
        if prefix and any(int(d["r"]) >= handoff_round for d in hist):
            return (seed, prefix)
        return None

    if workers > 1 and len(tasks) > 32:
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            return [r for r in pool.map(_read_one, tasks) if r is not None]
    return [r for t in tasks if (r := _read_one(t)) is not None]


def remaining(round_no, stats, timed_out=(), timeout_cost=0.0):
    passed = min(14, stats["rounds_passed"])
    return (
        0.05 * max(0, passed - max(0, round_no - 1))
        + (1.0 if stats["assault_cleared"] else -0.1)
        - timeout_cost * sum(round_no <= r <= 14 for r in timed_out)
    )


def episode_gae(
    history,
    stats,
    timed_out=(),
    *,
    round_frames=None,
    battle_stats=None,
    timeout_cost=0.01,
    gamma=1.0,
    lam_prep=0.998,
    lam_round=0.96,
    win_bonus=1.5,
    boss_weight=0.8,
    hidden_win_bonus=1.5,
    hidden_boss_weight=0.8,
    hidden_speed_weight=0.5,
    hidden_speed_ref_s=120.0,
    round_clear_total=0.5,
    lp_loss_coef=0.06,
    shaping_scale=1.0,
    board_potential_coef=0.12,
    layer_potential_coef=0.08,
    round_weight_cap=8.0,
):
    """Combat-quality convex round rewards + R14/R15 hierarchical boss rewards + dual-lambda GAE."""
    n = len(history)
    if n == 0:
        return []
    passed = min(ASSAULT_ROUND, int(stats["rounds_passed"]))
    cleared = bool(stats["assault_cleared"])
    h_reached = bool(stats.get("hidden_reached"))
    h_cleared = bool(stats.get("hidden_cleared"))
    boss_prog = assault_boss_progress(stats)
    h_prog = hidden_boss_progress(stats)
    bstats = battle_stats or {}

    if round_frames is None:
        rframes = {}
        for frame, _, _, _, r_t in history:
            if 1 <= r_t <= MAX_ROUND:
                rframes[r_t] = frame
    else:
        rframes = round_frames

    def settle_round(rr, prev_phi):
        rew = 0.0
        bs = bstats.get(rr)
        kr = 1.0 if bs is None else float(bs["kill_ratio"])
        lp_loss = 0.0 if bs is None else max(0.0, float(bs["lp_loss"]))
        if 1 <= rr <= passed:
            rew += round_clear_reward(rr, kr, round_clear_total)
        if rr == ASSAULT_ROUND and cleared:
            rew += win_bonus
        if lp_loss_coef > 0 and lp_loss > 0:
            rew -= lp_loss_coef * (lp_loss / 30.0)
        if shaping_scale > 0 and rr in rframes:
            phi = round_potential(
                rframes[rr], board_potential_coef, layer_potential_coef
            )
            rew += shaping_scale * (phi - prev_phi)
            prev_phi = phi
        if timeout_cost > 0 and rr in timed_out:
            rew -= timeout_cost
        return rew, prev_phi

    first_r = int(history[0][4])
    settled_up_to = max(0, first_r - 1)
    prev_phi = (
        round_potential(
            rframes[settled_up_to], board_potential_coef, layer_potential_coef
        )
        if shaping_scale > 0 and settled_up_to in rframes
        else 0.0
    )

    rewards = [0.0] * n
    for t in range(n):
        r_t = int(history[t][4])
        if t < n - 1:
            r_next = int(history[t + 1][4])
            if r_next > r_t:
                target_r = min(MAX_ROUND, r_next - 1)
                for rr in range(settled_up_to + 1, target_r + 1):
                    dr, prev_phi = settle_round(rr, prev_phi)
                    rewards[t] += dr
                settled_up_to = max(settled_up_to, target_r)
        else:
            max_b = max((int(rr) for rr in bstats if int(rr) <= MAX_ROUND), default=0)
            target_r = min(MAX_ROUND, max(passed, r_t, max_b))
            for rr in range(settled_up_to + 1, target_r + 1):
                dr, prev_phi = settle_round(rr, prev_phi)
                rewards[t] += dr
            settled_up_to = max(settled_up_to, target_r)
            if not cleared:
                rewards[t] += boss_weight * boss_prog
            elif h_cleared:
                rewards[t] += hidden_win_bonus + hidden_speed_bonus(
                    stats, hidden_speed_weight, hidden_speed_ref_s
                )
            elif h_reached:
                rewards[t] += hidden_boss_weight * h_prog

    round_counts = Counter(int(row[4]) for row in history)
    gae = 0.0
    out = [None] * n
    for t in range(n - 1, -1, -1):
        frame, action, old, val, r_t = history[t]
        next_val = 0.0 if t == n - 1 else history[t + 1][3]
        crossed = t < n - 1 and history[t + 1][4] > r_t
        lam = lam_round if crossed else lam_prep
        delta = rewards[t] + gamma * next_val - val
        gae = delta + gamma * lam * gae
        weight = (
            min(1.0, round_weight_cap / round_counts[int(r_t)])
            if round_weight_cap > 0
            else 1.0
        )
        out[t] = (frame, action, old, val, gae + val, gae, weight)
    return out


def reset_env(task):
    game, spec = task
    if isinstance(spec, dict) and spec.get("prefix"):
        seed = int(spec["seed"])
        target_round = int(spec["handoff_round"])
        obs, info = game.reset(seed=seed)
        tracker = PrepTracker()
        prev_r_frame = None
        ok = True
        for act in spec["prefix"]:
            if not obs["action_mask"][act]:
                ok = False
                break
            r = max(1, int(info["round"]))
            frame = game.unwrapped._frame.copy()
            if r < target_round and frame.view(TACTICAL_DTYPE)[0]["global_vec"][6] > 0.5:
                prev_r_frame = (r, frame)
            tracker.record(frame, r, act)
            obs, _, done, truncated, info = game.step(act)
            if done or truncated or not info["exec_ok"]:
                ok = False
                break
        if ok and int(info["round"]) == target_round:
            init_rframes = (
                {prev_r_frame[0]: prev_r_frame[1]} if prev_r_frame is not None else {}
            )
            return info, tracker, init_rframes, True
        # Clean fallback if a prefix cannot replay under command_actions=False.
        _, info = game.reset(seed=seed)
        return info, PrepTracker(), {}, False
    seed = int(spec["seed"]) if isinstance(spec, dict) else int(spec)
    _, info = game.reset(seed=seed)
    return info, PrepTracker(), {}, False


def step(pair):
    game, action = pair
    _, _, done, truncated, info = game.step(action)
    if truncated or not info["exec_ok"]:
        raise RuntimeError(f"Gym rejected action {action}: {info}")
    return done, info


def policy_frames(games, active, starts, trackers):
    # Give PPO the same public anti-loop mask for sampling and updates without
    # modifying the simulator's buffer.
    return np.stack(
        [
            trackers[i].mask_frame(
                games[i].unwrapped._frame, max(1, starts[i]["round"])
            )
            for i in active
        ]
    )


@torch.inference_mode()
def play(
    model,
    device,
    games,
    seeds,
    pool,
    greedy=False,
    timeout_cost=0.01,
    coalesce_s=0.002,
    use_bf16=False,
    gamma=1.0,
    lam_prep=0.998,
    lam_round=0.96,
    win_bonus=1.5,
    boss_weight=0.8,
    hidden_win_bonus=1.5,
    hidden_boss_weight=0.8,
    hidden_speed_weight=0.5,
    hidden_speed_ref_s=120.0,
    round_clear_total=0.5,
    lp_loss_coef=0.06,
    shaping_scale=1.0,
    board_potential_coef=0.12,
    layer_potential_coef=0.08,
    round_weight_cap=8.0,
    fixed_band=None,
):
    """Non-blocking micro-batched rollout with continuous worker auto-reset."""
    # Policy has dropout=0 and no BatchNorm; stay in train() so TransformerEncoderLayer
    # uses the exact same attention kernel as update() (avoiding eval fastpath drift).
    model.train()
    n_games = len(seeds)
    n_slots = min(len(games), n_games)
    bf16 = bool(use_bf16 and device.type == "cuda")
    fixed_band_id = catalog_id("band", fixed_band) if fixed_band else 0

    slot_ep = [None] * n_slots
    slot_info = [None] * n_slots
    slot_tracker = [PrepTracker() for _ in range(n_slots)]
    slot_history = [[] for _ in range(n_slots)]
    slot_round_frames = [{} for _ in range(n_slots)]
    slot_battle_stats = [{} for _ in range(n_slots)]
    slot_handoff = [False] * n_slots
    slot_counts = [Counter() for _ in range(n_slots)]
    slot_prev = [None] * n_slots
    slot_repeated = [0] * n_slots
    slot_clocks = [set() for _ in range(n_slots)]
    slot_steps = [0] * n_slots
    slot_pending = [None] * n_slots

    ep_stats = [None] * n_games
    ep_records = [None] * n_games
    in_flight = {}
    next_ep = 0

    def ep_seed_of(ep_idx):
        spec = seeds[ep_idx]
        return int(spec["seed"]) if isinstance(spec, dict) else int(spec)

    def launch_reset(slot):
        nonlocal next_ep
        if next_ep >= n_games:
            return
        ep_idx = next_ep
        next_ep += 1
        fut = pool.submit(reset_env, (games[slot], seeds[ep_idx]))
        in_flight[fut] = ("reset", slot, ep_idx)

    for slot in range(n_slots):
        launch_reset(slot)

    while in_flight:
        done_futs, _ = wait(in_flight, return_when=FIRST_COMPLETED)
        if coalesce_s > 0 and len(done_futs) < len(in_flight):
            pending = [f for f in in_flight if f not in done_futs]
            more, _ = wait(pending, timeout=coalesce_s, return_when=ALL_COMPLETED)
            if more:
                done_futs = done_futs | more

        completed = sorted(
            (in_flight.pop(fut), fut.result()) for fut in done_futs
        )
        ready_slots = []
        for (kind, slot, ep_idx), res in completed:
            if kind == "reset":
                info, tracker, init_rframes, used_handoff = res
                slot_ep[slot] = ep_idx
                slot_info[slot] = info
                slot_tracker[slot] = tracker
                slot_history[slot] = []
                slot_round_frames[slot] = dict(init_rframes)
                slot_battle_stats[slot] = {}
                slot_handoff[slot] = used_handoff
                slot_counts[slot] = Counter()
                slot_prev[slot] = None
                slot_repeated[slot] = 0
                slot_clocks[slot] = set()
                slot_steps[slot] = 0
                slot_pending[slot] = None
                ready_slots.append(slot)
                continue

            done, info = res
            frame, action, old, value, count, r, forced = slot_pending[slot]
            slot_pending[slot] = None
            if info["prep_timed_out"]:
                slot_clocks[slot].add(r)
            if r <= MAX_ROUND and frame.view(TACTICAL_DTYPE)[0]["global_vec"][6] > 0.5:
                slot_round_frames[slot][r] = frame
            if info.get("last_battle_round") is not None:
                br = int(info["last_battle_round"])
                if 1 <= br <= MAX_ROUND:
                    slot_battle_stats[slot][br] = {
                        "kill_ratio": float(info["last_battle_kill_ratio"]),
                        "lp_loss": int(info["last_battle_lp_loss"]),
                    }
            primary, _, _ = decode_action(action)
            slot_counts[slot][primary] += 1
            slot_repeated[slot] += int(slot_prev[slot] == (r, action))
            slot_prev[slot] = (r, action)
            slot_tracker[slot].record(frame, r, action)
            if not forced and count > 1 and r <= MAX_ROUND:
                slot_history[slot].append((frame, action, old, value, r))
            slot_info[slot] = info
            slot_steps[slot] += 1

            if done:
                final_r_frame = (
                    slot_round_frames[slot][max(slot_round_frames[slot])]
                    if slot_round_frames[slot]
                    else frame
                )
                last_g = final_r_frame.view(TACTICAL_DTYPE)[0]["global_vec"]
                bvals = list(slot_battle_stats[slot].values())
                ep_stats[ep_idx] = dict(
                    seed=ep_seed_of(ep_idx),
                    handoff=slot_handoff[slot],
                    timeouts=len(slot_clocks[slot]),
                    actions=slot_counts[slot],
                    repeats=slot_repeated[slot],
                    band_id=info.get("band_id", ""),
                    final_shop_level=int(round(float(last_g[11]) * 6)),
                    final_board=int(round(float(last_g[19]) * 8)),
                    final_bench=int(round(float(last_g[21]) * 10)),
                    final_active_layers=round(active_bond_layers(final_r_frame), 1),
                    final_board_quality=round(board_quality(final_r_frame), 4),
                    mean_kill_ratio=round(
                        float(np.mean([v["kill_ratio"] for v in bvals])) if bvals else 0.0,
                        4,
                    ),
                    total_lp_loss=int(sum(v["lp_loss"] for v in bvals)),
                    boss_pool_progress=assault_boss_progress(info),
                    hidden_boss_progress=hidden_boss_progress(info),
                    **{
                        k: info[k]
                        for k in (
                            "rounds_passed",
                            "assault_cleared",
                            "hidden_reached",
                            "hidden_cleared",
                            "hidden_kill_s",
                        )
                    },
                )
                ep_records[ep_idx] = episode_gae(
                    slot_history[slot],
                    info,
                    slot_clocks[slot],
                    round_frames=slot_round_frames[slot],
                    battle_stats=slot_battle_stats[slot],
                    timeout_cost=timeout_cost,
                    gamma=gamma,
                    lam_prep=lam_prep,
                    lam_round=lam_round,
                    win_bonus=win_bonus,
                    boss_weight=boss_weight,
                    hidden_win_bonus=hidden_win_bonus,
                    hidden_boss_weight=hidden_boss_weight,
                    hidden_speed_weight=hidden_speed_weight,
                    hidden_speed_ref_s=hidden_speed_ref_s,
                    round_clear_total=round_clear_total,
                    lp_loss_coef=lp_loss_coef,
                    shaping_scale=shaping_scale,
                    board_potential_coef=board_potential_coef,
                    layer_potential_coef=layer_potential_coef,
                    round_weight_cap=round_weight_cap,
                )
                launch_reset(slot)
            else:
                if slot_steps[slot] >= 4096:
                    raise RuntimeError(f"decision limit: {[ep_seed_of(ep_idx)]}")
                ready_slots.append(slot)

        if not ready_slots:
            continue

        ready_slots.sort()
        # Handle fixed blank-band picks directly without model inference or PPO learning.
        model_slots = []
        for slot in ready_slots:
            if fixed_band_id:
                raw_frame = games[slot].unwrapped._frame.copy()
                forced_act = fixed_band_action(raw_frame, fixed_band_id)
                if forced_act is not None:
                    r = max(1, slot_info[slot]["round"])
                    slot_pending[slot] = (raw_frame, forced_act, 0.0, 0.0, 1, r, True)
                    fut = pool.submit(step, (games[slot], forced_act))
                    in_flight[fut] = ("step", slot, slot_ep[slot])
                    continue
            model_slots.append(slot)

        if not model_slots:
            continue

        frames = policy_frames(games, model_slots, slot_info, slot_tracker)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            joint, kind, values, mask, groups = model(
                unpack_tactical_binary_batch(frames, device)
            )
        if not mask.any(1).all():
            raise RuntimeError("No autonomous Gym action available")
        actions = (
            model.greedy(joint, kind, groups)
            if greedy
            else torch.multinomial(joint.exp(), 1)[:, 0]
        )
        logp = joint.gather(1, actions[:, None])[:, 0]
        sampled = list(
            zip(actions.tolist(), logp.tolist(), values.tolist(), mask.sum(1).tolist())
        )
        for j, slot in enumerate(model_slots):
            action, old, value, count = sampled[j]
            r = max(1, slot_info[slot]["round"])
            slot_pending[slot] = (frames[j], action, old, value, count, r, False)
            fut = pool.submit(step, (games[slot], action))
            in_flight[fut] = ("step", slot, slot_ep[slot])

    records = [row for rows in ep_records for row in rows]
    return records, ep_stats


def update(
    model,
    device,
    optimizer,
    records,
    batch_size,
    ent_type_coef=0.0015,
    ent_cond_coef=0.0008,
    use_bf16=False,
    epochs=3,
    target_kl=0.025,
    critic_only=False,
    dual_clip=3.0,
    ref_model=None,
    ref_kl_coef=0.0,
    ref_kl_mode="joint",
):
    model.train()
    if ref_model is not None:
        ref_model.train()
    bf16 = bool(use_bf16 and device.type == "cuda")
    if len(records[0]) == 7:
        frames, actions, old, values, returns, advantages, weights = zip(*records)
        w_all = torch.tensor(weights, device=device, dtype=torch.float32)
    else:
        frames, actions, old, values, returns, advantages = zip(*records)
        w_all = torch.ones(len(records), device=device, dtype=torch.float32)
    w_all = w_all / w_all.mean().clamp_min(1e-8)
    raw = np.stack(frames)
    actions = torch.tensor(actions, device=device)
    old, values, returns, adv = [
        torch.tensor(x, device=device, dtype=torch.float32)
        for x in (old, values, returns, advantages)
    ]
    w_sum = w_all.sum().clamp_min(1e-8)
    ret_mean = (w_all * returns).sum() / w_sum
    var_y = ((w_all * (returns - ret_mean).square()).sum() / w_sum).item()
    err = returns - values
    err_mean = (w_all * err).sum() / w_sum
    var_err = ((w_all * (err - err_mean).square()).sum() / w_sum).item()
    ev = 1.0 - var_err / var_y if var_y > 1e-8 else 0.0
    adv_mean = (w_all * adv).sum() / w_sum
    adv_std = ((w_all * (adv - adv_mean).square()).sum() / w_sum).sqrt().clamp_min(1e-4)
    adv = (adv - adv_mean) / adv_std

    value_params = set(model.value.parameters())
    if critic_only:
        for p in model.parameters():
            if p not in value_params:
                p.requires_grad_(False)

    metrics = []
    ratio_atol = 5e-2 if bf16 else 1e-3
    epochs_ran = 0
    stop_early = False
    try:
        for ep in range(epochs):
            batches = torch.randperm(len(records)).split(batch_size)
            ep_kls = []
            for j, ids in enumerate(batches):
                x = unpack_tactical_binary_batch(raw[ids.numpy()], device)
                ids = ids.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    logp, kind, value, legal, groups = model(x)
                if not legal.gather(1, actions[ids, None]).all():
                    raise RuntimeError("recorded action illegal in update mask")
                chosen = logp.gather(1, actions[ids, None])[:, 0]
                log_ratio = chosen - old[ids]
                ratio = log_ratio.exp()
                if (
                    ep == 0
                    and j == 0
                    and not torch.allclose(ratio, torch.ones_like(ratio), atol=ratio_atol)
                ):
                    err = (ratio - 1.0).abs().max().item()
                    raise RuntimeError(f"policy or legal action mismatch (max_err={err:.5f})")
                wb = w_all[ids]
                wb_sum = wb.sum().clamp_min(1e-8)
                approx_kl = (wb * ((ratio - 1.0) - log_ratio)).sum() / wb_sum
                clipfrac = (wb * ((ratio - 1.0).abs() > 0.2).float()).sum() / wb_sum
                # Huber / SmoothL1 critic loss prevents occasional win spikes from slamming shared trunk.
                critic_el = F.smooth_l1_loss(
                    value.float(), returns[ids], beta=1.0, reduction="none"
                )
                critic = (wb * critic_el).sum() / wb_sum
                ent_type, ent_cond = hierarchical_entropy(
                    logp, kind, legal, groups, weights=wb
                )
                ref_kl = value.new_zeros((), dtype=torch.float32)
                if not critic_only and ref_model is not None and ref_kl_coef > 0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                            logp_ref, kind_ref, _, _, _ = ref_model(x)
                    if ref_kl_mode == "joint":
                        p_ref = logp_ref.exp() * legal
                        kl_row = (
                            p_ref
                            * (
                                logp_ref.masked_fill(~legal, 0.0)
                                - logp.masked_fill(~legal, 0.0)
                            )
                        ).sum(1)
                    else:
                        present = (
                            torch.zeros_like(kind).scatter_add_(1, groups, legal.float()) > 0
                        )
                        p_ref = kind_ref.exp() * present
                        kl_row = (
                            p_ref
                            * (
                                kind_ref.masked_fill(~present, 0.0)
                                - kind.masked_fill(~present, 0.0)
                            )
                        ).sum(1)
                    # Anchor prep and card-draft decisions (keep BAND_DRAFT free for PPO).
                    anchor_m = (x["global_vec"][:, 6] > 0.5) | (x["global_vec"][:, 5] > 0.5)
                    wp = wb * anchor_m.float()
                    wp_sum = wp.sum()
                    if wp_sum.item() > 0:
                        ref_kl = (wp * kl_row).sum() / wp_sum

                if critic_only:
                    policy = torch.zeros_like(critic)
                    loss = critic
                else:
                    advantage = adv[ids]
                    surr = torch.minimum(
                        ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                    )
                    if dual_clip > 1.0:
                        surr = torch.where(
                            advantage < 0,
                            torch.maximum(surr, dual_clip * advantage),
                            surr,
                        )
                    policy = -(wb * surr).sum() / wb_sum
                    loss = (
                        policy
                        + 0.5 * critic
                        - ent_type_coef * ent_type
                        - ent_cond_coef * ent_cond
                        + ref_kl_coef * ref_kl
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                params = model.value.parameters() if critic_only else model.parameters()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                ep_kls.append(approx_kl.item())
                metrics.append(
                    [
                        policy.item(),
                        critic.item(),
                        ent_type.item(),
                        ent_cond.item(),
                        approx_kl.item(),
                        clipfrac.item(),
                        ref_kl.item(),
                    ]
                )
                if (
                    not critic_only
                    and target_kl > 0
                    and j >= 2
                    and approx_kl.item() > 4.0 * target_kl
                ):
                    stop_early = True
                    break
            epochs_ran = ep + 1
            if stop_early or (
                not critic_only and target_kl > 0 and float(np.mean(ep_kls)) > target_kl
            ):
                break
    finally:
        if critic_only:
            for p in model.parameters():
                p.requires_grad_(True)

    mean_m = np.mean(metrics, axis=0).tolist()
    return {
        **dict(
            zip(
                (
                    "policy",
                    "value",
                    "entropy_type",
                    "entropy_cond",
                    "kl",
                    "clipfrac",
                    "ref_kl",
                ),
                mean_m,
            )
        ),
        "ev": ev,
        "epochs": epochs_ran,
        "critic_only": critic_only,
    }


def _update_ema(ema_model, model, decay):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _summarize_eval(eval_res, batch_no, use_ema, speed_ref_s=120.0):
    ev_passed = sum(r["assault_cleared"] for r in eval_res)
    ev_h_reached = sum(bool(r.get("hidden_reached")) for r in eval_res)
    ev_h_passed = sum(bool(r.get("hidden_cleared")) for r in eval_res)
    ev_h_kills = [
        float(r["hidden_kill_s"])
        for r in eval_res
        if r.get("hidden_cleared") and r.get("hidden_kill_s") is not None
    ]
    ev_h_speed = (
        float(np.mean([max(0.0, 1.0 - ks / speed_ref_s) for ks in ev_h_kills]))
        if ev_h_kills
        else 0.0
    )
    ev_mean = float(np.mean([r["rounds_passed"] for r in eval_res]))
    ev_r14 = sum(r["rounds_passed"] >= 13 for r in eval_res)
    ev_boss = float(np.mean([r["boss_pool_progress"] for r in eval_res]))
    ev_h_boss = float(np.mean([r.get("hidden_boss_progress", 0.0) for r in eval_res]))
    ev_to = sum(r["timeouts"] for r in eval_res)
    ev_bands = Counter(r["band_id"] for r in eval_res)
    ev_tot = max(1, sum(sum(r["actions"].values()) for r in eval_res))
    return dict(
        eval_dev=True,
        batch=batch_no,
        use_ema=use_ema,
        games=len(eval_res),
        passed=ev_passed,
        hidden_reached=ev_h_reached,
        hidden_passed=ev_h_passed,
        mean_hidden_kill_s=round(float(np.mean(ev_h_kills)), 2) if ev_h_kills else None,
        hidden_speed_score=round(ev_h_speed, 4),
        r14=ev_r14,
        timeouts=ev_to,
        mean_rounds=ev_mean,
        max_round=int(max(r["rounds_passed"] for r in eval_res)),
        mean_shop_l=float(np.mean([r["final_shop_level"] for r in eval_res])),
        mean_board=round(float(np.mean([r["final_board"] for r in eval_res])), 2),
        mean_board_q=round(
            float(np.mean([r["final_board_quality"] for r in eval_res])), 3
        ),
        mean_layers=round(
            float(np.mean([r["final_active_layers"] for r in eval_res])), 1
        ),
        mean_kill_ratio=round(
            float(np.mean([r["mean_kill_ratio"] for r in eval_res])), 3
        ),
        mean_lp_loss=round(float(np.mean([r["total_lp_loss"] for r in eval_res])), 2),
        sell_pct=round(
            sum(
                sum(v for k, v in r["actions"].items() if 8 <= k < 26) for r in eval_res
            )
            / ev_tot,
            3,
        ),
        upg_pct=round(sum(r["actions"].get(6, 0) for r in eval_res) / ev_tot, 3),
        ref_pct=round(sum(r["actions"].get(5, 0) for r in eval_res) / ev_tot, 3),
        mean_boss_prog=ev_boss,
        mean_hidden_prog=round(ev_h_boss, 4),
        unique_bands=len(ev_bands),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    init = p.add_mutually_exclusive_group()
    init.add_argument("--init", type=Path, help="weights only, no teacher or dataset")
    init.add_argument("--resume", action="store_true")
    init.add_argument("--eval", type=Path, help="greedy evaluation checkpoint")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument(
        "--games", type=int, default=64, help="complete games per collection"
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument(
        "--critic-lr",
        type=float,
        default=0.0,
        help="separate LR for value head (0 = same as --lr)",
    )
    p.add_argument("--min-lr-ratio", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--dual-clip", type=float, default=3.0)
    p.add_argument("--critic-warmup", type=int, default=5)
    p.add_argument(
        "--actor-warmup",
        type=int,
        default=0,
        help="linear actor+trunk LR warmup batches after critic-warmup",
    )
    p.add_argument("--seed-repeats", type=int, default=2)
    p.add_argument("--lam-prep", type=float, default=0.998)
    p.add_argument("--lam-round", type=float, default=0.96)
    p.add_argument("--win-bonus", type=float, default=1.5)
    p.add_argument("--boss-weight", type=float, default=0.8)
    p.add_argument("--hidden-win-bonus", type=float, default=1.5)
    p.add_argument("--hidden-boss-weight", type=float, default=0.8)
    p.add_argument("--hidden-speed-weight", type=float, default=0.5)
    p.add_argument("--hidden-speed-ref-s", type=float, default=120.0)
    p.add_argument("--round-clear-total", type=float, default=0.5)
    p.add_argument("--lp-loss-coef", type=float, default=0.06)
    p.add_argument("--shaping-scale", type=float, default=1.0)
    p.add_argument("--shaping-scale-final", type=float, default=0.0)
    p.add_argument("--board-potential-coef", type=float, default=0.12)
    p.add_argument("--layer-potential-coef", type=float, default=0.08)
    p.add_argument("--round-weight-cap", type=float, default=8.0)
    p.add_argument(
        "--fixed-band",
        default="",
        help="lock BAND_DRAFT to a specific band_id (e.g. band_transfer for 25-HP vanilla blank)",
    )
    p.add_argument("--ref-kl", type=float, default=0.0, help="initial KL anchor weight to --init")
    p.add_argument("--ref-kl-final", type=float, default=0.0, help="final annealed KL anchor weight")
    p.add_argument(
        "--ref-kl-mode",
        choices=("joint", "kind"),
        default="joint",
        help="anchor full joint action distribution or macro action types only",
    )
    p.add_argument(
        "--handoff-data",
        type=Path,
        nargs="+",
        help="demo shard directories for endgame handoff curriculum",
    )
    p.add_argument("--handoff-round", type=int, default=12)
    p.add_argument("--handoff-prob", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.98)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-games", type=int, default=32)
    p.add_argument("--use-ema", action="store_true", help="evaluate ema_model from ckpt")
    p.add_argument("--timeout-cost", type=float, default=0.01)
    p.add_argument("--ent-type", type=float, default=0.0015)
    p.add_argument("--ent-type-final", type=float)
    p.add_argument("--ent-cond", type=float, default=0.0008)
    p.add_argument("--ent-cond-final", type=float)
    p.add_argument("--bf16", action="store_true", help="enable BF16 autocast on CUDA")
    p.add_argument("--max-batches", type=int, default=1, help="additional collections")
    p.add_argument(
        "--schedule-batches",
        type=int,
        default=0,
        help="total batch horizon for annealing schedules (0 = start + max-batches)",
    )
    a = p.parse_args()
    ent_type_final = a.ent_type if a.ent_type_final is None else a.ent_type_final
    ent_cond_final = a.ent_cond if a.ent_cond_final is None else a.ent_cond_final
    fixed_band = a.fixed_band.strip() or None
    if (
        not np.isfinite(a.timeout_cost)
        or a.timeout_cost < 0
        or not np.isfinite(a.ent_type)
        or a.ent_type < 0
        or not np.isfinite(ent_type_final)
        or ent_type_final < 0
        or not np.isfinite(a.ent_cond)
        or a.ent_cond < 0
        or not np.isfinite(ent_cond_final)
        or ent_cond_final < 0
        or not np.isfinite(a.lr)
        or a.lr <= 0
        or not np.isfinite(a.critic_lr)
        or a.critic_lr < 0
        or not (0.0 < a.min_lr_ratio <= 1.0)
        or not np.isfinite(a.target_kl)
        or a.target_kl < 0
        or not np.isfinite(a.dual_clip)
        or (a.dual_clip != 0.0 and a.dual_clip <= 1.2)
        or not (0.0 <= a.lam_prep <= 1.0 and 0.0 <= a.lam_round <= 1.0)
        or not (0.0 <= a.ema_decay < 1.0)
        or not np.isfinite(a.round_clear_total)
        or a.round_clear_total < 0
        or not np.isfinite(a.lp_loss_coef)
        or a.lp_loss_coef < 0
        or not np.isfinite(a.shaping_scale)
        or a.shaping_scale < 0
        or not np.isfinite(a.shaping_scale_final)
        or a.shaping_scale_final < 0
        or not np.isfinite(a.board_potential_coef)
        or a.board_potential_coef < 0
        or not np.isfinite(a.layer_potential_coef)
        or a.layer_potential_coef < 0
        or not np.isfinite(a.round_weight_cap)
        or a.round_weight_cap < 0
        or not np.isfinite(a.ref_kl)
        or a.ref_kl < 0
        or not np.isfinite(a.ref_kl_final)
        or a.ref_kl_final < 0
        or not np.isfinite(a.hidden_win_bonus)
        or a.hidden_win_bonus < 0
        or not np.isfinite(a.hidden_boss_weight)
        or a.hidden_boss_weight < 0
        or not np.isfinite(a.hidden_speed_weight)
        or a.hidden_speed_weight < 0
        or not np.isfinite(a.hidden_speed_ref_s)
        or a.hidden_speed_ref_s <= 0
        or not (0.0 <= a.handoff_prob <= 1.0)
    ):
        p.error("invalid float hyperparameter")
    if min(a.envs, a.games, a.batch_size, a.max_batches, a.epochs, a.seed_repeats) < 1:
        p.error("positive sizes required")
    if (
        a.critic_warmup < 0
        or a.actor_warmup < 0
        or a.eval_every < 0
        or a.eval_games < 1
        or a.schedule_batches < 0
    ):
        p.error("invalid warmup, schedule, or eval settings")
    if not (2 <= a.handoff_round <= MAX_ROUND):
        p.error("--handoff-round must be in 2..15")
    if a.handoff_prob > 0 and not a.handoff_data:
        p.error("--handoff-prob > 0 requires --handoff-data")
    if (a.ref_kl > 0 or a.ref_kl_final > 0) and not (a.init or a.resume):
        p.error("--ref-kl requires --init or --resume")
    if not a.eval and a.games % a.seed_repeats != 0:
        p.error("--games must be divisible by --seed-repeats")

    handoff_pool = []
    if not a.eval and a.handoff_prob > 0 and a.handoff_data:
        handoff_pool = load_handoff_pool(a.handoff_data, a.handoff_round)
        if not handoff_pool:
            p.error("no valid no-command winning demos found for --handoff-data")
        print(
            json.dumps(
                {
                    "handoff_pool": len(handoff_pool),
                    "handoff_round": a.handoff_round,
                    "handoff_prob": a.handoff_prob,
                }
            ),
            flush=True,
        )

    a.output.mkdir(parents=True, exist_ok=True)
    ckpt = a.output / "last.pt"
    if not a.resume and any(a.output.iterdir()):
        p.error("use a fresh output directory")
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    model = Policy().to(device)
    ema_model = copy.deepcopy(model) if a.ema_decay > 0 else None
    ref_model = None
    critic_lr = a.critic_lr if a.critic_lr > 0 else a.lr
    val_param_set = set(model.value.parameters())
    actor_params = [p for p in model.parameters() if p not in val_param_set]
    critic_params = list(model.value.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": a.lr},
            {"params": critic_params, "lr": critic_lr},
        ]
    )
    start = 0
    schedule_total = a.schedule_batches or a.max_batches
    best_eval = (-1, -1, -1.0, -1.0, -1.0, -1, -1.0)
    sig = fingerprint()
    origin = "random"
    if a.resume or a.init or a.eval:
        source = ckpt if a.resume else (a.init or a.eval)
        state = torch.load(source, map_location="cpu", weights_only=True)
        weights_key = "ema_model" if (a.eval and a.use_ema and "ema_model" in state) else "model"
        model.load_state_dict(state[weights_key])
        if ema_model is not None:
            ema_model.load_state_dict(state.get("ema_model", state["model"]))
        if a.ref_kl > 0 or a.ref_kl_final > 0:
            ref_model = Policy().to(device)
            ref_model.load_state_dict(state.get("ref_model", state["model"]))
            ref_model.requires_grad_(False)
        origin = hashlib.sha256(source.read_bytes()).hexdigest()
        if a.resume:
            if (
                sig != state["fingerprint"]
                or a.games != state["games"]
                or a.seed != state["seed"]
                or a.timeout_cost != state["timeout_cost"]
                or a.ent_type != state.get("ent_type", 0.01)
                or ent_type_final != state.get("ent_type_final", state.get("ent_type", 0.01))
                or a.ent_cond != state.get("ent_cond", 0.003)
                or ent_cond_final != state.get("ent_cond_final", state.get("ent_cond", 0.003))
                or a.seed_repeats != state.get("seed_repeats", 1)
                or a.lam_prep != state.get("lam_prep", 0.998)
                or a.lam_round != state.get("lam_round", 0.96)
                or a.win_bonus != state.get("win_bonus", 1.5)
                or a.boss_weight != state.get("boss_weight", 0.8)
                or a.hidden_win_bonus != state.get("hidden_win_bonus", 1.5)
                or a.hidden_boss_weight != state.get("hidden_boss_weight", 0.8)
                or a.hidden_speed_weight != state.get("hidden_speed_weight", 0.5)
                or a.hidden_speed_ref_s != state.get("hidden_speed_ref_s", 120.0)
                or a.round_clear_total != state.get("round_clear_total", 0.5)
                or a.lp_loss_coef != state.get("lp_loss_coef", 0.06)
                or a.shaping_scale != state.get("shaping_scale", 1.0)
                or a.shaping_scale_final != state.get("shaping_scale_final", 0.0)
                or a.board_potential_coef != state.get("board_potential_coef", 0.12)
                or a.layer_potential_coef != state.get("layer_potential_coef", 0.08)
                or a.round_weight_cap != state.get("round_weight_cap", 8.0)
                or (fixed_band or "") != state.get("fixed_band", "")
                or a.ref_kl != state.get("ref_kl", 0.0)
                or a.ref_kl_final != state.get("ref_kl_final", 0.0)
                or a.ref_kl_mode != state.get("ref_kl_mode", "kind")
                or critic_lr != state.get("critic_lr", a.lr)
                or a.actor_warmup != state.get("actor_warmup", 0)
            ):
                raise RuntimeError("changed training inputs")
            start, origin = state["completed"], state["origin"]
            schedule_total = (
                a.schedule_batches
                or state.get("schedule_batches")
                or (start + a.max_batches)
            )
            saved_best = tuple(state.get("best_eval", (-1, -1, -1.0, -1.0, -1.0, -1, -1.0)))
            best_eval = (
                saved_best
                if len(saved_best) == 7
                else (-1, -1, -1.0, -1.0, -1.0, -1, -1.0)
            )
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
    unique_per_batch = a.games if a.eval else (a.games // a.seed_repeats)
    if (start + a.max_batches) * unique_per_batch > 100_000_000:
        p.error("seed partition exhausted")
    with ExitStack() as stack:
        max_workers = max(a.envs, 1)
        games = [
            stack.enter_context(StrongholdEnv("solo", command_actions=False))
            for _ in range(min(max_workers, max(a.games, a.eval_games if a.eval_every else 0)))
        ]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(games)))
        for iteration in range(start, start + a.max_batches):
            critic_only = iteration < a.critic_warmup
            total_actor_iters = max(1, schedule_total - a.critic_warmup)
            frac = min(1.0, max(0.0, (iteration - a.critic_warmup) / total_actor_iters))
            cur_shaping = a.shaping_scale + frac * (
                a.shaping_scale_final - a.shaping_scale
            )
            cur_ref_kl = a.ref_kl + frac * (a.ref_kl_final - a.ref_kl)
            cur_ent_type = a.ent_type + frac * (ent_type_final - a.ent_type)
            cur_ent_cond = a.ent_cond + frac * (ent_cond_final - a.ent_cond)
            decay = 1.0 - frac * (1.0 - a.min_lr_ratio)
            if critic_only:
                cur_lr = 0.0
                cur_critic_lr = critic_lr
            else:
                actor_step = iteration - a.critic_warmup
                warm = (
                    min(1.0, (actor_step + 1) / float(a.actor_warmup))
                    if a.actor_warmup > 0
                    else 1.0
                )
                cur_lr = a.lr * decay * warm
                cur_critic_lr = critic_lr * decay

            offset = 400_000_000 if a.eval else 300_000_000
            n_handoff_unique = (
                int(round(unique_per_batch * a.handoff_prob))
                if handoff_pool and not a.eval
                else 0
            )
            n_nat_unique = unique_per_batch - n_handoff_unique
            base_specs = [
                offset + (a.seed + 15485863 * (iteration * unique_per_batch + i)) % 100_000_000
                for i in range(n_nat_unique)
            ]
            for h_i in range(n_handoff_unique):
                idx = (iteration * max(1, n_handoff_unique) + h_i) % len(handoff_pool)
                h_seed, h_prefix = handoff_pool[idx]
                base_specs.append(
                    {
                        "seed": h_seed,
                        "prefix": h_prefix,
                        "handoff_round": a.handoff_round,
                    }
                )
            seeds = (
                base_specs
                if a.eval or a.seed_repeats == 1
                else [s for s in base_specs for _ in range(a.seed_repeats)]
            )
            trajectories, results = play(
                model,
                device,
                games,
                seeds,
                pool,
                bool(a.eval),
                a.timeout_cost,
                use_bf16=a.bf16,
                lam_prep=a.lam_prep,
                lam_round=a.lam_round,
                win_bonus=a.win_bonus,
                boss_weight=a.boss_weight,
                hidden_win_bonus=a.hidden_win_bonus,
                hidden_boss_weight=a.hidden_boss_weight,
                hidden_speed_weight=a.hidden_speed_weight,
                hidden_speed_ref_s=a.hidden_speed_ref_s,
                round_clear_total=a.round_clear_total,
                lp_loss_coef=a.lp_loss_coef,
                shaping_scale=cur_shaping,
                board_potential_coef=a.board_potential_coef,
                layer_potential_coef=a.layer_potential_coef,
                round_weight_cap=a.round_weight_cap,
                fixed_band=fixed_band,
            )
            optimizer.param_groups[0]["lr"] = cur_lr
            optimizer.param_groups[1]["lr"] = cur_critic_lr
            metrics = (
                {}
                if a.eval
                else update(
                    model,
                    device,
                    optimizer,
                    trajectories,
                    a.batch_size,
                    cur_ent_type,
                    cur_ent_cond,
                    use_bf16=a.bf16,
                    epochs=a.epochs,
                    target_kl=a.target_kl,
                    critic_only=critic_only,
                    dual_clip=a.dual_clip,
                    ref_model=ref_model,
                    ref_kl_coef=cur_ref_kl,
                    ref_kl_mode=a.ref_kl_mode,
                )
            )
            if not a.eval and ema_model is not None:
                if critic_only:
                    ema_model.load_state_dict(model.state_dict())
                else:
                    _update_ema(ema_model, model, a.ema_decay)
            report = dict(
                batch=iteration + 1,
                greedy=bool(a.eval),
                samples=len(trajectories),
                seed=a.seed,
                origin=origin,
                fixed_band=fixed_band or "",
                shaping_scale=round(cur_shaping, 4),
                ref_kl_coef=round(cur_ref_kl, 5),
                lr=round(cur_lr, 8),
                critic_lr=round(cur_critic_lr, 8),
                timeout_cost=a.timeout_cost,
                seed_repeats=1 if a.eval else a.seed_repeats,
                games=results,
                **metrics,
            )
            r14 = sum(r["rounds_passed"] >= 13 for r in results)
            passed = sum(r["assault_cleared"] for r in results)
            h_reached = sum(bool(r.get("hidden_reached")) for r in results)
            h_passed = sum(bool(r.get("hidden_cleared")) for r in results)
            h_kills = [
                float(r["hidden_kill_s"])
                for r in results
                if r.get("hidden_cleared") and r.get("hidden_kill_s") is not None
            ]
            timeouts = sum(r["timeouts"] for r in results)
            tot_acts = max(1, sum(sum(r["actions"].values()) for r in results))
            sell_pct = sum(
                sum(v for k, v in r["actions"].items() if 8 <= k < 26) for r in results
            ) / tot_acts
            upg_pct = sum(r["actions"].get(6, 0) for r in results) / tot_acts
            ref_pct = sum(r["actions"].get(5, 0) for r in results) / tot_acts
            nat_res = [r for r in results if not r.get("handoff")]
            ho_res = [r for r in results if r.get("handoff")]
            summary_row = {
                **report,
                "games": len(results),
                "passed": passed,
                "hidden_reached": h_reached,
                "hidden_passed": h_passed,
                "mean_hidden_kill_s": round(float(np.mean(h_kills)), 2) if h_kills else None,
                "r14": r14,
                "timeouts": timeouts,
                "mean_rounds": float(np.mean([r["rounds_passed"] for r in results])),
                "max_round": int(max(r["rounds_passed"] for r in results)),
                "mean_shop_l": float(
                    np.mean([r["final_shop_level"] for r in results])
                ),
                "mean_board": round(
                    float(np.mean([r["final_board"] for r in results])), 2
                ),
                "mean_board_q": round(
                    float(np.mean([r["final_board_quality"] for r in results])), 3
                ),
                "mean_layers": round(
                    float(np.mean([r["final_active_layers"] for r in results])), 1
                ),
                "mean_kill_ratio": round(
                    float(np.mean([r["mean_kill_ratio"] for r in results])), 3
                ),
                "mean_lp_loss": round(
                    float(np.mean([r["total_lp_loss"] for r in results])), 2
                ),
                "sell_pct": round(sell_pct, 3),
                "upg_pct": round(upg_pct, 3),
                "ref_pct": round(ref_pct, 3),
                "mean_boss_prog": float(
                    np.mean([r["boss_pool_progress"] for r in results])
                ),
                "mean_hidden_prog": round(
                    float(np.mean([r.get("hidden_boss_progress", 0.0) for r in results])), 4
                ),
            }
            if ho_res:
                summary_row["handoff_games"] = len(ho_res)
                summary_row["handoff_passed"] = sum(
                    r["assault_cleared"] for r in ho_res
                )
                summary_row["handoff_boss_prog"] = round(
                    float(np.mean([r["boss_pool_progress"] for r in ho_res])), 3
                )
                if nat_res:
                    summary_row["natural_passed"] = sum(
                        r["assault_cleared"] for r in nat_res
                    )
                    summary_row["natural_r14"] = sum(
                        r["rounds_passed"] >= 13 for r in nat_res
                    )
                    summary_row["natural_mean_rounds"] = round(
                        float(np.mean([r["rounds_passed"] for r in nat_res])), 3
                    )
            print(json.dumps(summary_row), flush=True)
            (a.output / f"batch-{iteration + 1:06d}.json").write_text(
                json.dumps(report, allow_nan=False), encoding="utf8"
            )
            if not a.eval:
                if a.eval_every > 0 and (iteration + 1) % a.eval_every == 0:
                    eval_seeds = [
                        400_000_000 + (20261218 + 15485863 * i) % 100_000_000
                        for i in range(a.eval_games)
                    ]
                    _, online_res = play(
                        model,
                        device,
                        games,
                        eval_seeds,
                        pool,
                        greedy=True,
                        timeout_cost=0.0,
                        use_bf16=a.bf16,
                        fixed_band=fixed_band,
                    )
                    online_summary = _summarize_eval(
                        online_res, iteration + 1, False, a.hidden_speed_ref_s
                    )
                    print(json.dumps(online_summary), flush=True)

                    if ema_model is not None:
                        _, ema_res = play(
                            ema_model,
                            device,
                            games,
                            eval_seeds,
                            pool,
                            greedy=True,
                            timeout_cost=0.0,
                            use_bf16=a.bf16,
                            fixed_band=fixed_band,
                        )
                        ema_summary = _summarize_eval(
                            ema_res, iteration + 1, True, a.hidden_speed_ref_s
                        )
                        print(json.dumps(ema_summary), flush=True)
                        sel_summary, sel_res, sel_net = ema_summary, ema_res, ema_model
                    else:
                        ema_summary, ema_res = None, None
                        sel_summary, sel_res, sel_net = online_summary, online_res, model

                    (a.output / f"dev-{iteration + 1:06d}.json").write_text(
                        json.dumps(
                            {
                                **sel_summary,
                                "games": sel_res,
                                "online": online_summary,
                                "online_games": online_res,
                            },
                            allow_nan=False,
                        ),
                        encoding="utf8",
                    )
                    cand = (
                        sel_summary["passed"],
                        sel_summary["hidden_passed"],
                        sel_summary["hidden_speed_score"],
                        sel_summary["mean_boss_prog"],
                        sel_summary["mean_hidden_prog"],
                        sel_summary["r14"],
                        sel_summary["mean_rounds"],
                    )
                    if cand > best_eval:
                        best_eval = cand
                        btmp = (a.output / "best.pt").with_suffix(".tmp")
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "ema_model": sel_net.state_dict(),
                                "completed": iteration + 1,
                                "best_eval": list(best_eval),
                                "origin": origin,
                                "fingerprint": sig,
                                "fixed_band": fixed_band or "",
                            },
                            btmp,
                        )
                        os.replace(btmp, a.output / "best.pt")

                tmp = ckpt.with_suffix(".tmp")
                ckpt_payload = {
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict()
                    if ema_model is not None
                    else model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "completed": iteration + 1,
                    "schedule_batches": schedule_total,
                    "games": a.games,
                    "seed_repeats": a.seed_repeats,
                    "best_eval": list(best_eval),
                    "origin": origin,
                    "timeout_cost": a.timeout_cost,
                    "lam_prep": a.lam_prep,
                    "lam_round": a.lam_round,
                    "win_bonus": a.win_bonus,
                    "boss_weight": a.boss_weight,
                    "hidden_win_bonus": a.hidden_win_bonus,
                    "hidden_boss_weight": a.hidden_boss_weight,
                    "hidden_speed_weight": a.hidden_speed_weight,
                    "hidden_speed_ref_s": a.hidden_speed_ref_s,
                    "round_clear_total": a.round_clear_total,
                    "lp_loss_coef": a.lp_loss_coef,
                    "shaping_scale": a.shaping_scale,
                    "shaping_scale_final": a.shaping_scale_final,
                    "board_potential_coef": a.board_potential_coef,
                    "layer_potential_coef": a.layer_potential_coef,
                    "round_weight_cap": a.round_weight_cap,
                    "fixed_band": fixed_band or "",
                    "ref_kl": a.ref_kl,
                    "ref_kl_final": a.ref_kl_final,
                    "ref_kl_mode": a.ref_kl_mode,
                    "critic_lr": critic_lr,
                    "actor_warmup": a.actor_warmup,
                    "ent_type": a.ent_type,
                    "ent_type_final": ent_type_final,
                    "ent_cond": a.ent_cond,
                    "ent_cond_final": ent_cond_final,
                    "fingerprint": sig,
                    "seed": a.seed,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                }
                if ref_model is not None:
                    ckpt_payload["ref_model"] = ref_model.state_dict()
                torch.save(ckpt_payload, tmp)
                os.replace(tmp, ckpt)


if __name__ == "__main__":
    main()
