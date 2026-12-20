"""Fast checks on synthetic observations. No game rollout or teacher required."""

import json
import random
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ash_core.tactical_schema import TACTICAL_DTYPE, unpack_tactical_binary_batch
from ash_sim.ai_env import NUM_ACTIONS, _action_mask, encode_action

from ws20.balance import Board, build, classify, select
from ws20.catalog import (
    CHESS_CATALOG,
    PLAIN_CHESS,
    ENEMY_CATALOG,
    ITEM_BOND_LUT,
    ITEM_CATALOG,
    VOCABS,
    catalog_id,
)
from ws20.compare import metrics
from ws20.model import (
    BOND_IDS,
    LOGIT_SOFT_CAP,
    PHASE_COLS,
    Policy,
    distribution,
    hierarchical_entropy,
    imitation_loss,
)
from ws20.pretrain import dataset
from ws20.tracker import PrepTracker
from ws20.train import (
    ROUND_SQ_SUM,
    Sample,
    active_bond_layers,
    adjust_kl_lr_mult,
    auxiliary_loss,
    auxiliary_targets,
    is_micro,
    policy_inputs,
    assault_boss_progress,
    board_quality,
    episode_gae,
    fixed_band_action,
    hidden_boss_progress,
    hidden_speed_bonus,
    play,
    policy_frames,
    remaining,
    round_clear_reward,
    round_potential,
    update,
)


class BalanceTests(unittest.TestCase):
    def test_realized_core_and_base_identity(self):
        r = {
            "active": {"A": 12, "B": 20, "side": 999},
            "layers": {"inactive": 900},
            "board": [{"id": "x"}, {"id": "elite"}, {"id": "summon"}],
        }
        names = {"x": "op", "elite": "op"}
        self.assertEqual(classify(r, ["A", "B", "inactive"], names), ("B", 20, ("op",)))
        self.assertEqual(classify(r, ["C"], names), ("none", 0, ("op",)))

    def test_round_balanced_waterfill_and_no_duplication(self):
        # Round-balanced water-fill: scarce core B must NOT truncate total budget or starve round quota.
        rows = [
            Board(i, 1 + (i % 3), "A" if i < 100 else "B", i, (str(i % 4),), list(range(9)))
            for i in range(106)
        ]
        result, report = select(rows, 150, random.Random(77), per_round=4, econ_frac=0.0)
        self.assertEqual(len(result), 150)
        self.assertEqual(report["by_round"], {"1": 50, "2": 50, "3": 50})
        self.assertGreater(report["selected"]["B"], 0)
        self.assertEqual(len(set(result)), len(result))
        self.assertEqual(select(rows, 150, random.Random(77), per_round=4, econ_frac=0.0)[0], result)

        # Economic-transition quota is NOT strangled by a rare core with few econ steps,
        # stays strictly deduplicated, and respects per-round non-upgrade headroom.
        erows = [
            Board(
                i,
                4 if i < 20 else 5,
                "A" if i < 38 else "B",
                i,
                (str(i % 3),),
                list(range(6)),
                econ_steps=(0, 1),
            )
            for i in range(40)
        ]
        eres, erep = select(erows, 80, random.Random(19), per_round=4, econ_frac=0.25)
        self.assertEqual(len(eres), 80)
        self.assertEqual(erep["econ_selected"], 20)
        self.assertEqual(erep["by_round"], {"4": 40, "5": 40})
        self.assertEqual(len(set(eres)), len(eres))

        # Round capacity accounting must match Stage 1+2 pools exactly even at econ_frac=0.
        urows = [
            Board(i, 4, "A", 1, ("u1",), list(range(10)), econ_steps=(0, 1, 2, 3))
            for i in range(10)
        ] + [Board(100 + i, 5, "A", 1, ("u1",), list(range(10))) for i in range(20)]
        ures, urep = select(urows, 140, random.Random(1), per_round=6, econ_frac=0.0)
        self.assertEqual(len(ures), 140)
        self.assertEqual(urep["by_round"], {"4": 70, "5": 70})

    def test_return(self):
        self.assertAlmostEqual(
            remaining(14, {"rounds_passed": 15, "assault_cleared": True}), 1.05
        )
        self.assertAlmostEqual(
            remaining(2, {"rounds_passed": 3, "assault_cleared": False}), 0.0
        )
        self.assertAlmostEqual(
            remaining(
                12,
                {"rounds_passed": 14, "assault_cleared": True},
                {5, 12, 14, 15},
                0.02,
            ),
            1.11,
        )

    def test_episode_gae_mc_equivalence_and_dual_lambda(self):
        dummy = np.zeros(TACTICAL_DTYPE.itemsize, dtype=np.uint8)
        # 2 steps in round 1, 1 step in round 2, 1 step in round 14 -> defeated at R14 with 50% boss prog.
        hist = [
            (dummy, 0, -1.0, 0.2, 1),
            (dummy, 0, -1.0, 0.3, 1),
            (dummy, 0, -1.0, 0.4, 2),
            (dummy, 0, -1.0, 0.5, 14),
        ]
        stats = {
            "rounds_passed": 13,
            "assault_cleared": False,
            "boss_pool_progress": 0.9,  # overridden by assault-specific boss_fights
            "boss_fights": {"assault": {"progress": 0.5}, "hidden": {"progress": 0.9}},
        }
        # lam=1.0 everywhere with zero shaping/lp/timeout must telescope to exact convex clear + assault boss.
        mc = episode_gae(
            hist,
            stats,
            timeout_cost=0.0,
            lam_prep=1.0,
            lam_round=1.0,
            win_bonus=5.0,
            boss_weight=2.0,
            round_clear_total=1.0,
            lp_loss_coef=0.0,
            shaping_scale=0.0,
        )
        r1 = round_clear_reward(1, 1.0, 1.0)
        r2_13 = sum(round_clear_reward(r, 1.0, 1.0) for r in range(2, 14))
        boss_term = 2.0 * 0.5
        self.assertAlmostEqual(mc[0][4], r1 + r2_13 + boss_term, places=5)
        self.assertAlmostEqual(mc[1][4], r1 + r2_13 + boss_term, places=5)
        self.assertAlmostEqual(mc[2][4], r2_13 + boss_term, places=5)
        self.assertAlmostEqual(mc[3][4], boss_term, places=5)

        # Dual-lambda: intra-round uses lam_prep=1.0, cross-round uses lam_round=0.5.
        dual = episode_gae(
            hist,
            stats,
            timeout_cost=0.0,
            lam_prep=1.0,
            lam_round=0.5,
            win_bonus=5.0,
            boss_weight=2.0,
            round_clear_total=1.0,
            lp_loss_coef=0.0,
            shaping_scale=0.0,
        )
        g3 = boss_term - 0.5
        g2 = (r2_13 + 0.5 - 0.4) + 0.5 * g3
        g1 = (r1 + 0.4 - 0.3) + 0.5 * g2
        g0 = (0.0 + 0.3 - 0.2) + 1.0 * g1
        self.assertAlmostEqual(dual[3][5], g3, places=5)
        self.assertAlmostEqual(dual[2][5], g2, places=5)
        self.assertAlmostEqual(dual[1][5], g1, places=5)
        self.assertAlmostEqual(dual[0][5], g0, places=5)

        # Cleared R14 without R15 ignores boss_weight and adds win_bonus + R14 clear.
        win = episode_gae(
            [(dummy, 0, -1.0, 0.1, 14)],
            {"rounds_passed": 15, "assault_cleared": True, "boss_pool_progress": 0.2},
            timeout_cost=0.0,
            lam_prep=1.0,
            lam_round=1.0,
            win_bonus=5.0,
            boss_weight=2.0,
            round_clear_total=1.0,
            lp_loss_coef=0.0,
            shaping_scale=0.0,
        )
        self.assertAlmostEqual(
            win[0][4], 5.0 + round_clear_reward(14, 1.0, 1.0), places=5
        )
        self.assertAlmostEqual(
            sum(round_clear_reward(r, 1.0, 1.0) for r in range(1, 15)), 1.0, places=6
        )
        self.assertEqual(ROUND_SQ_SUM, 1015)

        # R15 hidden boss hierarchy: win_bonus paid at R14 boundary; R15 step sees pure R15 outcome + speed.
        hist_r15 = [(dummy, 0, -1.0, 0.0, 14), (dummy, 0, -1.0, 0.0, 15)]
        st_h_fail = {
            "rounds_passed": 14,
            "assault_cleared": True,
            "hidden_reached": True,
            "hidden_cleared": False,
            "boss_fights": {"assault": {"progress": 1.0}, "hidden": {"progress": 0.5}},
        }
        st_h_slow = {
            "rounds_passed": 15,
            "assault_cleared": True,
            "hidden_reached": True,
            "hidden_cleared": True,
            "hidden_kill_s": 90.0,
            "boss_fights": {"assault": {"progress": 1.0}, "hidden": {"progress": 1.0}},
        }
        st_h_fast = {**st_h_slow, "hidden_kill_s": 30.0}
        out_fail = episode_gae(hist_r15, st_h_fail, timeout_cost=0.0, lam_prep=1.0, lam_round=1.0, shaping_scale=0.0)
        out_slow = episode_gae(hist_r15, st_h_slow, timeout_cost=0.0, lam_prep=1.0, lam_round=1.0, shaping_scale=0.0)
        out_fast = episode_gae(hist_r15, st_h_fast, timeout_cost=0.0, lam_prep=1.0, lam_round=1.0, shaping_scale=0.0)
        # R15 step return strictly ordered: fail (0.8*0.5=0.4) < slow (1.5+0.125) < fast (1.5+0.375).
        self.assertAlmostEqual(out_fail[1][4], 0.4, places=5)
        self.assertAlmostEqual(out_slow[1][4], 1.5 + hidden_speed_bonus(st_h_slow, 0.5, 120.0), places=5)
        self.assertAlmostEqual(out_fast[1][4], 1.5 + hidden_speed_bonus(st_h_fast, 0.5, 120.0), places=5)
        self.assertGreater(out_fast[1][4], out_slow[1][4])
        self.assertGreater(out_slow[1][4], out_fail[1][4])
        self.assertEqual(hidden_boss_progress(st_h_fail), 0.5)

    def test_reward_shaping_kill_ratio_lp_loss_and_step_weights(self):
        def make_frame(board_units, active_layers_val, inactive_layers_val=0.0):
            obs = np.zeros(1, dtype=TACTICAL_DTYPE)
            for idx, (tier, golden, is_chess) in enumerate(board_units):
                obs["unit_tokens"][0, 10 + idx, 2] = 1.0
                obs["unit_tokens"][0, 10 + idx, 4] = 1.0 if is_chess else 0.5
                obs["unit_tokens"][0, 10 + idx, 5] = tier / 6.0
                obs["unit_tokens"][0, 10 + idx, 6] = 1.0 if golden else 0.0
            obs["bond_mask"][0, 0] = 1
            obs["bond_tokens"][0, 0, 10] = 1.0  # active
            obs["bond_tokens"][0, 0, 3] = np.log1p(active_layers_val) / 5.0
            obs["bond_mask"][0, 1] = 1
            obs["bond_tokens"][0, 1, 10] = 0.0  # inactive -> ignored
            obs["bond_tokens"][0, 1, 3] = np.log1p(inactive_layers_val) / 5.0
            return obs.view(np.uint8).flatten().copy()

        f1 = make_frame([(1, False, True), (1, False, True), (5, True, False)], 12.0, 90.0)
        f2 = make_frame([(4, True, True)] * 4, 60.0, 120.0)
        f_combo = make_frame(
            [(5, True, True)] * 3 + [(2, False, True)] * 5, 450.0, 0.0
        )
        # Route-2 board_quality: 40% fill + 60% Top-3 carry (excludes tokens & doesn't penalize low-tier supports).
        self.assertAlmostEqual(
            board_quality(f1), 0.40 * (2 / 8) + 0.60 * (2.0 / 22.5), places=5
        )
        self.assertAlmostEqual(active_bond_layers(f1), 12.0, places=4)
        self.assertAlmostEqual(
            board_quality(f2), 0.40 * (4 / 8) + 0.60 * (18.0 / 22.5), places=5
        )
        self.assertAlmostEqual(board_quality(f_combo), 1.0, places=5)
        self.assertAlmostEqual(active_bond_layers(f2), 60.0, places=4)
        self.assertAlmostEqual(active_bond_layers(f_combo), 450.0, places=3)

        # Round 1 has 16 spam steps; Round 2 has 4 normal steps; died in Round 2.
        hist = [(f1, 0, -1.0, 0.0, 1)] * 16 + [(f2, 0, -1.0, 0.0, 2)] * 4
        bstats = {
            1: {"kill_ratio": 0.5, "lp_loss": 6},
            2: {"kill_ratio": 0.2, "lp_loss": 10},
        }
        out = episode_gae(
            hist,
            {"rounds_passed": 1, "assault_cleared": False, "boss_pool_progress": 0.0},
            timed_out={1},
            round_frames={1: f1, 2: f2},
            battle_stats=bstats,
            timeout_cost=0.01,
            lam_prep=1.0,
            lam_round=1.0,
            round_clear_total=0.5,
            lp_loss_coef=0.06,
            shaping_scale=1.0,
            board_potential_coef=0.12,
            layer_potential_coef=0.08,
            round_weight_cap=8.0,
        )
        # Round-balanced weights: R1 (16 steps) -> 8/16=0.5 each (sum 8.0); R2 (4 steps) -> 1.0 each (sum 4.0).
        self.assertAlmostEqual(out[0][6], 0.5, places=6)
        self.assertAlmostEqual(out[-1][6], 1.0, places=6)
        # PBRS telescopes exactly to round_potential(f2); R1 passed with kr=0.5; R2 failed (no clear); LP=16; 1 timeout.
        expected_total = (
            round_clear_reward(1, 0.5, 0.5)
            - 0.06 * (16.0 / 30.0)
            + round_potential(f2, 0.12, 0.08)
            - 0.01
        )
        self.assertAlmostEqual(out[0][4], expected_total, places=5)
        self.assertEqual(assault_boss_progress({"boss_pool_progress": 0.4}), 0.4)

    def test_supplementary_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [root / name for name in ("main", "rare", "high")]
            for seed, folder in enumerate(dirs, 1):
                folder.mkdir()
                manifest = {
                    "seeds": [seed],
                    "focus": ["unit"] if seed > 1 else [],
                    "cores": ["A"],
                    "sha256": {"rules": "same", "ws20/collect.py": str(seed)},
                }
                (folder / "manifest.json").write_text(json.dumps(manifest))
                action = {
                    "action": seed,
                    "label": "buy",
                    "r": 5,
                    "changed": False,
                    "timeout": False,
                    "learn": True,
                }
                game = {
                    "seed": seed,
                    "replay": False,
                    "target": None,
                    "samples": 1,
                    "stats": {"assault_cleared": True, "hidden_cleared": False},
                    "history": [action],
                    "rounds": [{"round": 5, "active": {"A": 1}, "board": []}],
                }
                (folder / f"{seed}.json").write_text(json.dumps(game))
                raw = np.zeros((1, TACTICAL_DTYPE.itemsize), dtype=np.uint8)
                np.savez(folder / f"{seed}.npz", frames=raw, labels=[[seed, 5, 0]])
            a, b, c = dirs
            payload = build(a, 100, 43, extra=[b, c])
            self.assertEqual(payload["report"]["counts"]["supplemental"], 2)
            index = root / "index.json"
            index.write_text(json.dumps(payload))
            _, labels = dataset(a, index, [b, c])
            self.assertEqual(sorted(labels[:, 0]), [1, 2, 3])
            cache = root / "index.cache.npz"
            f1, l1 = dataset(a, index, [b, c], cache=cache)
            self.assertTrue(cache.is_file())
            f2, l2 = dataset(a, index, [b, c], cache=cache)
            np.testing.assert_array_equal(f1, f2)
            np.testing.assert_array_equal(l1, l2)
            # Stale cache hash must be ignored and rebuilt cleanly.
            np.savez(
                cache,
                frames=np.ones_like(f1),
                labels=np.zeros_like(l1),
                index_sha256=np.array("stale"),
            )
            f3, l3 = dataset(a, index, [b, c], cache=cache)
            np.testing.assert_array_equal(f1, f3)
            np.testing.assert_array_equal(l1, l3)
            with self.assertRaisesRegex(ValueError, "supplementary"):
                dataset(a, index, [c, b])
            with self.assertRaisesRegex(ValueError, "supplementary"):
                build(a, 100, 43, extra=[b, b])
            manifest["sha256"]["rules"] = "changed"
            (c / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "mixed simulation inputs"):
                build(a, 100, 43, extra=[b, c])


class AblationTests(unittest.TestCase):
    def test_compare_separates_assault_entry_unlock_and_hidden_clear(self):
        games = [
            dict(rounds_passed=r, assault_cleared=r >= 14, hidden_reached=entered,
                 hidden_cleared=r == 15, timeouts=0, shop_levels={}, actions={})
            for r, entered in [(12, False), (13, False), (14, False), (14, True), (15, True)]
        ]
        self.assertEqual(metrics(games)[:5], (5, 4, 3, 2, 1))
        del games[0]["hidden_reached"]
        self.assertEqual(metrics(games)[:5], (5, 4, 3, "-", 1))

    @staticmethod
    def frame(tile=None, direction=1):
        obs = np.zeros(1, dtype=TACTICAL_DTYPE)
        o = obs[0]
        u = 0 if tile is None else 10
        o["unit_ids"][u] = min(PLAIN_CHESS)
        o["unit_mask"][u] = 1
        row = o["unit_tokens"][u]
        row[4] = 1
        o["primary_mask"][[37 + u, 63]] = 1
        o["place_tile_mask"][u, :7] = 1
        if tile is None:
            row[1] = 1
        else:
            row[2] = 1
            row[10] = tile / 8
            row[11 + direction] = 1
            o["global_vec"][19] = 1 / 8
            o["tile_tokens"][tile, 21] = 1
            o["primary_mask"][55] = 1
        return obs.view(np.uint8).flatten()

    def test_loop_exact_facing_and_bench_slot(self):
        tracker = PrepTracker(mask_loops=True)
        f = tracker.mask_frame(self.frame(2), 1)
        tracker.record(f, 1, encode_action(55))
        bench = tracker.mask_frame(self.frame(), 1)
        self.assertEqual(tracker.blocked, (encode_action(37, 2, 1),))
        tracker.record(bench, 1, encode_action(37, 2, 3))
        tracker.mask_frame(self.frame(2, 3), 1)
        self.assertIn(encode_action(55), tracker.blocked)
        self.assertIn(encode_action(47, 2, 1), tracker.blocked)
        tracker.mask_frame(self.frame(2, 3), 2)
        self.assertFalse(tracker.blocked)

    def test_detours_only_reachable_unoccupied_destinations(self):
        tracker = PrepTracker(mask_detours=True)
        f = tracker.mask_frame(self.frame(), 2)
        f.view(TACTICAL_DTYPE)[0]["place_tile_mask"][0, 5] = 0
        tracker.record(f, 2, encode_action(37, 2, 1))
        after = tracker.mask_frame(self.frame(2), 2)
        self.assertIn(encode_action(47, 3, 3), tracker.blocked)
        self.assertIn(encode_action(47, 2, 2), tracker.blocked)
        self.assertNotIn(encode_action(47, 5), tracker.blocked)
        self.assertNotIn(encode_action(55), tracker.blocked)
        tracker.record(after, 2, encode_action(6))
        tracker.mask_frame(self.frame(2), 2)
        self.assertFalse(tracker.blocked)

    def test_detour_preserves_swap_and_other_units(self):
        def pair(tile):
            frame = self.frame(tile)
            obs = frame.view(TACTICAL_DTYPE)[0]
            other = self.frame(4).view(TACTICAL_DTYPE)[0]
            obs["unit_tokens"][11] = other["unit_tokens"][10]
            obs["unit_ids"][11] = max(PLAIN_CHESS)
            obs["unit_mask"][11] = 1
            obs["global_vec"][19] = 2 / 8
            obs["tile_tokens"][4, 21] = 1
            obs["primary_mask"][48] = 1
            obs["place_tile_mask"][11, :7] = 1
            return frame

        tracker = PrepTracker(mask_detours=True)
        before = tracker.mask_frame(pair(1), 2)
        tracker.record(before, 2, encode_action(47, 2, 1))
        tracker.mask_frame(pair(2), 2)
        self.assertIn(encode_action(47, 3, 1), tracker.blocked)
        self.assertNotIn(encode_action(47, 4, 1), tracker.blocked)
        self.assertNotIn(encode_action(48, 3, 1), tracker.blocked)

    def test_audit_counts_without_changing_masks(self):
        tracker = PrepTracker(audit_masks=True)
        before = tracker.mask_frame(self.frame(), 1)
        tracker.record(before, 1, encode_action(37, 2, 1))
        after = tracker.mask_frame(self.frame(2), 1)
        self.assertFalse(tracker.blocked)
        tracker.record(after, 1, encode_action(55))
        tracker.mask_frame(self.frame(), 2)
        self.assertEqual(tracker.loop_actions, 1)

    def test_deploy_retreat_after_intervening_event_or_side_effect(self):
        for event in ("none", "shop", "equipment", "funds", "summon", "purchase"):
            tracker = PrepTracker(mask_loops=True)
            before = tracker.mask_frame(self.frame(), 1)
            tracker.record(before, 1, encode_action(37, 3, 1))
            after = self.frame(3)
            obs = after.view(TACTICAL_DTYPE)[0]
            if event == "shop":
                obs["shop_ids"][0] = 3
            if event == "equipment":
                obs["unit_item_ids"][10, 0] = 22
            if event == "funds":
                obs["global_vec"][10] = 0.2
            if event == "summon":
                obs["unit_mask"][0] = 1
                obs["unit_tokens"][0, 4] = 0.5
            if event == "purchase":
                tracker.record(tracker.mask_frame(after, 1), 1, encode_action(0))
            tracker.mask_frame(after, 1)
            self.assertEqual(encode_action(55) in tracker.blocked, event == "none", event)

    def test_actor_caps_and_round_labels_preserve_gae(self):
        macro = [encode_action(p) for p in (6, 0, 5, 7, 63, 64)]
        micro = [encode_action(37, 4, 1), encode_action(54, 35, 3), encode_action(62)] * 8
        self.assertFalse(is_micro(encode_action(36, 17)))
        self.assertTrue(all(is_micro(a) for a in micro))
        history = [(self.frame(), a, -1, 0.2, 1) for a in macro + micro]
        history.append((self.frame(), micro[0], -1, 0.3, 2))
        stats = dict(rounds_passed=1, assault_cleared=False)
        base = episode_gae(history, stats)
        split = episode_gae(history, stats, split_actor_weights=True, aux_heads=True)
        self.assertEqual([r[4:7] for r in base], [r[4:7] for r in split])
        self.assertAlmostEqual(sum(r.actor_weight for r in base[:-1]), 8)
        self.assertAlmostEqual(sum(r.actor_weight for r in split[:6]), 6)
        self.assertAlmostEqual(sum(r.actor_weight for r in split[6:-1]), 4)
        self.assertAlmostEqual(sum(r.aux_weight for r in split[:-1]), 1)
        self.assertEqual(split[-1].actor_weight, 1)
        self.assertEqual(split[-1].aux_weight, 1)
        self.assertTrue(all(r.aux is None for r in base))

    def test_auxiliary_targets_mask_missing_and_hidden(self):
        stats = dict(rounds_passed=15, assault_cleared=True,
                     boss_fights={"assault": {"progress": 1}, "hidden": {"progress": 0.1}})
        battle = {8: dict(kill_ratio=0.7, lp_loss=3)}
        self.assertEqual(auxiliary_targets(8, stats, battle), (0.7, 0.1, 0.5, 1, 1))
        targets = torch.tensor([auxiliary_targets(r, stats, battle) for r in (7, 8, 15)])
        pred = torch.zeros_like(targets, requires_grad=True)
        loss = auxiliary_loss(pred, targets, torch.ones(3))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(pred.grad[0, :2].abs().sum(), 0)
        self.assertEqual(pred.grad[2].abs().sum(), 0)
        self.assertTrue((pred.grad[1] != 0).all())


class PolicyTests(unittest.TestCase):
    def _env_from_obs(self, obs):
        return SimpleNamespace(
            unwrapped=SimpleNamespace(_frame=obs.view(np.uint8).flatten().copy())
        )

    def test_freeze_blocked_on_same_shop_and_empty_shop(self):
        obs = np.zeros(1, dtype=TACTICAL_DTYPE)
        obs["primary_mask"][0, [7, 63]] = 1
        obs["shop_mask"][0, 0] = 1
        obs["shop_ids"][0, 0] = 101
        raw = obs.view(np.uint8).flatten()

        tracker = PrepTracker()
        # Same shop after freeze -> blocked.
        tracker.record(raw, 2, encode_action(7))
        env_same = self._env_from_obs(obs)

        # Shop changed (bought/refreshed) -> allowed again.
        obs_changed = obs.copy()
        obs_changed["shop_ids"][0, 0] = 202
        env_changed = self._env_from_obs(obs_changed)

        # Next round -> allowed again.
        env_next_round = self._env_from_obs(obs)

        # Empty shop -> blocked even before freezing.
        obs_empty = obs.copy()
        obs_empty["shop_mask"][0, 0] = 0
        env_empty = self._env_from_obs(obs_empty)

        t2 = PrepTracker()
        t2.record(raw, 2, encode_action(7))
        t3 = PrepTracker()
        t3.record(raw, 2, encode_action(7))
        frames = policy_frames(
            [env_same, env_changed, env_next_round, env_empty],
            [0, 1, 2, 3],
            [{"round": 2}, {"round": 2}, {"round": 3}, {"round": 2}],
            [tracker, t2, t3, PrepTracker()],
        )
        primary = frames.view(TACTICAL_DTYPE).reshape(-1)["primary_mask"]
        self.assertEqual(primary[:, 7].tolist(), [0, 1, 1, 0])
        self.assertEqual(primary[:, 63].tolist(), [1, 1, 1, 1])

    def test_tracker_blocks_move_revisit_rotation_and_swap_loops(self):
        obs = np.zeros(1, dtype=TACTICAL_DTYPE)
        obs["primary_mask"][0, [37, 47, 48, 63]] = 1
        obs["place_tile_mask"][0, 0, [5, 6]] = 1
        obs["place_tile_mask"][0, 10, [5, 6, 7]] = 1
        obs["place_tile_mask"][0, 11, [5, 6, 7]] = 1
        # Bench slot 0 has id 300; board slot 0 at tile 5 (r=0,c=5) id 100; board slot 1 at tile 6 (r=0,c=6) id 200.
        obs["unit_ids"][0, 0] = 300
        obs["unit_ids"][0, 10] = 100
        obs["unit_ids"][0, 11] = 200
        obs["unit_tokens"][0, 10, 2] = 1.0
        obs["unit_tokens"][0, 10, 9] = 0.0
        obs["unit_tokens"][0, 10, 10] = 5 / 8.0
        obs["unit_tokens"][0, 11, 2] = 1.0
        obs["unit_tokens"][0, 11, 9] = 0.0
        obs["unit_tokens"][0, 11, 10] = 6 / 8.0
        obs["tile_tokens"][0, [5, 6], 21] = 1.0

        tracker = PrepTracker(max_moves_per_unit=2, max_bench_swaps=2, max_retreats=1)
        raw = obs.view(np.uint8).flatten()

        # In-place rotate board slot 0 at tile 5 -> cannot rotate in place again.
        tracker.record(raw, 4, encode_action(47, 5, 1))
        m1 = tracker.mask_frame(raw, 4).view(TACTICAL_DTYPE)[0]
        self.assertEqual(m1["place_tile_mask"][10, 5], 0)
        self.assertEqual(m1["place_tile_mask"][10, 6], 1)

        # Swap board slot 0 (tile 5) with board slot 1 (tile 6).
        tracker.record(raw, 4, encode_action(47, 6, 0))
        obs_after = obs.copy()
        obs_after["unit_tokens"][0, 10, 10] = 6 / 8.0
        obs_after["unit_tokens"][0, 11, 10] = 5 / 8.0
        raw_after = obs_after.view(np.uint8).flatten()
        m2 = tracker.mask_frame(raw_after, 4).view(TACTICAL_DTYPE)[0]
        # Unit 10 hit 2 moves -> all moves blocked; unit 11 moved once from 6 -> tile 6 revisit blocked.
        self.assertEqual(m2["primary_mask"][47], 0)
        self.assertEqual(m2["place_tile_mask"][11, 6], 0)
        self.assertEqual(m2["place_tile_mask"][11, 7], 1)

        # Bench slot 0 (id 300) swaps onto occupied tile 5 (evicting id 200).
        tracker.record(raw_after, 4, encode_action(37, 5, 0))
        obs_swap = obs_after.copy()
        obs_swap["unit_ids"][0, 0] = 200
        obs_swap["unit_ids"][0, 11] = 300
        obs_swap["place_tile_mask"][0, 0, [5, 7]] = 1
        m3 = tracker.mask_frame(obs_swap.view(np.uint8).flatten(), 4).view(
            TACTICAL_DTYPE
        )[0]
        # Evicted id 200 cannot swap right back onto tile 5, but deploying to empty tile 7 stays legal.
        self.assertEqual(m3["place_tile_mask"][0, 5], 0)
        self.assertEqual(m3["place_tile_mask"][0, 7], 1)

        # Retreat cap & safety fallback when only masked actions + USE_COMMAND exist.
        tracker.record(raw_after, 4, encode_action(55))
        obs_retreat = obs_after.copy()
        obs_retreat["primary_mask"][0, :] = 0
        obs_retreat["primary_mask"][0, [31, 55, 63]] = 1
        m4 = tracker.mask_frame(obs_retreat.view(np.uint8).flatten(), 4).view(
            TACTICAL_DTYPE
        )[0]
        self.assertEqual(m4["primary_mask"][55], 0)
        self.assertEqual(m4["primary_mask"][63], 1)

        # If READY were absent and only retreat + USE_COMMAND remained, fallback preserves retreat.
        obs_only = obs_retreat.copy()
        obs_only["primary_mask"][0, 63] = 0
        m5 = tracker.mask_frame(obs_only.view(np.uint8).flatten(), 4).view(
            TACTICAL_DTYPE
        )[0]
        self.assertEqual(m5["primary_mask"][55], 1)

    def test_global_ids_distinguish_slots_and_context_ignores_hidden_prep_steps(self):
        vis = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "gym/src/ash_core/tactical_visibility.json"
            ).read_text("utf8")
        )
        hidden = set(vis["hidden_columns"]["global_vec"]) | {29}
        self.assertTrue(set(PHASE_COLS).isdisjoint(hidden))
        self.assertEqual(len(PHASE_COLS), len(set(PHASE_COLS)))
        for col in (12, 32, 33, 34, 54):
            self.assertIn(col, PHASE_COLS)

        x1 = {k: v.clone() for k, v in self.x.items()}
        x1["global_ids"][0, 0] = 10
        x1["global_ids"][0, 2] = 20
        x2 = {k: v.clone() for k, v in x1.items()}
        x2["global_ids"][0, 0] = 20
        x2["global_ids"][0, 2] = 10
        j1, k1, v1, _, _ = self.model(x1)
        j2, k2, v2, _, _ = self.model(x2)
        self.assertFalse(torch.allclose(v1, v2))

    def test_exact_catalog_vocab_luts_and_fixed_band(self):
        # Zero-collision exact IDs eliminate all previous hash collisions (chess, items, tokens).
        c1, c2 = catalog_id("chess", "chess_char_1_16_a"), catalog_id("chess", "chess_char_4_24_a")
        self.assertNotEqual(c1, c2)
        self.assertGreaterEqual(c1, 2)
        self.assertFalse(torch.equal(CHESS_CATALOG[c1], CHESS_CATALOG[c2]))

        # Previously colliding items now have distinct IDs and exact bond LUTs.
        i_vic = catalog_id("item", "chess_item_1_01_e_b")
        i_heart = catalog_id("item", "chess_item_6_09_e_a")
        self.assertNotEqual(i_vic, i_heart)
        self.assertGreater(ITEM_BOND_LUT[i_vic].sum().item(), 0.0)
        self.assertEqual(ITEM_BOND_LUT[i_heart].sum().item(), 0.0)
        self.assertFalse(torch.equal(ITEM_CATALOG[i_vic], ITEM_CATALOG[i_heart]))
        self.assertNotEqual(
            catalog_id("item", "chess_item_2_02_e_a"),
            catalog_id("item", "chess_item_2_08_e_a"),
        )
        self.assertNotEqual(
            catalog_id("item", "chess_item_4_02_e_a"),
            catalog_id("item", "chess_item_4_08_e_a"),
        )
        self.assertEqual(len(BOND_IDS), 26)

        # Shop card receives live bond_tokens context for its own exact bonds.
        x_a = {k: v.clone() for k, v in self.x.items()}
        x_a["shop_mask"][0, 1] = 1
        x_a["shop_tokens"][0, 1, 1] = 1.0  # chess
        x_a["shop_tokens"][0, 1, 4] = 1.0 / 6.0  # tier 1
        x_a["shop_ids"][0, 1] = c1
        own_bonds = torch.nonzero(self.model.chess_bond_lut[c1]).flatten().tolist()
        self.assertTrue(len(own_bonds) > 0)
        x_b = {k: v.clone() for k, v in x_a.items()}
        x_b["bond_mask"][0, own_bonds[0]] = 1
        x_b["bond_tokens"][0, own_bonds[0], 3] = 1.5
        j_a, _, _, _, _ = self.model(x_a)
        j_b, _, _, _, _ = self.model(x_b)
        self.assertFalse(torch.allclose(j_a[0], j_b[0]))

        # MuMu loadout.json skill & module overrides are reflected in CHESS_CATALOG.
        # chess_char_1_07_a (GreyThroat) uses S1 (spCost=5, dur=0 instant) instead of default S2 (spCost=37, dur=16).
        gt = CHESS_CATALOG[catalog_id("chess", "chess_char_1_07_a")]
        self.assertAlmostEqual(gt[13].item(), 5.0 / 60.0, places=5)
        self.assertAlmostEqual(gt[18].item(), 1.0, places=5)  # is_inst_sk
        # chess_char_1_06_a (Matterhorn) module adds +1 blockCnt (3 -> 4 => 4/4=1.0).
        mh = CHESS_CATALOG[catalog_id("chess", "chess_char_1_06_a")]
        self.assertAlmostEqual(mh[35].item(), 1.0, places=5)
        # chess_char_6_17_a (Dusk) module expands attack range from 9 tiles to 10 tiles.
        dusk = CHESS_CATALOG[catalog_id("chess", "chess_char_6_17_a")]
        self.assertAlmostEqual(dusk[0].item() * 20.0, 10.0, places=5)

        # Enemy catalog static features (acTypes/range/immunities) are populated and non-zero.
        self.assertGreater(ENEMY_CATALOG[2:].abs().sum().item(), 0.0)
        self.assertEqual(len(VOCABS["chess"]), 156)
        self.assertEqual(len(VOCABS["item"]), 116)

        # Fixed blank band action selection during BAND_DRAFT vs None in PREP.
        obs = np.zeros(1, dtype=TACTICAL_DTYPE)
        obs["global_vec"][0, 4] = 1.0  # BAND_DRAFT
        obs["primary_mask"][0, 64 + 7] = 1
        obs["choice_ids"][0, 7] = catalog_id("band", "band_transfer")
        raw_band = obs.view(np.uint8).flatten()
        self.assertEqual(
            fixed_band_action(raw_band, catalog_id("band", "band_transfer")),
            encode_action(64 + 7),
        )
        obs["global_vec"][0, 4] = 0.0
        obs["global_vec"][0, 6] = 1.0  # PREP
        self.assertIsNone(
            fixed_band_action(obs.view(np.uint8).flatten(), catalog_id("band", "band_transfer"))
        )

    def test_plan_a_visible_encoding_and_hidden_invariants(self):
        from ash_sim.ai_env import StrongholdEnv

        vis = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "gym/src/ash_core/tactical_visibility.json"
            ).read_text("utf8")
        )
        with StrongholdEnv("solo", command_actions=False) as env:
            obs, _ = env.reset(seed=20261220)
            frame = env.unwrapped._frame.copy()
            forced = fixed_band_action(frame, catalog_id("band", "band_transfer"))
            self.assertIsNotNone(forced)
            obs, _, done, truncated, info = env.step(forced)
            self.assertFalse(done or truncated)
            self.assertTrue(info["exec_ok"])
            rec = env.unwrapped._frame.view(TACTICAL_DTYPE)[0]

            # Public match-start info: banned bonds, special enemy types, assault boss ID.
            self.assertGreater(rec["bond_tokens"][:, 7].sum(), 0.0)
            self.assertEqual(int(round(float(rec["global_vec"][36:44].sum()))), 2)
            self.assertGreaterEqual(int(rec["global_ids"][1]), 2)
            # Shop pool remaining populated for visible slots.
            shop_m = rec["shop_mask"].astype(bool)
            self.assertTrue(shop_m.any())
            self.assertTrue((rec["shop_tokens"][shop_m, 23] > 0.0).all())
            # Wave counts and gate coordinates populated (not collapsed to 1 / 0).
            wave_m = rec["wave_mask"].astype(bool)
            self.assertTrue(wave_m.any())
            self.assertGreater(float(rec["global_vec"][44] * 40.0), float(wave_m.sum()))
            self.assertTrue((rec["wave_tokens"][wave_m, 14] > 0.0).all())
            self.assertTrue((rec["wave_tokens"][wave_m, 15] > 0.0).all())
            # Static ground route populated on tile_tokens[14, 16, 18].
            self.assertTrue((rec["tile_tokens"][:, 14] > 0.0).any())
            self.assertTrue((rec["tile_tokens"][:, 16] > 0.0).any())
            self.assertTrue((rec["tile_tokens"][:, 18] > 0.0).any())
            # Hidden columns remain strictly zero (no wave.spawns timing/bounty or cmd/teammate leak).
            for name, cols in vis["hidden_columns"].items():
                if cols:
                    self.assertEqual(float(np.abs(rec[name][..., cols]).max()), 0.0, name)
            self.assertEqual(int(rec["global_ids"][3]), 0)

    def test_mask_replay_and_aux_only_warmup(self):
        device = torch.device("cpu")
        net = Policy(width=24, layers=1, heads=3, aux_heads=True)
        net.load_weights(self.model.state_dict())
        self.model.load_weights(net.state_dict())
        bad = dict(self.model.state_dict())
        del bad["types.weight"]
        with self.assertRaises(RuntimeError):
            net.load_weights(bad)
        raw = self.raw.view(np.uint8).reshape(3, -1)
        # The middle row has a single option, which must survive the fallback.
        blocked = [(encode_action(5),), (encode_action(63),), (encode_action(54, 35, 1),)]
        x = policy_inputs(raw, device, blocked)
        with torch.no_grad():
            result = net(x)
            for a, b in zip(result, self.model(x)):
                self.assertTrue(torch.equal(a, b))
            joint, _, values, legal, _ = result
        self.assertFalse(legal[0, encode_action(5)])
        self.assertTrue(legal[1, encode_action(63)])
        self.assertFalse(legal[2, encode_action(54, 35, 1)])
        self.assertTrue(legal[2, encode_action(54, 35, 2)])
        actions = [encode_action(p) for p in (63, 63, 56)]
        records = [
            Sample(raw[i], a, joint[i, a].item(), values[i].item(), 0.5, float(i),
                   blocked=blocked[i], actor_weight=0.25 + i, aux=(1, 0, 0.5, 0, 0), aux_weight=1)
            for i, a in enumerate(actions)
        ]
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        metrics = update(net, device, torch.optim.AdamW(net.parameters(), lr=1e-3),
                         records, 3, epochs=1, critic_only=True, aux_coef=0.1)
        self.assertGreater(metrics["aux_loss"], 0)
        self.assertAlmostEqual(metrics["kl"], 0, places=5)
        for k, p in net.named_parameters():
            if k.startswith("value.aux."):
                self.assertFalse(torch.equal(p, before[k]), k)
            elif not k.startswith("value."):
                self.assertTrue(torch.equal(p, before[k]), k)

    def test_actor_weights_do_not_change_critic_entropy_or_kl(self):
        raw = self.raw.view(np.uint8).reshape(3, -1)
        with torch.no_grad():
            joint, _, values, _, _ = self.model(self.x)
        actions = [encode_action(p) for p in (63, 63, 56)]
        records = [
            Sample(raw[i], a, joint[i, a].item(), values[i].item(), i + 0.5, i - 1.0)
            for i, a in enumerate(actions)
        ]
        ref = Policy(width=24, layers=1, heads=3)
        def measure(samples):
            return update(self.model, torch.device("cpu"),
                          torch.optim.SGD(self.model.parameters(), lr=0),
                          samples, 3, epochs=1, ref_model=ref, ref_kl_coef=0.01)
        base = measure(records)
        split = measure([r._replace(actor_weight=0.1 if i == 2 else 1)
                         for i, r in enumerate(records)])
        for name in ("ev", "value", "kl", "ref_kl", "entropy_type", "entropy_cond"):
            self.assertAlmostEqual(base[name], split[name], places=5, msg=name)

    def test_weighted_ppo_update_and_ref_kl(self):
        dev = torch.device("cpu")
        self.raw["global_vec"][:, 6] = 1.0  # mark as prep frames for ref_kl
        self.x = unpack_tactical_binary_batch(
            self.raw.view(np.uint8).reshape(3, -1), dev
        )
        ref_model = Policy(width=24, layers=1, heads=3).to(dev)
        ref_model.load_state_dict(self.model.state_dict())
        ref_model.requires_grad_(False)
        ref_before = [p.clone() for p in ref_model.parameters()]

        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        raw = self.raw.view(np.uint8).reshape(3, -1)
        with torch.no_grad():
            joint, _, vals, _, _ = self.model(self.x)
        acts = [encode_action(63), encode_action(63), encode_action(56)]
        old = [joint[i, a].item() for i, a in enumerate(acts)]
        weights = [0.25, 1.0, 0.5]
        # Include a large win-spike return (10.0) to verify Huber critic stability.
        rets = [0.1, 0.4, 10.0]
        records = [
            (raw[i], acts[i], old[i], vals[i].item(), rets[i], rets[i] - vals[i].item(), weights[i])
            for i in range(3)
        ]
        m = update(
            self.model,
            dev,
            opt,
            records,
            batch_size=3,
            epochs=2,
            ref_model=ref_model,
            ref_kl_coef=0.05,
            ref_kl_mode="joint",
        )
        self.assertFalse(m["critic_only"])
        self.assertTrue(
            all(np.isfinite(m[k]) for k in ("policy", "value", "kl", "ev", "ref_kl"))
        )
        self.assertGreaterEqual(m["ref_kl"], -1e-6)
        for p0, p1 in zip(ref_before, ref_model.parameters()):
            self.assertTrue(torch.equal(p0, p1))
        # Also verify macro-only kind mode stays functional.
        with torch.no_grad():
            joint2, _, vals2, _, _ = self.model(self.x)
        recs2 = [
            (raw[i], acts[i], joint2[i, acts[i]].item(), vals2[i].item(), rets[i], rets[i] - vals2[i].item(), weights[i])
            for i in range(3)
        ]
        m_kind = update(
            self.model,
            dev,
            opt,
            recs2,
            batch_size=3,
            epochs=1,
            ref_model=ref_model,
            ref_kl_coef=0.05,
            ref_kl_mode="kind",
        )
        self.assertGreaterEqual(m_kind["ref_kl"], -1e-6)

    def test_hierarchical_entropy_has_no_type_bias(self):
        self.model.zero_grad(set_to_none=True)
        joint, kind, _, legal, groups = self.model(self.x)
        ent_type, ent_cond = hierarchical_entropy(joint, kind, legal, groups)
        self.assertTrue(torch.isfinite(ent_type) and 0.0 <= ent_type.item() <= 1.0001)
        self.assertTrue(torch.isfinite(ent_cond) and 0.0 <= ent_cond.item() <= 1.0001)
        ent_cond.backward()
        for p in (*self.model.types.parameters(), *self.model.context.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.allclose(p.grad, torch.zeros_like(p.grad), atol=1e-7))

    def test_critic_warmup_freezes_actor_and_trunk(self):
        dev = torch.device("cpu")
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        raw = self.raw.view(np.uint8).reshape(3, -1)
        with torch.no_grad():
            joint, _, vals, _, _ = self.model(self.x)
        acts = [encode_action(63), encode_action(63), encode_action(56)]
        old = [joint[i, a].item() for i, a in enumerate(acts)]
        records = [
            (raw[i], acts[i], old[i], vals[i].item(), 1.5, 1.5 - vals[i].item())
            for i in range(3)
        ]
        before_actor = [p.clone() for p in self.model.types.parameters()]
        before_val = [p.clone() for p in self.model.value.parameters()]
        m = update(
            self.model,
            dev,
            opt,
            records,
            batch_size=3,
            epochs=2,
            critic_only=True,
        )
        self.assertTrue(m["critic_only"])
        self.assertEqual(m["epochs"], 2)
        for p0, p1 in zip(before_actor, self.model.types.parameters()):
            self.assertTrue(torch.equal(p0, p1))
        self.assertTrue(
            any(not torch.equal(p0, p1) for p0, p1 in zip(before_val, self.model.value.parameters()))
        )
        # Ensure all parameters are unfrozen afterward.
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))

    def setUp(self):
        torch.manual_seed(11)
        self.model = Policy(width=24, layers=1, heads=3)
        self.raw = np.zeros(3, dtype=TACTICAL_DTYPE)
        self.raw["primary_mask"][0, [1, 5, 31, 32, 37, 63, 127]] = 1
        self.raw["place_tile_mask"][0, 0] = 1
        self.raw["equip_target_mask"][0, 0, [0, 15]] = 1
        self.raw["primary_mask"][1, 63] = 1
        self.raw["primary_mask"][2, [36, 54, 56, 64]] = 1
        self.raw["place_tile_mask"][2, 17, 35] = 1
        self.raw["equip_target_mask"][2, 4, 17] = 1
        self.x = unpack_tactical_binary_batch(
            self.raw.view(np.uint8).reshape(3, -1), torch.device("cpu")
        )

    def test_temperature_scales_both_levels_after_soft_cap(self):
        types = torch.tensor([[0., 3., 99.]], requires_grad=True)
        flat = torch.tensor([[1., 12., 5., 20.]], requires_grad=True)
        groups = torch.tensor([[0, 0, 1, 2]])
        legal = torch.tensor([[True, True, True, False]])
        base, kinds = distribution(types, flat, legal, groups, soft_cap=2.)
        joint, cold = distribution(types, flat, legal, groups, soft_cap=2., temperature=0.65)
        # The singleton action's type probability must not depend on the size
        # or entropy of the other type. A single softmax(joint / T) fails here.
        torch.testing.assert_close(cold.exp(), (kinds / 0.65).softmax(1))
        torch.testing.assert_close(joint[:, :2].softmax(1), (base[:, :2] / 0.65).softmax(1))
        torch.testing.assert_close(joint[:, 2], cold[:, 1])
        torch.testing.assert_close(joint.exp().sum(1), torch.ones(1))
        self.assertEqual(joint.exp()[0, 3].item(), 0.)
        (-joint[0, 0]).backward()
        for logits in (types, flat):
            self.assertTrue(torch.isfinite(logits.grad).all())
        for temp in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                distribution(types, flat, legal, groups, temperature=temp)

    def test_temperature_rollout_replay_and_reference(self):
        dev = torch.device("cpu")
        self.raw["global_vec"][:, 6] = 1
        env = self._env_from_obs(self.raw[0:1])
        env.reset = lambda seed: (None, {"round": 1})
        info = dict(exec_ok=True, prep_timed_out=False, rounds_passed=0,
                    assault_cleared=False, hidden_reached=False, hidden_cleared=False,
                    hidden_kill_s=None)
        env.step = lambda a: (None, 0., True, False, info)
        ref = Policy(width=24, layers=1, heads=3)
        ref.load_state_dict(self.model.state_dict())
        with ThreadPoolExecutor(max_workers=1) as pool:
            def collect(greedy):
                records, _ = play(self.model, dev, [env], [11], pool, greedy=greedy,
                                  fixed_band=None, policy_temperature=0.65)
                return records[0]
            sample, greedy = collect(False), collect(True)
        x = policy_inputs(np.stack([sample.frame]), dev, [sample.blocked])
        with torch.no_grad():
            default, kinds, _, _, groups = self.model(x)
            cold = self.model(x, temperature=0.65)[0]
        self.assertFalse(torch.allclose(cold.exp(), default.exp()))
        self.assertAlmostEqual(sample.old, cold[0, sample.action].item(), places=5)
        self.assertEqual(greedy.action, self.model.greedy(default, kinds, groups).item())
        self.assertAlmostEqual(greedy.old, default[0, greedy.action].item(), places=5)
        metrics = update(self.model, dev, torch.optim.SGD(self.model.parameters(), lr=0),
                         [sample], 1, epochs=1, ref_model=ref, ref_kl_coef=0.04,
                         policy_temperature=0.65)
        self.assertAlmostEqual(metrics["kl"], 0., places=6)
        self.assertAlmostEqual(metrics["ref_kl"], 0., places=6)

    def test_flat_alignment_and_gradient(self):
        logp, kind, _, mask, groups = self.model(self.x)
        self.assertEqual(logp.shape, (3, NUM_ACTIONS))
        for i, row in enumerate(self.raw):
            target = _action_mask(row)
            target[31] = 0
            np.testing.assert_array_equal(mask[i], target)
        self.assertTrue(torch.allclose(logp.exp().sum(1), torch.ones(3)))
        self.assertTrue((logp.exp()[~mask] == 0).all())
        self.assertEqual(
            self.model.greedy(logp, kind, groups)[1].item(), encode_action(63)
        )
        acts = torch.tensor(
            [encode_action(37, 3, 1), encode_action(63), encode_action(54, 35, 3)]
        )
        loss = imitation_loss(logp, acts, torch.tensor([True, False, False]))
        self.assertAlmostEqual(
            loss.item(), -(kind[0, 8] + logp[2, acts[2]]).item() / 3, places=5
        )
        loss.backward()
        for p in self.model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_greedy_picks_type_before_move(self):
        joint, kind, _, _, groups = self.model(self.x)
        kind[0, 8] = 10
        self.assertIn(self.model.greedy(joint, kind, groups)[0].item(), range(122, 266))

    def test_swap_is_not_a_deployment(self):
        self.x["tile_tokens"][0, 7, 21] = 1
        joint, kind, _, mask, groups = self.model(self.x)
        swap = encode_action(37, 7, 2)
        deploy = encode_action(37, 8, 2)
        self.assertTrue(mask[0, swap])
        self.assertEqual(groups[0, swap], 9)
        self.assertEqual(groups[0, deploy], 8)
        loss = imitation_loss(
            joint[:1], torch.tensor([deploy]), torch.tensor([True]), groups=groups[:1]
        )
        self.assertAlmostEqual(loss.item(), -kind[0, 8].item(), places=5)
        self.assertTrue(torch.allclose(joint.exp().sum(1), torch.ones(3)))

    def test_only_unchanged_tile_and_facing_are_removed(self):
        unit = self.x["unit_tokens"][2, 17]
        unit[2] = unit[9] = unit[10] = unit[14] = 1
        _, _, _, mask, _ = self.model(self.x)
        self.assertFalse(mask[2, encode_action(54, 35, 3)])
        for d in range(3):
            self.assertTrue(mask[2, encode_action(54, 35, d)])

    def test_layout_type_counted_once(self):
        logp, kind, _, _, _ = self.model(self.x)
        action = torch.tensor([encode_action(54, 35, 0)])
        field = torch.tensor([False])
        self.assertEqual(self.model.groups[action].item(), 9)
        exact = imitation_loss(logp[2:], action, field)
        weighted = imitation_loss(logp[2:], action, field, kind[2:], torch.tensor([4]))
        self.assertAlmostEqual(
            (exact - weighted).item(), -0.75 * kind[2, 9].item(), places=5
        )

    def test_distribution_gradient_and_soft_cap_stability(self):
        # Test both uncapped (verifying clamp_min bug fix) and default centered soft_cap.
        for cap in (0.0, LOGIT_SOFT_CAP):
            types = torch.tensor(
                [[0.5, -0.5], [1.0, 0.0], [1001.0, 1000.0]],
                dtype=torch.float32,
                requires_grad=True,
            )
            logits = torch.tensor(
                [
                    [5.0, -3.0, 1.0, 2.0],       # grp 0: 1 legal; grp 1: empty
                    [50.0, 0.0, 100.0, 0.0],     # grp 0 & 1: huge gap (sums == 1.0)
                    [1001.0, 1000.0, -500.0, -501.0],  # huge constant offsets
                ],
                dtype=torch.float32,
                requires_grad=True,
            )
            legal = torch.tensor(
                [
                    [True, False, False, False],
                    [True, True, True, True],
                    [True, True, True, True],
                ]
            )
            groups = torch.tensor([[0, 0, 1, 1]]).expand(3, 4)
            joint, kind = distribution(types, logits, legal, groups, soft_cap=cap)
            self.assertTrue(torch.isfinite(joint[legal]).all())
            self.assertTrue(torch.allclose(joint.exp().sum(1), torch.ones(3), atol=1e-5))
            if cap > 0:
                # Centered soft-cap bounds conditional spread to <= 2*cap (+ log K).
                cond = joint - kind.gather(1, groups)
                self.assertGreater(cond[legal].min().item(), -(2.0 * cap + 5.0))
            loss = -(joint[0, 0] + joint[1, 0] + joint[1, 2] + joint[2, 0] + joint[2, 3])
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertTrue(torch.isfinite(types.grad).all())
            # 1-legal-action group must have exact 0 gradient (no clamp_min phantom grad).
            self.assertEqual(logits.grad[0, 0].item(), 0.0)
            # Confident winners (sums == 1.0) must NOT receive -1.0 phantom gradient.
            self.assertAlmostEqual(logits.grad[1, 0].item(), 0.0, places=5)
            self.assertAlmostEqual(logits.grad[1, 2].item(), 0.0, places=5)
            # Shift-invariance: gradients within every group must sum to 0.
            self.assertAlmostEqual(logits.grad[2, :2].sum().item(), 0.0, places=5)
            self.assertAlmostEqual(logits.grad[2, 2:].sum().item(), 0.0, places=5)

        # Verify exact shift invariance under centered soft-cap (adding +600 leaves outputs unchanged).
        t0 = torch.tensor([[0.2, -0.3]])
        l0 = torch.tensor([[1.2, 0.4, -0.8, 0.1]])
        l_shifted = torch.tensor([[601.2, 600.4, 599.2, 600.1]])
        legal = torch.ones(1, 4, dtype=torch.bool)
        groups = torch.tensor([[0, 0, 1, 1]])
        j0, k0 = distribution(t0, l0, legal, groups, soft_cap=LOGIT_SOFT_CAP)
        j1, k1 = distribution(t0 + 500.0, l_shifted, legal, groups, soft_cap=LOGIT_SOFT_CAP)
        self.assertTrue(torch.allclose(j0, j1, atol=1e-4))
        self.assertTrue(torch.allclose(k0, k1, atol=1e-4))

    def test_fp32_heads_and_bilinear_qk_norm(self):
        for head in self.model.single.values():
            self.assertIsNone(head.bias)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            joint, kind, value, _, _ = self.model(self.x)
        self.assertEqual(joint.dtype, torch.float32)
        self.assertEqual(kind.dtype, torch.float32)
        self.assertEqual(value.dtype, torch.float32)

        # Scaling bilinear projection weights + biases uniformly must leave RMSNorm dot products invariant.
        with torch.no_grad():
            j_before, _, _, _, _ = self.model(self.x)
            for layer in (self.model.equip, self.model.wearer, self.model.mover, self.model.tile_dir):
                layer.weight.mul_(10.0)
                layer.bias.mul_(10.0)
            j_after, _, _, _, _ = self.model(self.x)
        self.assertTrue(torch.allclose(j_before, j_after, atol=1e-4))

    def test_ppo_pre_step_kl_stop_and_kl_lr_brake(self):
        dev = torch.device("cpu")
        self.raw["global_vec"][:, 6] = 1.0
        self.x = unpack_tactical_binary_batch(
            self.raw.view(np.uint8).reshape(3, -1), dev
        )
        raw = self.raw.view(np.uint8).reshape(3, -1)
        with torch.no_grad():
            joint, _, vals, _, _ = self.model(self.x)
        acts = [encode_action(63), encode_action(63), encode_action(56)]
        # Build 6 samples (3 minibatches of size 2); make the 3rd minibatch have a huge
        # old-logp mismatch so it trips hard KL stop at j=2 BEFORE optimizer.step().
        records = []
        for idx in range(6):
            r_i = idx % 3
            a = acts[r_i]
            old_lp = joint[r_i, a].item()
            records.append(Sample(raw[r_i], a, old_lp, vals[r_i].item(), 1.0, 0.5))

        opt = torch.optim.SGD(self.model.parameters(), lr=0.05)
        # Normal run with generous target_kl runs all 3 minibatches x 2 epochs = 6 steps.
        m_full = update(self.model, dev, opt, records, batch_size=2, epochs=2, target_kl=10.0)
        self.assertEqual(m_full["opt_steps"], 6)
        self.assertAlmostEqual(m_full["effective_epochs"], 2.0, places=4)
        self.assertEqual(m_full["early_stop_reason"], "none")

        # Now use a tiny target_kl so j=2 (or ep=1) trips pre-step hard KL stop cleanly.
        with torch.no_grad():
            joint2, _, vals2, _, _ = self.model(self.x)
        records2 = [
            Sample(raw[i % 3], acts[i % 3], joint2[i % 3, acts[i % 3]].item(), vals2[i % 3].item(), 1.0, float(i - 2.5))
            for i in range(6)
        ]
        # Force big lr so after j=0,1 update, j=2 has approx_kl > 4 * 1e-6 and is skipped.
        opt_hot = torch.optim.SGD(self.model.parameters(), lr=0.5)
        m_stop = update(self.model, dev, opt_hot, records2, batch_size=2, epochs=2, target_kl=1e-6)
        self.assertLess(m_stop["opt_steps"], 6)
        self.assertEqual(m_stop["early_stop_reason"], "minibatch_kl")
        self.assertGreater(m_stop["kl_max"], 4e-6)

        # Verify SpireNet-style KL-driven LR brake transitions & bounds.
        self.assertAlmostEqual(
            adjust_kl_lr_mult(1.0, {"early_stop_reason": "minibatch_kl", "kl": 0.01}, 0.015), 0.75
        )
        self.assertAlmostEqual(
            adjust_kl_lr_mult(1.0, {"early_stop_reason": "epoch_kl", "kl": 0.016}, 0.015), 0.90
        )
        self.assertAlmostEqual(
            adjust_kl_lr_mult(1.0, {"early_stop_reason": "none", "kl": 0.004}, 0.015), 1.05
        )
        self.assertAlmostEqual(
            adjust_kl_lr_mult(0.22, {"early_stop_reason": "minibatch_kl", "kl": 0.1}, 0.015, min_mult=0.2), 0.2
        )
        self.assertAlmostEqual(
            adjust_kl_lr_mult(1.48, {"early_stop_reason": "none", "kl": 0.001}, 0.015, max_mult=1.5), 1.5
        )


if __name__ == "__main__":
    unittest.main()
