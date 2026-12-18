"""Fast checks on synthetic observations. No game rollout or teacher required."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ash_core.tactical_schema import TACTICAL_DTYPE, unpack_tactical_binary_batch
from ash_sim.ai_env import NUM_ACTIONS, _action_mask, encode_action

from ws20.balance import Board, build, classify, select
from ws20.catalog import (
    CHESS_CATALOG,
    ENEMY_CATALOG,
    ITEM_BOND_LUT,
    ITEM_CATALOG,
    VOCABS,
    catalog_id,
)
from ws20.model import (
    BOND_IDS,
    PHASE_COLS,
    Policy,
    hierarchical_entropy,
    imitation_loss,
)
from ws20.pretrain import dataset
from ws20.tracker import PrepTracker
from ws20.train import (
    ROUND_SQ_SUM,
    active_bond_layers,
    assault_boss_progress,
    board_quality,
    episode_gae,
    fixed_band_action,
    hidden_boss_progress,
    hidden_speed_bonus,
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
            obs["bond_tokens"][0, 0, 3] = active_layers_val / 60.0
            obs["bond_mask"][0, 1] = 1
            obs["bond_tokens"][0, 1, 10] = 0.0  # inactive -> ignored
            obs["bond_tokens"][0, 1, 3] = inactive_layers_val / 60.0
            return obs.view(np.uint8).flatten().copy()

        f1 = make_frame([(1, False, True), (1, False, True), (5, True, False)], 12.0, 90.0)
        f2 = make_frame([(4, True, True)] * 4, 60.0, 120.0)
        f_combo = make_frame(
            [(5, True, True)] * 3 + [(2, False, True)] * 5, 100.0, 0.0
        )
        # Route-2 board_quality: 40% fill + 60% Top-3 carry (excludes tokens & doesn't penalize low-tier supports).
        self.assertAlmostEqual(
            board_quality(f1), 0.40 * (2 / 8) + 0.60 * (2.0 / 22.5), places=5
        )
        self.assertAlmostEqual(active_bond_layers(f1), 12.0, places=5)
        self.assertAlmostEqual(
            board_quality(f2), 0.40 * (4 / 8) + 0.60 * (18.0 / 22.5), places=5
        )
        self.assertAlmostEqual(board_quality(f_combo), 1.0, places=5)
        self.assertAlmostEqual(active_bond_layers(f2), 60.0, places=5)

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
        for col in (12, 32, 33, 34):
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


if __name__ == "__main__":
    unittest.main()
