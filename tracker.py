"""Public-observation per-round anti-loop tracker for timed preparation."""

from dataclasses import dataclass, field

import numpy as np
from ash_core.tactical_schema import (
    TACTICAL_DTYPE,
    TACTICAL_FREEZE,
    TACTICAL_NUM_BENCH,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_RETREAT_BASE,
    TACTICAL_USE_COMMAND,
)
from ash_sim.ai_env import decode_action

MAX_MOVES_PER_UNIT = 2
MAX_BENCH_SWAPS = 4
MAX_RETREATS = 6


@dataclass
class _TileState:
    unit_id: int
    moves: int = 0
    rotated: bool = False
    visited: set[int] = field(default_factory=set)


def _board_tile(unit_row: np.ndarray) -> int:
    row = int(round(float(unit_row[9]) * 3))
    col = int(round(float(unit_row[10]) * 8))
    return row * 9 + col


def _shop_key(obs: np.void, round_no: int) -> tuple:
    return (
        round_no,
        tuple(int(v) for v in obs["shop_ids"]),
        tuple(int(v) for v in obs["shop_mask"]),
    )


class PrepTracker:
    """Tracks per-round preparation actions strictly from public observations.

    Prevents cyclic moves, repeated in-place rotations, bench-board swap ping-pong,
    deploy-retreat loops, and redundant shop freeze toggles when timedPrep disables
    the simulator's internal history masks.
    """

    def __init__(
        self,
        *,
        max_moves_per_unit: int = MAX_MOVES_PER_UNIT,
        max_bench_swaps: int = MAX_BENCH_SWAPS,
        max_retreats: int = MAX_RETREATS,
    ) -> None:
        self.max_moves_per_unit = max_moves_per_unit
        self.max_bench_swaps = max_bench_swaps
        self.max_retreats = max_retreats
        self.round: int | None = None
        self.tiles: dict[int, _TileState] = {}
        self.blocked_swaps: set[tuple[int, int]] = set()
        self.bench_swaps: int = 0
        self.retreats: int = 0
        self.freeze_shop_key: tuple | None = None

    def reset(self, round_no: int | None = None) -> None:
        self.round = round_no
        self.tiles.clear()
        self.blocked_swaps.clear()
        self.bench_swaps = 0
        self.retreats = 0
        self.freeze_shop_key = None

    def _sync_round(self, round_no: int) -> None:
        if self.round != round_no:
            self.reset(round_no)

    def _reconcile(self, obs: np.void) -> dict[int, tuple[int, int]]:
        """Map occupied board tile -> (board_slot 0..7, unit_id) and drop stale state."""
        current: dict[int, tuple[int, int]] = {}
        units = obs["unit_tokens"]
        unit_ids = obs["unit_ids"]
        for b in range(8):
            row = units[TACTICAL_NUM_BENCH + b]
            if row[2] > 0.5:
                t = _board_tile(row)
                current[t] = (b, int(unit_ids[TACTICAL_NUM_BENCH + b]))
        for t in list(self.tiles):
            info = current.get(t)
            if info is None or info[1] != self.tiles[t].unit_id:
                del self.tiles[t]
        return current

    def mask_frame(self, frame: np.ndarray, round_no: int) -> np.ndarray:
        """Return a copied frame with public anti-loop masks applied."""
        out = frame.copy()
        self._sync_round(round_no)
        obs = out.view(TACTICAL_DTYPE)[0]
        primary = obs["primary_mask"]
        place = obs["place_tile_mask"]
        effective = primary.copy()
        effective[TACTICAL_USE_COMMAND] = 0
        if int(effective.sum()) <= 1:
            return out

        orig_primary = primary.copy()
        orig_place = place.copy()
        current = self._reconcile(obs)
        occupied = obs["tile_tokens"][:, 21] > 0.5

        # 1. Freeze guard: disallow freezing an empty shop or re-toggling the same shop.
        if primary[TACTICAL_FREEZE]:
            if not obs["shop_mask"].any() or _shop_key(obs, round_no) == self.freeze_shop_key:
                primary[TACTICAL_FREEZE] = 0

        # 2. Retreat cap: prevent endless deploy <-> retreat cycles.
        if self.retreats >= self.max_retreats:
            primary[TACTICAL_RETREAT_BASE:TACTICAL_READY] = 0

        # 3. Board-unit move / revisit / in-place rotation guards.
        for t, (b, _) in current.items():
            st = self.tiles.get(t)
            if st is None:
                continue
            u = TACTICAL_NUM_BENCH + b
            if st.moves >= self.max_moves_per_unit:
                place[u, :] = 0
            else:
                if st.rotated:
                    place[u, t] = 0
                for prev in st.visited:
                    place[u, prev] = 0
            if not place[u].any():
                primary[TACTICAL_PLACE_BASE + u] = 0

        # 4. Bench -> occupied tile swap guards (deploying to empty tiles stays allowed).
        if occupied.any():
            for u in range(TACTICAL_NUM_BENCH):
                if not primary[TACTICAL_PLACE_BASE + u]:
                    continue
                if self.bench_swaps >= self.max_bench_swaps:
                    place[u, occupied] = 0
                else:
                    uid = int(obs["unit_ids"][u])
                    for t, blocked_uid in self.blocked_swaps:
                        if blocked_uid == uid and occupied[t]:
                            place[u, t] = 0
                if not place[u].any():
                    primary[TACTICAL_PLACE_BASE + u] = 0

        # Never mask out every autonomous legal action.
        effective = primary.copy()
        effective[TACTICAL_USE_COMMAND] = 0
        if not effective.any():
            primary[:] = orig_primary
            place[:] = orig_place
        return out

    def record(self, frame: np.ndarray, round_no: int, action: int) -> None:
        """Update tracker state after executing `action` on public `frame`."""
        self._sync_round(round_no)
        obs = frame.view(TACTICAL_DTYPE)[0]
        primary, target, _ = decode_action(action)

        if primary == TACTICAL_FREEZE:
            self.freeze_shop_key = _shop_key(obs, round_no)
            return

        if TACTICAL_RETREAT_BASE <= primary < TACTICAL_READY:
            b = primary - TACTICAL_RETREAT_BASE
            row = obs["unit_tokens"][TACTICAL_NUM_BENCH + b]
            if row[2] > 0.5:
                self.tiles.pop(_board_tile(row), None)
            self.retreats += 1
            return

        if TACTICAL_PLACE_BASE <= primary < TACTICAL_RETREAT_BASE:
            u = primary - TACTICAL_PLACE_BASE
            dst = target
            uid = int(obs["unit_ids"][u])
            occupied = bool(obs["tile_tokens"][dst, 21] > 0.5)
            current = self._reconcile(obs)

            if u < TACTICAL_NUM_BENCH:
                if occupied:
                    self.bench_swaps += 1
                    evicted = current.get(dst)
                    if evicted is not None:
                        self.blocked_swaps.add((dst, evicted[1]))
                self.tiles[dst] = _TileState(unit_id=uid, moves=1, rotated=False)
                return

            row = obs["unit_tokens"][u]
            if row[2] <= 0.5:
                return
            src = _board_tile(row)
            st_src = self.tiles.pop(src, _TileState(unit_id=uid))
            st_src.unit_id = uid
            if dst == src:
                st_src.moves += 1
                st_src.rotated = True
                self.tiles[src] = st_src
            else:
                st_dst = self.tiles.pop(dst, None)
                st_src.moves += 1
                st_src.visited.add(src)
                self.tiles[dst] = st_src
                if occupied:
                    evicted = current.get(dst)
                    other_id = evicted[1] if evicted is not None else (
                        st_dst.unit_id if st_dst is not None else 0
                    )
                    st_other = st_dst if st_dst is not None else _TileState(unit_id=other_id)
                    st_other.unit_id = other_id
                    st_other.moves += 1
                    st_other.visited.add(dst)
                    self.tiles[src] = st_other
