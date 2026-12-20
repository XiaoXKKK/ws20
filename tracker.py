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
from ash_sim.ai_env import decode_action, encode_action

from ws20.catalog import PLAIN_CHESS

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


def _layout(obs):
    """Bench slots -1..-10, board tiles 0..35. No simulator UIDs or clock."""
    layout = {}
    slots = {}
    for u in np.flatnonzero(obs["unit_mask"][:18]):
        row = obs["unit_tokens"][u]
        if row[4] == 0.5:  # summon moves can affect a stack or its owner
            return None
        bench = u < TACTICAL_NUM_BENCH
        pos = -1 - int(u) if bench else _board_tile(row)
        key = (int(obs["unit_ids"][u]), float(row[4]), bool(row[6]),
               obs["unit_item_ids"][u].tobytes())
        layout[pos] = (key, -1 if bench else int(row[11:15].argmax()))
        slots[pos] = int(u)
    # More board pieces than visible slots, or hidden overflow to reconcile.
    g = obs["global_vec"]
    if round(float(g[19]) * 8) != sum(p >= 0 for p in layout) or g[23] > 0:
        return None
    return layout, slots


def _context(obs):
    # A move which also consumed a resource or changed an offer isn't reversible.
    g = obs["global_vec"]
    return (
        g[10:19].tobytes(), g[22:24].tobytes(), g[30:32].tobytes(),
        obs["shop_ids"].tobytes(), obs["shop_mask"].tobytes(),
        obs["unit_ids"][18:].tobytes(), obs["choice_ids"].tobytes(),
    )


def _free_slot(layout):
    return next((-i - 1 for i in range(TACTICAL_NUM_BENCH) if -i - 1 not in layout), None)


def _plain(piece):
    return piece[0][1] == 1 and piece[0][0] in PLAIN_CHESS


def _place(layout, src, dst, direction):
    """Project an ordinary move, including the displaced unit's facing."""
    after = layout.copy()
    mover = after.pop(src)
    if dst in after:
        other = after[dst]
        after[src] = (other[0], -1) if src < 0 else other
    after[dst] = (mover[0], direction)
    return after


def _returns_to(layout, slots, previous):
    # A single move can only change the origin and destination. Infer the
    # candidate from that difference instead of simulating the full action set.
    changed = [p for p in layout.keys() | previous.keys() if layout.get(p) != previous.get(p)]
    if not 1 <= len(changed) <= 2:
        return
    for src in changed:
        if src not in layout or not _plain(layout[src]):
            continue
        dst = changed[-1] if src == changed[0] else changed[0]
        if dst not in previous or (dst in layout and not _plain(layout[dst])):
            continue
        direction = previous[dst][1]
        if _place(layout, src, dst, direction) != previous:
            continue
        if dst < 0:
            free = _free_slot(layout)
            if src >= 0 and dst == free:
                yield encode_action(TACTICAL_RETREAT_BASE + slots[src] - TACTICAL_NUM_BENCH)
        else:
            yield encode_action(TACTICAL_PLACE_BASE + slots[src], dst, direction)


class _LayoutHistory:
    """Track only consecutive, predictable positioning actions within one round."""

    def __init__(self):
        self.previous = []
        self.expected = None
        self.direct = None
        self.current = None
        self.context = None
        self.loops = set()
        self.detours = set()

    def inspect(self, obs):
        self.loops.clear()
        self.detours.clear()
        self.current = _layout(obs)
        if (self.current is None or self.current[0] != self.expected
                or _context(obs) != self.context):
            self.previous.clear()
            self.direct = None
            return
        layout, slots = self.current
        for old in self.previous:
            self.loops.update(_returns_to(layout, slots, old))
        if self.direct is None:
            return
        # A second empty-tile move or rotation that could have been made
        # directly with the same facing. Never block swaps or another unit.
        pos, targets, excluded = self.direct
        u = slots[pos]
        for tile in np.flatnonzero(obs["place_tile_mask"][u] & targets):
            if tile in layout and tile != pos:
                continue
            for direction in range(4):
                if (tile, direction) not in excluded:
                    self.detours.add(encode_action(TACTICAL_PLACE_BASE + u, tile, direction))

    def record(self, obs, primary, target, direction, blocked):
        self.direct = None
        self.expected = None
        if self.current is None or not TACTICAL_PLACE_BASE <= primary < TACTICAL_READY:
            return
        layout, slots = self.current
        retreat = primary >= TACTICAL_RETREAT_BASE
        u = (primary - TACTICAL_RETREAT_BASE + TACTICAL_NUM_BENCH if retreat
             else primary - TACTICAL_PLACE_BASE)
        src = next((p for p, slot in slots.items() if slot == u), None)
        if src is None or not _plain(layout[src]):
            return
        if retreat:
            target = _free_slot(layout)
            if target is None:
                return
            direction = -1
        elif target in layout and not _plain(layout[target]):
            return
        elif target not in layout or target == src:
            excluded = {(src, layout[src][1])}
            for action in blocked:
                p, tile, d = decode_action(action)
                if p == primary:
                    excluded.add((tile, d))
            self.direct = target, obs["place_tile_mask"][u].copy(), excluded
        self.context = _context(obs)
        self.previous.append(layout)
        self.expected = _place(layout, src, target, direction)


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
        mask_loops: bool = False,
        mask_detours: bool = False,
        audit_masks: bool = False,
    ) -> None:
        self.mask_loops = mask_loops
        self.mask_detours = mask_detours
        self.history = _LayoutHistory() if mask_loops or mask_detours or audit_masks else None
        self.blocked = ()
        self.loop_actions = self.detour_actions = 0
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
        if self.history is not None:
            self.history = _LayoutHistory()
        self.blocked = ()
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
        """Apply tile masks to a copy. Pass self.blocked to policy_inputs for facing-specific masks."""
        out = frame.copy()
        self._sync_round(round_no)
        obs = out.view(TACTICAL_DTYPE)[0]
        if self.history is not None:
            self.history.inspect(obs)
            blocked = set()
            if self.mask_loops:
                blocked.update(self.history.loops)
            if self.mask_detours:
                blocked.update(self.history.detours)
            self.blocked = tuple(sorted(blocked))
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
        primary, target, direction = decode_action(action)
        if self.history is not None:
            self.loop_actions += action in self.history.loops
            self.detour_actions += action in self.history.detours
            self.history.record(obs, primary, target, direction, self.blocked)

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
