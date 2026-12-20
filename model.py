"""Shared entity transformer with exact per-domain vocabularies, static catalog LUTs,
and SpireNet-style per-type projection heads.
"""

import math

import torch
from ash_core import tactical_schema as tac
from ash_sim.ai_env import NUM_ACTIONS
from torch import nn
from torch.nn import functional as F

from ws20.catalog import (
    BAND_BOND_LUT,
    BAND_CATALOG,
    BAND_CATALOG_DIM,
    BAND_VOCAB_SIZE,
    BOND_IDS,
    BOND_VOCAB_SIZE,
    BOSS_VOCAB_SIZE,
    CARD_VOCAB_SIZE,
    CHESS_BOND_LUT,
    CHESS_CATALOG,
    CHESS_CATALOG_DIM,
    CHESS_SUBPROF_LUT,
    CHESS_VOCAB_SIZE,
    ENEMY_CATALOG,
    ENEMY_CATALOG_DIM,
    ENEMY_VOCAB_SIZE,
    ITEM_BOND_LUT,
    ITEM_CATALOG,
    ITEM_CATALOG_DIM,
    ITEM_VOCAB_SIZE,
    STAGE_VOCAB_SIZE,
    SUBPROF_VOCAB_SIZE,
    TILE_VOCAB_SIZE,
    TOKEN_VOCAB_SIZE,
    catalog_id,
)

# Contiguous blocks in ai_env.encode_action order. The command macro is disabled:
# it asks the legacy bot to choose a target and has no autonomous training labels.
SIZES = (5, 1, 1, 1, 18, 5, 1, 90, 10 * 144, 8 * 144, 8, 1, 64)
assert sum(SIZES) == NUM_ACTIONS
MOVE_START = sum(SIZES[:8])
EDIT_START = MOVE_START + SIZES[8]
MOVE_END = EDIT_START + SIZES[9]
# Strictly visible macro-phase / economy / roster global_vec columns
# (excludes hidden cols 28, 35..43, disabled col 29, constants, and zero padding):
# 0: round, 1: is_boss_round, 10: funds, 11: shop_level, 12: upgrade_price,
# 13: refresh_price, 14: frozen, 15: keeps_funds(cannot), 16: lp,
# 19: board_cnt, 20: deploy_cap, 21: bench_cnt, 22: equip_cnt, 23: stash_cnt,
# 30: has_option_popup, 31: has_reward_offer, 32: active_bonds_cnt,
# 33: max_bond_tier, 34: total_layers (symlog), 54: active_layers (symlog),
# 62: prep_total_s, 63: prep_remaining_s.
PHASE_COLS = (
    0, 1, 10, 11, 12, 13, 14, 15, 16,
    19, 20, 21, 22, 23, 30, 31, 32, 33, 34, 54, 62, 63,
)

BOND_CTX_DIM = tac.TACTICAL_NUM_BONDS + tac.TACTICAL_BOND_FEAT_DIM  # 26 + 18 = 44


def _safe_idx(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Map any out-of-range index to 1 (<UNK>) while keeping 0..vocab_size-1 exact."""
    return torch.where((ids >= 0) & (ids < vocab_size), ids, ids.new_ones(()))


def legal_mask(x):
    p = x["primary_mask"].bool().clone()
    p[:, tac.TACTICAL_USE_COMMAND] = False
    equip = x["equip_target_mask"].bool() & p[:, 32:37, None]
    place = x["place_tile_mask"].bool() & p[:, 37:55, None]
    mask = torch.cat(
        (
            p[:, :32],
            equip.flatten(1),
            place.flatten(1).repeat_interleave(4, 1),
            p[:, 55:],
        ),
        dim=1,
    )
    # The bridge accepts re-submitting the same tile and facing as a wasted
    # gesture. Keep rotations, swaps and moves, remove only this exact no-op.
    board = x["unit_tokens"][:, 10:18]
    row = (board[:, :, 9] * 3).round().long()
    col = (board[:, :, 10] * 8).round().long()
    facing = board[:, :, 11:15].argmax(-1)
    index = (row * 9 + col) * 4 + facing
    current = torch.arange(144, device=mask.device) == index.unsqueeze(-1)
    mask[:, EDIT_START:MOVE_END].view(-1, 8, 144).masked_fill_(
        current & board[:, :, 2:3].bool(), False
    )
    # History-dependent exclusions can be facing-specific. Keep the exact
    # same sparse list for rollout, PPO replay and the reference policy.
    if "blocked" in x:
        rows, actions = x["blocked"]
        filtered = mask.clone()
        filtered[rows, actions] = False
        mask = torch.where(filtered.any(1, keepdim=True), filtered, mask)
    return mask


LOGIT_SOFT_CAP = 20.0
BILINEAR_LOG_SCALE_LIMIT = 2.0


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization for scale-bounded bilinear heads."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _centered_soft_cap(
    x: torch.Tensor, mask: torch.Tensor, cap: float
) -> torch.Tensor:
    """Subtract mean over legal entries, then apply symmetric cap * tanh(x / cap)."""
    if cap <= 0:
        return x
    m = mask.to(x.dtype)
    mean = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(1.0)
    return cap * torch.tanh((x - mean) / cap)


def distribution(types, logits, legal, groups, *, soft_cap=LOGIT_SOFT_CAP, temperature=1.0):
    """Compute log p(type) + log p(action|type) in FP32, including empty groups."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    flat = logits.float()
    gi = groups.expand_as(flat)
    counts = torch.zeros_like(types, dtype=flat.dtype).scatter_add_(
        1, gi, legal.to(flat.dtype)
    )
    present = counts > 0

    if soft_cap is not None and soft_cap > 0:
        grp_sum = torch.zeros_like(counts).scatter_add_(
            1, gi, torch.where(legal, flat, torch.zeros_like(flat))
        )
        grp_mean = grp_sum / counts.clamp_min(1.0)
        flat = soft_cap * torch.tanh((flat - grp_mean.gather(1, gi)) / soft_cap)

    # Temper the two distributions separately after capping. Reweighting the
    # flat joint distribution would bias types with different numbers of actions.
    if temperature != 1.0:
        flat = flat / temperature
    neg_inf = torch.finfo(flat.dtype).min
    masked = flat.masked_fill(~legal, neg_inf)
    maxima = flat.new_full(types.shape, neg_inf).scatter_reduce(
        1, gi, masked.detach(), "amax"
    )
    shifted = (flat - maxima.gather(1, gi)).masked_fill(~legal, -1e9)
    exp_s = torch.where(legal, shifted.exp(), torch.zeros_like(shifted))
    sums = torch.zeros_like(maxima).scatter_add(1, gi, exp_s)

    type_logits = types.float()
    if soft_cap is not None and soft_cap > 0:
        type_logits = _centered_soft_cap(type_logits, present, soft_cap)
    if temperature != 1.0:
        type_logits = type_logits / temperature
    kind = F.log_softmax(type_logits.masked_fill(~present, -1e9), dim=1)

    # Use torch.where rather than sums.clamp_min(1): clamp_min(1) has zero gradient
    # at sums == 1.0 (1-legal or high-confidence groups), which leaks a -1.0 phantom
    # gradient on -logp and drives logits toward +inf.
    safe_sums = torch.where(present, sums, torch.ones_like(sums))
    cond = shifted - safe_sums.log().gather(1, gi)
    joint = (cond + kind.gather(1, gi)).masked_fill(~legal, -1e9)
    return joint, kind


def hierarchical_entropy(joint, kind, legal, groups, weights=None):
    """Return normalized (type_entropy, conditional_entropy) without type-size bias.

    Conditional entropy weights groups by detached type probabilities so maximizing
    conditional entropy never pushes type mass toward large action groups like moves.
    """
    counts = torch.zeros_like(kind).scatter_add_(1, groups, legal.float())
    present = counts > 0
    num_groups = present.sum(1).float()
    p_kind = kind.exp() * present
    h_type_raw = -(p_kind * kind.masked_fill(~present, 0.0)).sum(1)
    h_type = torch.where(
        num_groups > 1, h_type_raw / num_groups.clamp_min(2).log(), 0.0
    )

    log_cond = (joint - kind.gather(1, groups)).masked_fill(~legal, 0.0)
    p_cond = log_cond.exp() * legal
    h_group = torch.zeros_like(kind).scatter_add_(1, groups, -(p_cond * log_cond))
    multi = counts > 1
    h_group_norm = torch.where(multi, h_group / counts.clamp_min(2).log(), 0.0)
    h_cond = (p_kind.detach() * h_group_norm).sum(1)
    if weights is None:
        return h_type.mean(), h_cond.mean()
    w = weights.float()
    denom = w.sum().clamp_min(1e-8)
    return (h_type * w).sum() / denom, (h_cond * w).sum() / denom


def imitation_loss(logp, action, field, kind=None, edits=None, groups=None):
    # A temporary field action chooses a unit, but its adapter-assigned tile and
    # orientation are arbitrary. Sum over these choices instead of imitating them.
    unit = ((action - MOVE_START) // 144).clamp(0, 17)
    moves = logp[:, MOVE_START:MOVE_END].reshape(-1, 18, 144)
    if groups is not None:
        moves = moves.masked_fill(
            groups[:, MOVE_START:MOVE_END].reshape_as(moves) != 8, -1e9
        )
    marginal = moves[torch.arange(len(unit), device=logp.device), unit].logsumexp(-1)
    exact = logp.gather(1, action[:, None]).squeeze(1)
    target = torch.where(field, marginal, exact)
    if edits is not None:
        # The layout generator issues a sequence of edits for a single board.
        # Count their type once per round, retaining every conditional target.
        is_edit = (action >= EDIT_START) & (action < MOVE_END)
        correction = (1 - edits.float().clamp_min(1).reciprocal()) * kind[:, 9]
        target = target - torch.where(is_edit, correction, 0.0)
    return -target.mean()


class ValueHead(nn.Sequential):
    """Keep the original value.0 / value.2 checkpoint keys and scalar interface."""

    def forward(self, features, *, return_aux=False):
        hidden = self[1](self[0](features))
        value = self[2](hidden)
        if not return_aux:
            return value
        if self.aux is None:
            raise ValueError("auxiliary predictions require aux_heads=True")
        return value, torch.cat([head(hidden) for head in self.aux.values()], dim=1)


class Policy(nn.Module):
    fields = ("tile", "bond", "shop", "unit", "choice", "wave")

    def __init__(
        self,
        width=192,
        layers=6,
        heads=6,
        *,
        aux_heads=False,
        logit_soft_cap=LOGIT_SOFT_CAP,
    ):
        super().__init__()
        self.logit_soft_cap = float(logit_soft_cap)
        # Exact zero-collision per-domain entity embeddings.
        self.chess_emb = nn.Embedding(CHESS_VOCAB_SIZE, 64, padding_idx=0)
        self.subprof_emb = nn.Embedding(SUBPROF_VOCAB_SIZE, 16, padding_idx=0)
        self.item_emb = nn.Embedding(ITEM_VOCAB_SIZE, 64, padding_idx=0)
        self.token_emb = nn.Embedding(TOKEN_VOCAB_SIZE, 64, padding_idx=0)
        self.band_emb = nn.Embedding(BAND_VOCAB_SIZE, 64, padding_idx=0)
        self.bond_emb = nn.Embedding(BOND_VOCAB_SIZE, 64, padding_idx=0)
        self.enemy_emb = nn.Embedding(ENEMY_VOCAB_SIZE, 64, padding_idx=0)
        self.tile_emb = nn.Embedding(TILE_VOCAB_SIZE, 64, padding_idx=0)
        self.stage_emb = nn.Embedding(STAGE_VOCAB_SIZE, 32, padding_idx=0)
        self.boss_emb = nn.Embedding(BOSS_VOCAB_SIZE, 32, padding_idx=0)
        self.card_emb = nn.Embedding(CARD_VOCAB_SIZE, 64, padding_idx=0)

        # Static O(1) public-catalog lookup buffers (non-persistent; rebuilt from catalog).
        self.register_buffer("chess_bond_lut", CHESS_BOND_LUT.clone(), persistent=False)
        self.register_buffer("chess_subprof_lut", CHESS_SUBPROF_LUT.clone(), persistent=False)
        self.register_buffer("chess_catalog", CHESS_CATALOG.clone(), persistent=False)
        self.register_buffer("item_bond_lut", ITEM_BOND_LUT.clone(), persistent=False)
        self.register_buffer("item_catalog", ITEM_CATALOG.clone(), persistent=False)
        self.register_buffer("enemy_catalog", ENEMY_CATALOG.clone(), persistent=False)
        self.register_buffer("band_bond_lut", BAND_BOND_LUT.clone(), persistent=False)
        self.register_buffer("band_catalog", BAND_CATALOG.clone(), persistent=False)

        self.global_in = nn.Linear(
            tac.TACTICAL_GLOBAL_DIM
            + 32  # stage
            + 32  # boss
            + 64  # band
            + BAND_CATALOG_DIM
            + BOND_CTX_DIM
            + 64,  # command card
            width,
        )
        self.project = nn.ModuleDict(
            {
                "tile": nn.Linear(tac.TACTICAL_TILE_FEAT_DIM + 64, width),
                "bond": nn.Linear(tac.TACTICAL_BOND_FEAT_DIM + 64, width),
                "wave": nn.Linear(
                    tac.TACTICAL_WAVE_FEAT_DIM + 64 + ENEMY_CATALOG_DIM, width
                ),
                "shop_chess": nn.Linear(
                    tac.TACTICAL_SHOP_FEAT_DIM
                    + 64
                    + 16
                    + CHESS_CATALOG_DIM
                    + BOND_CTX_DIM,
                    width,
                ),
                "shop_item": nn.Linear(
                    tac.TACTICAL_SHOP_FEAT_DIM + 64 + ITEM_CATALOG_DIM + BOND_CTX_DIM,
                    width,
                ),
                "unit_chess": nn.Linear(
                    tac.TACTICAL_UNIT_FEAT_DIM
                    + 64  # chess_emb
                    + 16  # subprof_emb
                    + CHESS_CATALOG_DIM
                    + 64  # equipped items emb sum
                    + ITEM_CATALOG_DIM  # equipped items catalog sum
                    + BOND_CTX_DIM,
                    width,
                ),
                "unit_token": nn.Linear(tac.TACTICAL_UNIT_FEAT_DIM + 64, width),
                "unit_item": nn.Linear(
                    tac.TACTICAL_UNIT_FEAT_DIM + 64 + ITEM_CATALOG_DIM + BOND_CTX_DIM,
                    width,
                ),
                "choice_band": nn.Linear(
                    tac.TACTICAL_CHOICE_FEAT_DIM + 64 + BAND_CATALOG_DIM + BOND_CTX_DIM,
                    width,
                ),
                "choice_reward_chess": nn.Linear(
                    tac.TACTICAL_CHOICE_FEAT_DIM
                    + 64
                    + 16
                    + CHESS_CATALOG_DIM
                    + BOND_CTX_DIM,
                    width,
                ),
                "choice_item": nn.Linear(
                    tac.TACTICAL_CHOICE_FEAT_DIM + 64 + ITEM_CATALOG_DIM + BOND_CTX_DIM,
                    width,
                ),
                "choice_card": nn.Linear(tac.TACTICAL_CHOICE_FEAT_DIM + 64, width),
            }
        )
        self.slots = nn.ParameterDict()
        for key in self.fields:
            n, _ = tac.TACTICAL_DTYPE[key + "_tokens"].shape
            self.slots[key] = nn.Parameter(torch.randn(n, width) * 0.02)

        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                heads,
                4 * width,
                batch_first=True,
                norm_first=True,
                dropout=0,
                activation="gelu",
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.types = nn.Linear(width, len(SIZES))
        self.context = nn.Sequential(
            nn.Linear(len(SIZES) + len(PHASE_COLS) + 1, 64),
            nn.GELU(),
            nn.Linear(64, len(SIZES)),
        )
        # Enriched critic reads global + pooled board units + pooled active bonds.
        self.value = ValueHead(
            nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1)
        )
        self.single = nn.ModuleDict(
            {
                k: nn.Linear(width, 1, bias=False)
                for k in ("buy", "sell", "destroy", "retreat", "choice")
            }
        )
        self.equip = nn.Linear(width, 64)
        self.wearer = nn.Linear(width, 64)
        self.equip_log_scale = nn.Parameter(torch.zeros(()))
        self.mover = nn.Linear(width, 64)
        self.tile_dir = nn.Linear(width, 64 * 4)
        self.move_log_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "groups",
            torch.repeat_interleave(torch.arange(len(SIZES)), torch.tensor(SIZES)),
        )

        self.value.aux = None
        if aux_heads:
            # Keep policy initialization and subsequent sampling RNG unchanged.
            with torch.random.fork_rng(devices=[]):
                self.value.aux = nn.ModuleDict({
                    "battle": nn.Linear(width, 2),
                    "growth": nn.Linear(width, 2),
                    "assault": nn.Linear(width, 1),
                })

    def load_weights(self, weights):
        """Allow only the complete optional head group to differ on init/eval."""
        prefix = "value.aux."
        source_aux = any(k.startswith(prefix) for k in weights)
        if self.value.aux is None and source_aux:
            weights = {k: v for k, v in weights.items() if not k.startswith(prefix)}
        elif self.value.aux is not None and not source_aux:
            weights = {**weights, **{k: v for k, v in self.state_dict().items()
                                     if k.startswith(prefix)}}
        self.load_state_dict(weights)

    def forward(self, x, *, return_aux=False, temperature=1.0):
        g = x["global_vec"].clone()
        g[:, 29] = 0  # no access to the bot's command-target availability
        dt = g.dtype

        # Live bond token features masked by bond_mask: (B, 26, 18).
        bond_live = x["bond_tokens"] * x["bond_mask"].unsqueeze(-1).to(dt)

        # Global encoding with exact domain embeddings + active band catalog & bonds.
        g_ids = x["global_ids"]
        st_id = _safe_idx(g_ids[:, 0], STAGE_VOCAB_SIZE)
        bo_id = _safe_idx(g_ids[:, 1], BOSS_VOCAB_SIZE)
        ba_id = _safe_idx(g_ids[:, 2], BAND_VOCAB_SIZE)
        cm_id = _safe_idx(g_ids[:, 3], CARD_VOCAB_SIZE)
        ba_bonds = self.band_bond_lut[ba_id].to(dt)
        ba_bctx = torch.bmm(ba_bonds.unsqueeze(1), bond_live).squeeze(1)
        glob_in = self.global_in(
            torch.cat(
                (
                    g,
                    self.stage_emb(st_id),
                    self.boss_emb(bo_id),
                    self.band_emb(ba_id),
                    self.band_catalog[ba_id].to(dt),
                    ba_bonds,
                    ba_bctx,
                    self.card_emb(cm_id),
                ),
                dim=-1,
            )
        )

        # Tile / bond / wave (enemy) encodings with exact IDs + enemy static catalog.
        t_ids = _safe_idx(x["tile_ids"], TILE_VOCAB_SIZE)
        tile_in = (
            self.project["tile"](
                torch.cat((x["tile_tokens"], self.tile_emb(t_ids)), dim=-1)
            )
            + self.slots["tile"]
        )
        b_ids = _safe_idx(x["bond_ids"], BOND_VOCAB_SIZE)
        bond_in = (
            self.project["bond"](
                torch.cat((x["bond_tokens"], self.bond_emb(b_ids)), dim=-1)
            )
            + self.slots["bond"]
        )
        w_ids = _safe_idx(x["wave_ids"], ENEMY_VOCAB_SIZE)
        wave_in = (
            self.project["wave"](
                torch.cat(
                    (
                        x["wave_tokens"],
                        self.enemy_emb(w_ids),
                        self.enemy_catalog[w_ids].to(dt),
                    ),
                    dim=-1,
                )
            )
            + self.slots["wave"]
        )

        # Shop encoding: strict separation between chess and item domains.
        s_tok = x["shop_tokens"]
        s_ids = x["shop_ids"]
        s_is_item = s_tok[:, :, 2:3] > 0.5
        sc_ids = _safe_idx(torch.where(s_is_item.squeeze(-1), s_ids.new_zeros(()), s_ids), CHESS_VOCAB_SIZE)
        si_ids = _safe_idx(torch.where(s_is_item.squeeze(-1), s_ids, s_ids.new_zeros(())), ITEM_VOCAB_SIZE)

        sc_bonds = self.chess_bond_lut[sc_ids].to(dt)
        sc_vec = torch.cat(
            (
                s_tok,
                self.chess_emb(sc_ids),
                self.subprof_emb(self.chess_subprof_lut[sc_ids]),
                self.chess_catalog[sc_ids].to(dt),
                sc_bonds,
                torch.bmm(sc_bonds, bond_live),
            ),
            dim=-1,
        )
        si_bonds = self.item_bond_lut[si_ids].to(dt)
        si_vec = torch.cat(
            (
                s_tok,
                self.item_emb(si_ids),
                self.item_catalog[si_ids].to(dt),
                si_bonds,
                torch.bmm(si_bonds, bond_live),
            ),
            dim=-1,
        )
        shop_in = (
            torch.where(
                s_is_item,
                self.project["shop_item"](si_vec),
                self.project["shop_chess"](sc_vec),
            )
            + self.slots["shop"]
        )

        # Unit encoding: strictly separate chess, tokens/summons, and inventory items.
        u_tok = x["unit_tokens"]
        u_ids = x["unit_ids"]
        p_tok, e_tok = u_tok[:, :18], u_tok[:, 18:]
        p_ids, e_ids = u_ids[:, :18], u_ids[:, 18:]
        p_is_token = (p_tok[:, :, 4:5] > 0.25) & (p_tok[:, :, 4:5] < 0.75)

        pc_ids = _safe_idx(torch.where(p_is_token.squeeze(-1), p_ids.new_zeros(()), p_ids), CHESS_VOCAB_SIZE)
        pt_ids = _safe_idx(torch.where(p_is_token.squeeze(-1), p_ids, p_ids.new_zeros(())), TOKEN_VOCAB_SIZE)
        p_item_ids = _safe_idx(x["unit_item_ids"][:, :18], ITEM_VOCAB_SIZE)

        p_item_emb = self.item_emb(p_item_ids).sum(2)
        p_item_cat = self.item_catalog[p_item_ids].sum(2).to(dt)
        pc_bonds = (
            self.chess_bond_lut[pc_ids] + self.item_bond_lut[p_item_ids].sum(2)
        ).clamp_max(1.0).to(dt)
        pc_in = self.project["unit_chess"](
            torch.cat(
                (
                    p_tok,
                    self.chess_emb(pc_ids),
                    self.subprof_emb(self.chess_subprof_lut[pc_ids]),
                    self.chess_catalog[pc_ids].to(dt),
                    p_item_emb,
                    p_item_cat,
                    pc_bonds,
                    torch.bmm(pc_bonds, bond_live),
                ),
                dim=-1,
            )
        )
        pt_in = self.project["unit_token"](
            torch.cat((p_tok, self.token_emb(pt_ids)), dim=-1)
        )
        p_in = torch.where(p_is_token, pt_in, pc_in)

        ei_ids = _safe_idx(e_ids, ITEM_VOCAB_SIZE)
        ei_bonds = self.item_bond_lut[ei_ids].to(dt)
        e_in = self.project["unit_item"](
            torch.cat(
                (
                    e_tok,
                    self.item_emb(ei_ids),
                    self.item_catalog[ei_ids].to(dt),
                    ei_bonds,
                    torch.bmm(ei_bonds, bond_live),
                ),
                dim=-1,
            )
        )
        unit_in = torch.cat((p_in, e_in), dim=1) + self.slots["unit"]

        # Choice encoding: SpireNet-style 4 independent heads (band / reward chess / item / card).
        c_tok = x["choice_tokens"]
        c_ids = x["choice_ids"]
        c_is_band = c_tok[:, :, 1:2] > 0.5
        c_is_item = c_tok[:, :, 19:20] > 0.5
        c_is_rew_chess = (c_tok[:, :, 3:4] > 0.5) & (~c_is_item)

        cb_ids = _safe_idx(torch.where(c_is_band.squeeze(-1), c_ids, c_ids.new_zeros(())), BAND_VOCAB_SIZE)
        ci_ids = _safe_idx(torch.where(c_is_item.squeeze(-1), c_ids, c_ids.new_zeros(())), ITEM_VOCAB_SIZE)
        cr_ids = _safe_idx(torch.where(c_is_rew_chess.squeeze(-1), c_ids, c_ids.new_zeros(())), CHESS_VOCAB_SIZE)
        cc_mask = (~c_is_band) & (~c_is_item) & (~c_is_rew_chess)
        cc_ids = _safe_idx(torch.where(cc_mask.squeeze(-1), c_ids, c_ids.new_zeros(())), CARD_VOCAB_SIZE)

        cb_bonds = self.band_bond_lut[cb_ids].to(dt)
        c_band_in = self.project["choice_band"](
            torch.cat(
                (
                    c_tok,
                    self.band_emb(cb_ids),
                    self.band_catalog[cb_ids].to(dt),
                    cb_bonds,
                    torch.bmm(cb_bonds, bond_live),
                ),
                dim=-1,
            )
        )
        ci_bonds = self.item_bond_lut[ci_ids].to(dt)
        c_item_in = self.project["choice_item"](
            torch.cat(
                (
                    c_tok,
                    self.item_emb(ci_ids),
                    self.item_catalog[ci_ids].to(dt),
                    ci_bonds,
                    torch.bmm(ci_bonds, bond_live),
                ),
                dim=-1,
            )
        )
        cr_bonds = self.chess_bond_lut[cr_ids].to(dt)
        c_rew_in = self.project["choice_reward_chess"](
            torch.cat(
                (
                    c_tok,
                    self.chess_emb(cr_ids),
                    self.subprof_emb(self.chess_subprof_lut[cr_ids]),
                    self.chess_catalog[cr_ids].to(dt),
                    cr_bonds,
                    torch.bmm(cr_bonds, bond_live),
                ),
                dim=-1,
            )
        )
        c_card_in = self.project["choice_card"](
            torch.cat((c_tok, self.card_emb(cc_ids)), dim=-1)
        )
        choice_in = (
            torch.where(
                c_is_band,
                c_band_in,
                torch.where(
                    c_is_item,
                    c_item_in,
                    torch.where(c_is_rew_chess, c_rew_in, c_card_in),
                ),
            )
            + self.slots["choice"]
        )

        seq = [glob_in[:, None], tile_in, bond_in, shop_in, unit_in, choice_in, wave_in]
        valid = [
            torch.ones_like(g[:, :1], dtype=torch.bool),
            torch.ones_like(tile_in[:, :, 0], dtype=torch.bool),
            x["bond_mask"].bool(),
            x["shop_mask"].bool(),
            x["unit_mask"].bool(),
            x["choice_mask"].bool(),
            x["wave_mask"].bool(),
        ]
        hidden = torch.cat(seq, 1)
        ignore = ~torch.cat(valid, 1)
        for block in self.blocks:
            hidden = block(hidden, src_key_padding_mask=ignore)

        # Keep final normalization, policy/value heads, and hierarchical softmax in
        # FP32 so BF16 trunk autocast never causes quantization ties or BC/PPO drift.
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            hidden_f = self.norm(hidden.float())
            glob, tile, bond_h, shop, unit, choice, _ = hidden_f.split(
                [v.shape[1] for v in seq], dim=1
            )
            glob = glob[:, 0]

            def score(key, vec):
                return self.single[key](vec).squeeze(-1)

            pieces, items = unit[:, :18], unit[:, 18:]
            equip_scale = (
                self.equip_log_scale.float()
                .clamp(-BILINEAR_LOG_SCALE_LIMIT, BILINEAR_LOG_SCALE_LIMIT)
                .exp()
                / 8.0
            )
            equip = (
                _rms_norm(self.equip(items))
                @ _rms_norm(self.wearer(pieces)).transpose(1, 2)
                * equip_scale
            )
            dest = self.tile_dir(tile).reshape(len(tile), -1, 64)
            move_scale = (
                self.move_log_scale.float()
                .clamp(-BILINEAR_LOG_SCALE_LIMIT, BILINEAR_LOG_SCALE_LIMIT)
                .exp()
                / 8.0
            )
            move = (
                _rms_norm(self.mover(pieces))
                @ _rms_norm(dest).transpose(1, 2)
                * move_scale
            )
            one = glob.new_zeros(len(glob), 1)
            flat = torch.cat(
                (
                    score("buy", shop),
                    one,
                    one,
                    one,
                    score("sell", pieces),
                    score("destroy", items),
                    one,
                    equip.flatten(1),
                    move.flatten(1),
                    score("retreat", pieces[:, 10:]),
                    one,
                    score("choice", choice),
                ),
                1,
            )
            legal = legal_mask(x)
            # Gym encodes both a new deployment and a bench swap as a placement.
            # Tile feature 21 is visible occupancy. A swap edits an existing layout.
            occupied = x["tile_tokens"][:, :, 21].bool()
            groups = self.groups.expand_as(legal).clone()
            groups[:, MOVE_START:EDIT_START].view(-1, 10, 36, 4).masked_fill_(
                occupied[:, None, :, None], 9
            )
            available = (
                glob.new_zeros(len(glob), len(SIZES)).scatter_add_(
                    1, groups, legal.float()
                )
                > 0
            )
            g_f = g.float()
            total_s = g_f[:, 62]
            rem_s = g_f[:, 63]
            elapsed = torch.where(
                total_s > 0, 1.0 - rem_s / total_s.clamp_min(1e-4), 0.0
            ).clamp(0.0, 1.0)
            phase = torch.cat(
                (available.float(), g_f[:, PHASE_COLS], elapsed[:, None]), 1
            )
            joint, kind = distribution(
                self.types(glob) + self.context(phase),
                flat,
                legal,
                groups,
                soft_cap=self.logit_soft_cap,
                temperature=temperature,
            )

            # Critic pools global + deployed board units + currently active bonds.
            board_m = (x["unit_tokens"][:, 10:18, 2] > 0.5).float().unsqueeze(-1)
            board_pool = (pieces[:, 10:] * board_m).sum(1) / board_m.sum(1).clamp_min(
                1.0
            )
            act_b = (
                ((x["bond_mask"] > 0) & (x["bond_tokens"][:, :, 10] > 0.5))
                .float()
                .unsqueeze(-1)
            )
            bond_pool = (bond_h * act_b).sum(1) / act_b.sum(1).clamp_min(1.0)
            val_in = torch.cat((glob, board_pool, bond_pool), dim=-1)
            if return_aux:
                value, aux = self.value(val_in, return_aux=True)
                return joint, kind, value.squeeze(-1), legal, groups, aux
            return joint, kind, self.value(val_in).squeeze(-1), legal, groups

    def greedy(self, joint, kind, groups):
        selected = kind.argmax(1, keepdim=True)
        return joint.masked_fill(groups != selected, -torch.inf).argmax(1)
