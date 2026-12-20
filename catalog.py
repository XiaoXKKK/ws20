"""Deterministic exact entity vocabularies and static public-catalog feature tables.

Vocab ordering matches gym/src/ash_sim/node_worker/tactical_encoding.mjs getCatalogVocab()
bit-for-bit: 0 = empty/pad, 1 = <UNK>, 2..N = exact lexicographically sorted catalog IDs
(except bonds, which follow gamedata.js numeric identifier then id order).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from ash_core import tactical_schema as tac

_ROOT = Path(__file__).resolve().parents[1]
_SP_VERSION_DIR = _ROOT / "sp/data/versions/act3autochess-v3_1_1"

PROF_LIST = (
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
)
SP_TYPES = (
    "INCREASE_WITH_TIME",
    "INCREASE_WHEN_ATTACK",
    "INCREASE_WHEN_TAKEN_DAMAGE",
    "ON_DEPLOY",
)
SKILL_TYPES = ("MANUAL", "AUTO", "PASSIVE")

ITEM_KINDS = (
    "passive",
    "passive_counter",
    "consume_on_equip",
    "consume_on_equip_or_delayed",
)
ITEM_CATEGORIES = (
    "STAT",
    "ON_HIT",
    "SURVIVAL",
    "RECRUIT",
    "ECONOMY",
    "BOND",
    "SP",
    "SET",
)

ENEMY_AC_TYPES = (
    "TIMES",
    "INVISIBLE",
    "REFLECTION",
    "REBORN",
    "ELEMENT",
    "DOT",
    "CRITIC",
    "FLY",
    "SPECIAL",
)
ENEMY_APPLY_WAYS = ("MELEE", "RANGED", "ALL", "NONE")
ENEMY_DMG_TYPES = ("phys", "arts", "none")
ENEMY_IMMUNITIES = ("stun", "frozen", "silence", "sleep", "levitate")
ENEMY_TAGS = (
    "sarkaz",
    "animated",
    "infection",
    "machine",
    "seamonster",
    "origen",
    "drone",
    "originiumartscraft",
    "other_rare",
)


def _load_json(name: str):
    return json.loads((_SP_VERSION_DIR / name).read_text("utf8"))


def _make_vocab(keys: list[str]) -> dict[str, int]:
    return {k: 2 + i for i, k in enumerate(keys)}


def _range_metrics(grid) -> tuple[float, float, float, float, float]:
    if not isinstance(grid, list) or not grid:
        return (1.0, 0.0, 0.0, 0.0, 1.0)
    fwd = back = side = 0.0
    self_only = len(grid) == 1
    for pt in grid:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        dr = float(pt[0] or 0)
        dc = float(pt[1] or 0)
        if dr != 0.0 or dc != 0.0:
            self_only = False
        if dc > fwd:
            fwd = dc
        if -dc > back:
            back = -dc
        if abs(dr) > side:
            side = abs(dr)
    return (float(len(grid)), fwd, back, side, 1.0 if self_only else 0.0)


def _walk_choice_keys(obj, out: set[str]) -> None:
    if isinstance(obj, list):
        for x in obj:
            _walk_choice_keys(x, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("id", "effectId", "choiceId") and isinstance(v, str) and v:
                out.add(v)
            _walk_choice_keys(v, out)


def _build_catalog():
    bonds_raw = _load_json("bonds.json")
    chess_raw = _load_json("chess.json")
    items_raw = _load_json("items.json")
    tokens_raw = _load_json("tokens.json")
    bands_raw = _load_json("bands.json")
    enemies_raw = _load_json("enemies.json")
    stages_raw = _load_json("stages.json")
    bosses_raw = _load_json("bosses.json")
    effects_raw = _load_json("effects.json")
    choices_raw = _load_json("choices.json")

    # 1. Deterministic vocabularies (matching tactical_encoding.mjs getCatalogVocab).
    bond_ids = sorted(
        bonds_raw.keys(),
        key=lambda k: (int(bonds_raw[k].get("identifier", 99)), k),
    )[: tac.TACTICAL_NUM_BONDS]
    bond_index = {b: i for i, b in enumerate(bond_ids)}
    bond_vocab = _make_vocab(bond_ids)

    chess_bases = sorted(
        {rec["baseId"] for rec in chess_raw.values() if isinstance(rec.get("baseId"), str) and rec["baseId"]}
    )
    chess_vocab = _make_vocab(chess_bases)
    # Re-deploying these operators may grant summons or fire a deploy trait.
    traits = {g["operatorTrait"]["charId"] for g in _load_json("garrisons.json").values()
              if g.get("operatorTrait")}
    special = {rec.get("baseId") for rec in chess_raw.values()
               if rec.get("tokens") or rec.get("isDiy") or rec.get("charId") in traits}
    plain_chess = frozenset(v for k, v in chess_vocab.items() if k not in special)

    item_keys = sorted(items_raw.keys())
    item_vocab = _make_vocab(item_keys)

    token_keys = sorted(tokens_raw.keys())
    token_vocab = _make_vocab(token_keys)

    band_keys = sorted(bands_raw.keys())
    band_vocab = _make_vocab(band_keys)

    enemy_keys = sorted(enemies_raw.keys())
    enemy_vocab = _make_vocab(enemy_keys)

    stage_keys = sorted(stages_raw.keys())
    stage_vocab = _make_vocab(stage_keys)

    boss_keys = sorted(bosses_raw.keys())
    boss_vocab = _make_vocab(boss_keys)

    tile_set = {"tile_forbidden"}
    for st in stages_raw.values():
        for tdef in (st.get("tiles") or {}).values():
            if tdef and tdef.get("tileKey"):
                tile_set.add(str(tdef["tileKey"]))
    tile_vocab = _make_vocab(sorted(tile_set))

    card_set = set(effects_raw.keys())
    _walk_choice_keys(choices_raw, card_set)
    for b in bands_raw.values():
        if b.get("effectId"):
            card_set.add(str(b["effectId"]))
        for sk in b.get("skills") or ():
            if sk.get("effectId"):
                card_set.add(str(sk["effectId"]))
    card_vocab = _make_vocab(sorted(card_set))

    subprof_set = {
        str(rec["subProfessionId"])
        for rec in chess_raw.values()
        if rec.get("subProfessionId")
    }
    diy_path = _ROOT / "loadouts/mumu-v3_1_1/diy.json"
    diy_cfg = json.loads(diy_path.read_text("utf8")) if diy_path.is_file() else {}
    loadout_path = _ROOT / "loadouts/mumu-v3_1_1/loadout.json"
    loadout_cfg = json.loads(loadout_path.read_text("utf8")) if loadout_path.is_file() else {}
    backups_units = _load_json("backups.json").get("units") or {}
    for cfg in diy_cfg.values():
        bu = backups_units.get(cfg.get("charId"))
        if isinstance(bu, dict) and bu.get("subProfessionId"):
            subprof_set.add(str(bu["subProfessionId"]))
    subprof_keys = sorted(subprof_set)
    subprof_vocab = {k: 1 + i for i, k in enumerate(subprof_keys)}

    # 2. Chess static catalog + 26-dim bond LUT + sub-profession index.
    n_chess = 2 + len(chess_bases)
    chess_bond_lut = torch.zeros((n_chess, tac.TACTICAL_NUM_BONDS), dtype=torch.float32)
    chess_subprof_lut = torch.zeros(n_chess, dtype=torch.long)
    chess_cat_dim = 47
    chess_catalog = torch.zeros((n_chess, chess_cat_dim), dtype=torch.float32)

    base_rec_by_id = {}
    for cid, rec in chess_raw.items():
        base_id = rec.get("baseId")
        if not base_id:
            continue
        if cid == base_id or base_id not in base_rec_by_id:
            base_rec_by_id[base_id] = rec

    def _extend_range_grid(grid, extend: int):
        if not isinstance(grid, list) or not grid or extend <= 0:
            return grid
        seen = set()
        out = []
        max_by_row: dict[int, int] = {}
        for pt in grid:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            dr, dc = int(pt[0]), int(pt[1])
            if (dr, dc) not in seen:
                seen.add((dr, dc))
                out.append([dr, dc])
            if dr not in max_by_row or dc > max_by_row[dr]:
                max_by_row[dr] = dc
        for dr, mx in max_by_row.items():
            for k in range(1, min(extend, 12) + 1):
                if (dr, mx + k) not in seen:
                    seen.add((dr, mx + k))
                    out.append([dr, mx + k])
        return out

    for base_id, cid_idx in chess_vocab.items():
        rec = dict(base_rec_by_id[base_id])
        # Apply MuMu loadout skill and module selections (matching sp/shared/loadoutRecord.js).
        lo = loadout_cfg.get(base_id)
        if isinstance(lo, dict):
            want_sk = lo.get("skill")
            if isinstance(want_sk, int):
                for sk_cand in rec.get("skills") or ():
                    if isinstance(sk_cand, dict) and sk_cand.get("index") == want_sk:
                        rec["skill"] = sk_cand
                        break
            sk_now = rec.get("skill") if isinstance(rec.get("skill"), dict) else None
            if sk_now and isinstance(sk_now.get("rangeGrid"), list) and sk_now["rangeGrid"]:
                if sk_now.get("passiveRange") is True or "被动效果：攻击范围扩大" in str(sk_now.get("desc") or ""):
                    rec["rangeGrid"] = sk_now["rangeGrid"]
            want_mod = lo.get("module")
            mod_src = chess_raw.get(rec.get("goldenId") or "") or rec
            if isinstance(want_mod, str) and want_mod and want_mod != "none":
                mod = next(
                    (
                        m
                        for m in (mod_src.get("modules") or ())
                        if isinstance(m, dict) and m.get("uniEquipId") == want_mod
                    ),
                    None,
                )
                if isinstance(mod, dict):
                    attr = mod.get("attr")
                    if isinstance(attr, dict) and attr:
                        composed_stats = dict(rec.get("stats") or {})
                        for ak, av in attr.items():
                            if isinstance(av, (int, float)):
                                composed_stats[ak] = float(composed_stats.get(ak) or 0.0) + float(av)
                        rec["stats"] = composed_stats
                    trait = mod.get("traitOverride") or mod_src.get("traitBase") or mod_src.get("trait") or {}
                    if isinstance(trait, dict):
                        if trait.get("rangeExpand") is True or "攻击范围扩大" in str(trait.get("moduleDesc") or ""):
                            mg = next(
                                (
                                    tc.get("rangeGrid")
                                    for tc in (mod.get("talentChanges") or ())
                                    if isinstance(tc, dict)
                                    and tc.get("talentIndex") == -1
                                    and isinstance(tc.get("rangeGrid"), list)
                                    and tc["rangeGrid"]
                                ),
                                None,
                            )
                            if mg:
                                rec["rangeGrid"] = mg
                        if not (trait.get("modeOnly") is True or "集成战略" in str(trait.get("moduleDesc") or "")):
                            ext = int((trait.get("bb") or {}).get("ability_range_forward_extend") or 0)
                            if ext > 0:
                                rec["rangeGrid"] = _extend_range_grid(rec.get("rangeGrid"), ext)
        # Merge pinned DIY loadout operator attributes (e.g. Wis'adel, Chen3, Morphs, Exusiai2).
        if base_id in diy_cfg:
            dcfg = diy_cfg[base_id]
            bu = backups_units.get(dcfg.get("charId"))
            if isinstance(bu, dict):
                forms = bu.get("forms")
                f0 = None
                if isinstance(forms, dict) and forms:
                    f0 = forms.get("2/60/7/1") or next(iter(forms.values()))
                elif isinstance(forms, list) and forms:
                    f0 = forms[0]
                for k in ("profession", "subProfessionId", "position"):
                    if bu.get(k):
                        rec[k] = bu[k]
                if isinstance(f0, dict):
                    for k in ("stats", "rangeGrid", "dmgType", "canHitFly", "tokens"):
                        if f0.get(k) is not None:
                            rec[k] = f0[k]
                    sks = f0.get("skills") or []
                    sk_i = int(dcfg.get("skillIndex") or 0)
                    if 0 <= sk_i < len(sks):
                        rec["skill"] = sks[sk_i]
        for bid in rec.get("bonds") or ():
            b_i = bond_index.get(bid)
            if b_i is not None:
                chess_bond_lut[cid_idx, b_i] = 1.0
        sp_id = rec.get("subProfessionId")
        if sp_id in subprof_vocab:
            chess_subprof_lut[cid_idx] = subprof_vocab[sp_id]

        b_sz, b_fwd, b_back, b_side, b_self = _range_metrics(rec.get("rangeGrid"))
        sk = rec.get("skill") if isinstance(rec.get("skill"), dict) else None
        has_sk = sk is not None
        sk_grid = (sk.get("rangeGrid") if sk else None) or rec.get("rangeGrid")
        s_sz, s_fwd, s_back, s_side, s_self = _range_metrics(sk_grid)
        sk_expands = 1.0 if (sk and sk.get("rangeGrid") and s_sz > b_sz) else 0.0

        init_sp = float(sk.get("initSp") or 0.0) if sk else 0.0
        sp_cost = float(sk.get("spCost") or 0.0) if sk else 0.0
        dur = float(sk.get("duration") or 0.0) if sk else 0.0
        ready_ratio = min(1.5, init_sp / max(1.0, sp_cost)) if has_sk and sp_cost > 0 else (1.0 if has_sk else 0.0)
        sp_gap = min(2.0, max(0.0, sp_cost - init_sp) / 60.0) if has_sk else 0.0
        dur_pos = min(2.0, max(0.0, dur) / 40.0) if has_sk and dur > 0 else 0.0
        is_inf_dur = 1.0 if (has_sk and dur < 0) else 0.0
        is_inst_sk = 1.0 if (has_sk and dur == 0) else 0.0

        sp_type = sk.get("spType") if sk else None
        sk_type = sk.get("skillType") if sk else None
        multi_charge = 1.0 if (sk and int(sk.get("maxChargeTime") or 1) > 1) else 0.0

        stats = rec.get("stats") or {}
        pos = rec.get("position") or ""
        prof = rec.get("profession") or ""
        dmg_t = rec.get("dmgType") or ""
        is_healer = 1.0 if (dmg_t == "heal" or prof == "MEDIC") else 0.0

        feat = [
            min(2.0, b_sz / 20.0),
            min(1.5, b_fwd / 5.0),
            min(1.5, b_back / 3.0),
            min(1.5, b_side / 3.0),
            b_self,
            min(2.0, s_sz / 25.0),
            min(1.5, s_fwd / 5.0),
            min(1.5, s_back / 3.0),
            min(1.5, s_side / 3.0),
            s_self,
            sk_expands,
            1.0 if has_sk else 0.0,
            min(2.0, init_sp / 60.0),
            min(2.0, sp_cost / 60.0),
            ready_ratio,
            sp_gap,
            dur_pos,
            is_inf_dur,
            is_inst_sk,
            *[1.0 if sp_type == t else 0.0 for t in SP_TYPES],
            *[1.0 if sk_type == t else 0.0 for t in SKILL_TYPES],
            multi_charge,
            float(rec.get("tier") or 1) / 6.0,
            1.0 if pos == "RANGED" else 0.0,
            1.0 if pos in ("RANGED", "ALL") else 0.0,
            1.0 if (rec.get("canHitFly") or pos == "RANGED") else 0.0,
            1.0 if dmg_t == "arts" else 0.0,
            is_healer,
            1.0 if (rec.get("tokens") or ()) else 0.0,
            min(2.0, float(stats.get("respawnTime") or 0.0) / 80.0),
            min(1.5, float(stats.get("blockCnt") or 0.0) / 4.0),
            min(2.0, max(0.2, float(stats.get("bat") or 1.0)) / 2.0),
            min(2.0, math.log1p(max(0.0, float(stats.get("maxHp") or 0.0))) / 10.0),
            min(2.0, math.log1p(max(0.0, float(stats.get("atk") or 0.0))) / 8.0),
            *[1.0 if prof == p else 0.0 for p in PROF_LIST],
        ]
        assert len(feat) == chess_cat_dim
        chess_catalog[cid_idx] = torch.tensor(feat, dtype=torch.float32)

    # 3. Item static catalog + 26-dim bond LUT (100% zero collision).
    n_items = 2 + len(item_keys)
    item_bond_lut = torch.zeros((n_items, tac.TACTICAL_NUM_BONDS), dtype=torch.float32)
    item_cat_dim = 32
    item_catalog = torch.zeros((n_items, item_cat_dim), dtype=torch.float32)

    for item_id, idx in item_vocab.items():
        rec = items_raw[item_id]
        gb = rec.get("giveBondId")
        if gb in bond_index:
            item_bond_lut[idx, bond_index[gb]] = 1.0

        params = dict(rec.get("params") or {})
        buff_keys = []
        for bf in rec.get("buffs") or ():
            if isinstance(bf, dict):
                if bf.get("key"):
                    buff_keys.append(str(bf["key"]))
                bb = bf.get("bb")
                if isinstance(bb, dict):
                    for bk, bv in bb.items():
                        if isinstance(bv, (int, float)) and bk not in params:
                            params[bk] = bv
        bstr = " ".join(buff_keys).lower()

        def _num(keys):
            for k in keys:
                v = params.get(k)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    return float(v)
            return 0.0

        atk_v = _num(("atk", "ATK", "atk_scale"))
        if abs(atk_v) > 5.0:
            atk_v /= 1000.0
        aspd_v = _num(("attack_speed", "attackSpeed", "ASPD")) / 50.0
        hp_v = _num(("max_hp", "maxHp", "MAX_HP"))
        if abs(hp_v) > 5.0:
            hp_v /= 5000.0
        def_v = _num(("def", "DEF"))
        if abs(def_v) > 5.0:
            def_v /= 500.0
        res_v = _num(("magic_resistance", "res", "RES"))
        if abs(res_v) > 2.0:
            res_v /= 50.0
        dmg_scale = _num(("damage_scale", "dmg_scale"))
        block_v = _num(("block_cnt", "blockCnt")) / 3.0
        taunt_v = _num(("taunt_level", "tauntLevel")) / 2.0
        sp_v = _num(("sp", "sp_recovery", "initial_sp", "sp_recovery_per_sec")) / 20.0

        cat = rec.get("category") or ""
        cat_norm = "BOND" if cat in ("BOND", "BOND_GRANT") else cat
        kind = rec.get("kind") or ""

        feat = [
            float(rec.get("tier") or 1) / 6.0,
            min(2.0, float(rec.get("price") or 0) / 10.0),
            1.0 if rec.get("isGolden") else 0.0,
            1.0 if rec.get("mergeable") else 0.0,
            1.0 if rec.get("canFuse") else 0.0,
            1.0 if gb else 0.0,
            1.0 if rec.get("requiresBondId") else 0.0,
            *[1.0 if kind == k else 0.0 for k in ITEM_KINDS],
            *[1.0 if cat_norm == c else 0.0 for c in ITEM_CATEGORIES],
            max(-2.0, min(2.0, atk_v)),
            max(-2.0, min(2.0, aspd_v)),
            max(-2.0, min(2.0, hp_v)),
            max(-2.0, min(2.0, def_v)),
            max(-2.0, min(2.0, res_v)),
            max(-2.0, min(2.0, dmg_scale)),
            max(-1.0, min(2.0, block_v)),
            max(-1.0, min(2.0, taunt_v)),
            max(-2.0, min(2.0, sp_v)),
            1.0 if "coin" in bstr else 0.0,
            1.0 if ("bond_layer" in bstr or "act_bond" in bstr) else 0.0,
            1.0 if ("upgrade_char" in bstr or "next_gold" in bstr) else 0.0,
            1.0 if any(w in bstr for w in ("take_shop", "spe_goods", "recr_gift", "reward")) else 0.0,
        ]
        assert len(feat) == item_cat_dim
        item_catalog[idx] = torch.tensor(feat, dtype=torch.float32)

    # 4. Enemy static catalog (official acTypes, range, dmgType, immunities, tags).
    n_enemies = 2 + len(enemy_keys)
    enemy_cat_dim = 38
    enemy_catalog = torch.zeros((n_enemies, enemy_cat_dim), dtype=torch.float32)
    named_tags = set(ENEMY_TAGS[:-1])

    for ekey, idx in enemy_vocab.items():
        rec = enemies_raw[ekey]
        st = rec.get("stats") or {}
        ac = set(rec.get("acTypes") or ())
        rr = float(st.get("rangeRadius") or 0.0)
        apply_way = str(rec.get("applyWay") or "NONE")
        dmg_t = str(st.get("dmgType") or "none")
        bat = max(0.2, float(st.get("bat") or 1.0))
        mass = float(st.get("massLevel") or 0.0)
        hp_rec = max(0.0, float(st.get("hpRecoveryPerSec") or 0.0))
        imm = st.get("immunities") if isinstance(st.get("immunities"), dict) else {}
        tags = set(rec.get("tags") or ())
        has_rare_tag = bool(tags - named_tags)
        is_fly = bool(rec.get("isFlyEnemy") or st.get("motion") == "FLY")

        feat = [
            *[1.0 if t in ac else 0.0 for t in ENEMY_AC_TYPES],
            min(1.5, rr / 6.0) if rr < 10.0 else 1.5,
            1.0 if rr >= 10.0 else 0.0,
            *[1.0 if apply_way == aw else 0.0 for aw in ENEMY_APPLY_WAYS],
            *[1.0 if dmg_t == dt else 0.0 for dt in ENEMY_DMG_TYPES],
            min(2.5, bat / 4.0),
            min(2.0, mass / 6.0),
            min(2.0, math.log1p(hp_rec) / 6.0),
            1.0 if (rec.get("skills") or ()) else 0.0,
            1.0 if (rec.get("summons") or ()) else 0.0,
            1.0 if is_fly else 0.0,
            *[1.0 if bool(imm.get(im)) else 0.0 for im in ENEMY_IMMUNITIES],
            *[1.0 if tg in tags else 0.0 for tg in ENEMY_TAGS[:-1]],
            1.0 if has_rare_tag else 0.0,
        ]
        assert len(feat) == enemy_cat_dim
        enemy_catalog[idx] = torch.tensor(feat, dtype=torch.float32)

    # 5. Band static catalog + 26-dim bond LUT.
    n_bands = 2 + len(band_keys)
    band_bond_lut = torch.zeros((n_bands, tac.TACTICAL_NUM_BONDS), dtype=torch.float32)
    band_cat_dim = 5
    band_catalog = torch.zeros((n_bands, band_cat_dim), dtype=torch.float32)
    for bid, idx in band_vocab.items():
        rec = bands_raw[bid]
        bb = rec.get("bondIds") or ()
        for b in bb:
            bi = bond_index.get(b)
            if bi is not None:
                band_bond_lut[idx, bi] = 1.0
        skills = rec.get("skills") or ()
        has_active = any(isinstance(s, dict) and s.get("type") == "ACTIVE" for s in skills)
        has_passive = bool(rec.get("buffs")) and not has_active
        band_catalog[idx] = torch.tensor(
            [
                min(1.5, float(rec.get("totalHp") or 28) / 45.0),
                1.0 if has_active else 0.0,
                1.0 if has_passive else 0.0,
                1.0 if rec.get("bandType") == "GENERAL" else 0.0,
                min(1.5, len(bb) / 4.0),
            ],
            dtype=torch.float32,
        )

    return {
        "plain_chess": plain_chess,
        "bond_ids": bond_ids,
        "vocabs": {
            "chess": chess_vocab,
            "item": item_vocab,
            "token": token_vocab,
            "band": band_vocab,
            "bond": bond_vocab,
            "enemy": enemy_vocab,
            "tile": tile_vocab,
            "stage": stage_vocab,
            "boss": boss_vocab,
            "card": card_vocab,
            "subprof": subprof_vocab,
        },
        "chess_bond_lut": chess_bond_lut,
        "chess_subprof_lut": chess_subprof_lut,
        "chess_catalog": chess_catalog,
        "item_bond_lut": item_bond_lut,
        "item_catalog": item_catalog,
        "enemy_catalog": enemy_catalog,
        "band_bond_lut": band_bond_lut,
        "band_catalog": band_catalog,
    }


_DATA = _build_catalog()
BOND_IDS: list[str] = _DATA["bond_ids"]
PLAIN_CHESS = _DATA["plain_chess"]
VOCABS: dict[str, dict[str, int]] = _DATA["vocabs"]

CHESS_VOCAB_SIZE = 2 + len(VOCABS["chess"])
ITEM_VOCAB_SIZE = 2 + len(VOCABS["item"])
TOKEN_VOCAB_SIZE = 2 + len(VOCABS["token"])
BAND_VOCAB_SIZE = 2 + len(VOCABS["band"])
BOND_VOCAB_SIZE = 2 + len(VOCABS["bond"])
ENEMY_VOCAB_SIZE = 2 + len(VOCABS["enemy"])
TILE_VOCAB_SIZE = 2 + len(VOCABS["tile"])
STAGE_VOCAB_SIZE = 2 + len(VOCABS["stage"])
BOSS_VOCAB_SIZE = 2 + len(VOCABS["boss"])
CARD_VOCAB_SIZE = 2 + len(VOCABS["card"])
SUBPROF_VOCAB_SIZE = 1 + len(VOCABS["subprof"])

CHESS_BOND_LUT: torch.Tensor = _DATA["chess_bond_lut"]
CHESS_SUBPROF_LUT: torch.Tensor = _DATA["chess_subprof_lut"]
CHESS_CATALOG: torch.Tensor = _DATA["chess_catalog"]
ITEM_BOND_LUT: torch.Tensor = _DATA["item_bond_lut"]
ITEM_CATALOG: torch.Tensor = _DATA["item_catalog"]
ENEMY_CATALOG: torch.Tensor = _DATA["enemy_catalog"]
BAND_BOND_LUT: torch.Tensor = _DATA["band_bond_lut"]
BAND_CATALOG: torch.Tensor = _DATA["band_catalog"]

CHESS_CATALOG_DIM = int(CHESS_CATALOG.shape[1])
ITEM_CATALOG_DIM = int(ITEM_CATALOG.shape[1])
ENEMY_CATALOG_DIM = int(ENEMY_CATALOG.shape[1])
BAND_CATALOG_DIM = int(BAND_CATALOG.shape[1])


def catalog_id(domain: str, raw_id: str | None) -> int:
    """Exact catalog ID lookup matching tactical_encoding.mjs (0=empty, 1=<UNK>, 2..N=exact)."""
    if not raw_id:
        return 0
    return VOCABS[domain].get(str(raw_id), 1)
