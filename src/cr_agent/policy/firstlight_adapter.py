"""視覺 GameState 與 FirstLight V4 觀測之間的座標、手牌與遮罩轉接。

FirstLight 的模型座標把己方放在下方。原生 owner 1 會把 y 鏡射過來；
cr-pro-agent 的連續座標本來就是己方左下為原點、y 朝向對手，所以這裡不再翻面，
只把閉區間 [0, 18] x [0, 32] 收到 V4 的半開格子 [0, 18) x [0, 32)。

物理合法格只描述河道、橋、塔座與卡牌部署範圍，不含出牌偏好。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from cr_agent.estimator.clock import GAMEPLAY_END_S, REGULATION_S
from cr_agent.perception.hp_reader import estimate_tower_abs_hp
from cr_agent.policy import spell_view
from cr_agent.policy.firstlight_names import _adapter_names
from cr_agent.policy.firstlight_v4.catalogs import UNKNOWN_CARD_VOCAB_ID
from cr_agent.policy.firstlight_v4.config import (
    CARD_RUNTIME_FEATURE_NAMES,
    CHILD_FEATURE_NAMES,
    GROUP_FEATURE_NAMES,
    MATCH_SCALAR_NAMES,
    TOWER_FEATURE_NAMES,
)
from cr_agent.policy.firstlight_v4.names import ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES
from cr_agent.policy.firstlight_v4.tensors import (
    CANDIDATE_ABILITY,
    TARGET_GRID,
    TARGET_NONE,
    ActionCandidatesV4,
    ActiveEffectSetV4,
    BattleGroupSetV4,
    CardSetV4,
    EventSetV4,
    PreviousActionV4,
    RelationEdgesV4,
    TowerSetV4,
    UniversalSemanticBatchV4,
)
from cr_agent.state.schemas import ActionCommand, CHAMPION_ABILITIES, GameState, ability_action, play_action, wait_action
from cr_agent.state.tables import Catalog, resolve_card_name


BOARD_WIDTH = 18.0
BOARD_HEIGHT = 32.0
GRID_WIDTH = 18
GRID_HEIGHT = 32
# tensorizer clamps live positions to board_size - 1e-4.
_HALF_OPEN = 1e-4
UNKNOWN_VOCAB = UNKNOWN_CARD_VOCAB_ID
_OWN_HALF_ROWS = 16
_OWN_TERRITORY_MAX_ROW = 16
_POCKET_MIN_ROW = 17
_POCKET_MAX_ROW = 22
_HALF_SPELLS = frozenset({"the_log", "barbarian_barrel"})
_OWN_TERRITORY_SPELLS = frozenset({"heal", "merge_maiden"})
_FULL_ARENA_DEPLOYS = frozenset({"miner", "goblin_drill"})

_TOWERS = (
    # 世界座標 / 1000。國王塔中心是 (9000, 3000) 與鏡射後的 (9000, 29000)。
    ("king", 0, "ally_king", (9.0, 3.0)),
    ("princess_left", 0, "ally_left", (3.5, 6.5)),
    ("princess_right", 0, "ally_right", (14.5, 6.5)),
    ("king", 1, "enemy_king", (9.0, 29.0)),
    ("princess_left", 1, "enemy_left", (3.5, 25.5)),
    ("princess_right", 1, "enemy_right", (14.5, 25.5)),
)
_TOWER_TYPE = {"king": 0, "princess_left": 1, "princess_right": 2}


def _bottom_walkable(x: int, y: int) -> bool:
    if y == 0:
        return 5 <= x <= 11
    if 1 <= y <= 3:
        return x <= 6 or x >= 10
    if 4 <= y <= 13:
        return True
    if y == 14:
        return 1 <= x <= 16
    if 15 <= y <= 16:
        return x in (2, 3, 13, 14)
    return False


def terrain_walkable(x: int, y: int) -> bool:
    if not (0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT):
        return False
    return _bottom_walkable(x, y) if y <= 16 else _bottom_walkable(x, 31 - y)


def building_terrain_walkable(x: int, y: int) -> bool:
    return y not in {0, 15, 16, 31} and terrain_walkable(x, y)


# v15 原生塔座：國王塔 4×4、公主塔 3×3，中心是世界座標。格子中心落在矩形內就不可部署。
_CELL_UNITS = 1000
_WORLD_HEIGHT_UNITS = GRID_HEIGHT * _CELL_UNITS


def _footprint_cells(center_x: int, center_y: int, size: int) -> frozenset[tuple[int, int]]:
    span = size * _CELL_UNITS
    found: list[tuple[int, int]] = []
    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            world_x = x * _CELL_UNITS + _CELL_UNITS // 2
            world_y = y * _CELL_UNITS + _CELL_UNITS // 2
            if abs(world_x - center_x) * 2 < span and abs(world_y - center_y) * 2 < span:
                found.append((x, y))
    return frozenset(found)


def _enemy_center_y(bottom_y: int) -> int:
    return _WORLD_HEIGHT_UNITS - bottom_y


_TOWER_FOOTPRINTS = {
    "ally_king": _footprint_cells(9000, 3000, 4),
    "ally_left": _footprint_cells(3500, 6500, 3),
    "ally_right": _footprint_cells(14500, 6500, 3),
    "enemy_king": _footprint_cells(9000, _enemy_center_y(3000), 4),
    "enemy_left": _footprint_cells(3500, _enemy_center_y(6500), 3),
    "enemy_right": _footprint_cells(14500, _enemy_center_y(6500), 3),
}


# 血條比例。滿血開局常常沒有血條，讀到 None 不是破塔。
_TOWER_HURT_MAX = 0.95
_TOWER_DEAD_MAX = 0.01
# lead_tower_up 從這一秒起到正規時間結束有效。
_LEAD_LATE_S = 145.0


def _bar_reading(tower) -> float | None:
    """血條比例。沒有血條時，只有讀到幾乎為 0 的數字才算直接擊破。"""

    if tower is None:
        return None
    if tower.hp_ratio is not None:
        return float(tower.hp_ratio)
    if tower.hp is not None and float(tower.hp) <= _TOWER_DEAD_MAX:
        return float(tower.hp)
    return None


def _blocked_tower_cells(destroyed_enemy_lanes: frozenset[str]) -> frozenset[tuple[int, int]]:
    blocked: set[tuple[int, int]] = set()
    blocked.update(_TOWER_FOOTPRINTS["ally_king"])
    blocked.update(_TOWER_FOOTPRINTS["ally_left"])
    blocked.update(_TOWER_FOOTPRINTS["ally_right"])
    blocked.update(_TOWER_FOOTPRINTS["enemy_king"])
    if "left" not in destroyed_enemy_lanes:
        blocked.update(_TOWER_FOOTPRINTS["enemy_left"])
    if "right" not in destroyed_enemy_lanes:
        blocked.update(_TOWER_FOOTPRINTS["enemy_right"])
    return frozenset(blocked)


def _base_own_territory(y: int) -> bool:
    return y <= _OWN_TERRITORY_MAX_ROW


def _own_pocket(x: int, y: int, destroyed_enemy_lanes: frozenset[str]) -> bool:
    if not (_POCKET_MIN_ROW <= y <= _POCKET_MAX_ROW):
        return False
    return ("left" in destroyed_enemy_lanes and x <= 8) or ("right" in destroyed_enemy_lanes and x >= 9)


def _own_zone(x: int, y: int, destroyed_enemy_lanes: frozenset[str]) -> bool:
    return _base_own_territory(y) or _own_pocket(x, y, destroyed_enemy_lanes)


_SMALL_BUILDINGS = frozenset({"tesla"})


def _physical_mask_for(
    *,
    card_name: str | None,
    card_kind: str,
    ready: bool,
    state: GameState,
    destroyed: frozenset[str],
) -> list[list[bool]]:
    del ready, state
    resolved = resolve_card_name(card_name) if card_name else None
    blocked = _blocked_tower_cells(destroyed)
    half_spell = resolved in _HALF_SPELLS
    own_territory_spell = resolved in _OWN_TERRITORY_SPELLS
    full_deploy = resolved in _FULL_ARENA_DEPLOYS
    # 一般法術可落在全場 576 格。治療與合併侍女走己方部隊範圍。
    full_spell = card_kind == "spell" and not half_spell and not full_deploy and not own_territory_spell
    spell_deploy = full_deploy and card_kind == "spell"
    building = card_kind == "building" and not full_deploy
    # 建築占 3×3 格（特斯拉 2×2），整塊都要能放，否則遊戲會把它推到旁邊。
    # 12/27 實機 428 次加農砲：符合的 258 次有 10 次被移動，不符合的 170 次有 161 次。
    wide = building and resolved not in _SMALL_BUILDINGS

    def open_ground(x: int, y: int) -> bool:
        ground = building_terrain_walkable(x, y) if building else terrain_walkable(x, y)
        return _own_zone(x, y, destroyed) and ground and (x, y) not in blocked

    rows: list[list[bool]] = []
    for y in range(GRID_HEIGHT):
        row: list[bool] = []
        for x in range(GRID_WIDTH):
            on_tower = (x, y) in blocked
            if full_spell:
                legal = True
            elif half_spell:
                legal = _own_zone(x, y, destroyed)
            elif spell_deploy:
                # 墓園、哥布林桶可落河道，但不能壓在還站著的塔座上。
                legal = not on_tower
            elif full_deploy:
                # 礦工、哥布林鑽井走全場可走地形，再扣掉塔座。
                legal = terrain_walkable(x, y) and not on_tower
            elif wide:
                legal = all(open_ground(x + dx, y + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            else:
                legal = open_ground(x, y)
            row.append(bool(legal))
        rows.append(row)
    return rows


def cr_tile_to_firstlight(x: float, y: float) -> tuple[float, float]:
    """己方在下方的 cr 連續格，收進 V4 的半開棋盤。"""

    return (
        min(BOARD_WIDTH - _HALF_OPEN, max(0.0, float(x))),
        min(BOARD_HEIGHT - _HALF_OPEN, max(0.0, float(y))),
    )


def firstlight_to_cr_tile(fx: float, fy: float) -> tuple[float, float]:
    """V4 連續格回到 cr 的閉區間。己方仍在下方，不做紅藍鏡射。"""

    return (
        min(BOARD_WIDTH, max(0.0, float(fx))),
        min(BOARD_HEIGHT, max(0.0, float(fy))),
    )


def cell_to_cr_tile(cell: int) -> tuple[float, float]:
    """列主序格子 y * 18 + x 的中心，落在 [0, 18] x [0, 32]。"""

    width = int(BOARD_WIDTH)
    index = int(cell)
    return firstlight_to_cr_tile(index % width + 0.5, index // width + 0.5)


def opponent_elixir_point(state: GameState) -> float:
    """對手聖水區間補成一個點：中位數。"""

    elixir = state.opponent_elixir
    return (float(elixir.low) + float(elixir.high)) / 2.0


@lru_cache(maxsize=4096)
def _candidate_uid(visible: int, effective: int, slot: int) -> int:
    """跟上游 candidate_uid_v4 同一組欄位與 blake2b，部署列的身份才對得上。"""

    import hashlib
    import json

    payload = json.dumps(
        {
            "ability_vocab_id": 0,
            "effective_card_vocab_id": int(effective),
            "native_hand_slot": int(slot),
            "native_source_entity": -1,
            "variant": 0,
            "visible_card_vocab_id": int(visible),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False) & ((1 << 63) - 1)


def prototype_for(name: str, catalog: Catalog | None) -> str:
    """15.535.13 之後的新卡，用功能接近的舊卡做特徵編碼。"""

    stats = None if catalog is None else catalog.get(name)
    kind = "" if stats is None else stats.kind
    cost = 4 if stats is None else int(stats.cost)
    if kind == "spell":
        if cost <= 2:
            return "the_log"
        if cost <= 3:
            return "arrows"
        return "fireball"
    if kind == "building":
        return "cannon"
    if stats is not None and stats.air:
        return "bats"
    attack = None if stats is None else stats.attack_range
    if attack is not None and attack >= 4.5:
        return "musketeer"
    return "knight"


def _tensor(values, *, dtype):
    """torch.tensor for nested Python lists, several times faster on tiny ones."""
    import torch

    kind = {torch.long: np.int64, torch.float32: np.float32, torch.bool: np.bool_}[dtype]
    return torch.from_numpy(np.array(values, dtype=kind))


class FirstLightAdapter:
    def __init__(
        self,
        config,
        name_to_vocab: dict[str, int],
        raw_card_ids: tuple[int, ...],
        catalog: Catalog | None = None,
        *,
        legacy_names: bool = False,
    ) -> None:
        self.config = config
        raw_names = {str(key): int(value) for key, value in name_to_vocab.items()}
        # Evaluation-only baseline: keep the old live lookup and prototype fallback.
        self.names = raw_names if legacy_names else _adapter_names(raw_names, catalog)
        self.raw_card_ids = tuple(int(value) for value in raw_card_ids)
        self.catalog = catalog
        self.previous: dict | None = None
        self._offered: dict[int, tuple[str, int, int]] = {}  # 候選裡的技能，見 offered_ability
        self.resets = 0
        self.last_t = -1.0
        self._tower_hurt: set[str] = set()
        self._tower_down: set[str] = set()
        self._tower_ratios: dict[str, float] = {}
        # 現用版領先一塔、正規時間快結束時幾乎不出牌；開著時把那座倒塔當成還有血給它看。
        self.lead_tower_up = False
        self.shown_up: str | None = None

    def reset(self) -> None:
        self.previous = None
        self.shown_up = None
        self.resets += 1
        self.last_t = -1.0
        self._tower_hurt = set()
        self._tower_down = set()
        self._tower_ratios = {}

    def _sync_towers(self, state: GameState) -> None:
        ratios: dict[str, float] = {}
        for _kind, _owner, key, _default in _TOWERS:
            ratios[key] = self._advance_tower(key, state.towers.get(key))
        self._tower_ratios = ratios

    def _advance_tower(self, key: str, tower) -> float:
        """滿血無血條填 1.0。受過傷後血條消失，或直接讀到近 0，才填 0.0。"""

        if key in self._tower_down:
            reading = _bar_reading(tower)
            if reading is not None and reading > _TOWER_DEAD_MAX:
                # TowerBarTracker only reports a recovered bar after five confirming reads.
                self._tower_down.discard(key)
                if reading <= _TOWER_HURT_MAX:
                    self._tower_hurt.add(key)
                return float(reading)
            return 0.0
        reading = _bar_reading(tower)
        if reading is not None and reading <= _TOWER_DEAD_MAX:
            self._tower_down.add(key)
            return 0.0
        if reading is not None and reading <= _TOWER_HURT_MAX:
            self._tower_hurt.add(key)
            return float(reading)
        if reading is None and key in self._tower_hurt:
            self._tower_down.add(key)
            return 0.0
        if reading is None:
            return 1.0
        return float(reading)

    def _absolute_tower_hp(self, tower, ratio: float) -> tuple[float | None, float | None]:
        """有絕對血量時補上 /5000 兩欄。血條歸零但 hp 仍是滿血值，就把它當最大值。"""

        if tower is None or tower.hp is None:
            return None, None
        reading = tower.hp_ratio
        if reading is not None and float(reading) > 1e-6:
            current = float(tower.hp)
            return current, current / float(reading)
        if float(tower.hp) > 1.0 and ratio <= 0.0:
            return 0.0, float(tower.hp)
        if ratio > 0.0:
            return float(tower.hp), None
        return 0.0, None

    def _tower_to_show_up(self, state: GameState) -> str | None:
        """剛好領先一座側塔的正規時間最後 35 秒：要當成還有血的那座倒塔。"""

        if not self.lead_tower_up or not _LEAD_LATE_S <= float(state.elapsed_s) < REGULATION_S:
            return None
        down = {side: [key for key in (f"{side}_left", f"{side}_right") if self._tower_ratios.get(key, 1.0) <= 0.0]
                for side in ("ally", "enemy")}
        return down["enemy"][0] if len(down["enemy"]) - len(down["ally"]) == 1 else None

    def _full_enemy_tower_hp(self, state: GameState) -> float:
        """對手兩座側塔等級相同，所以看還站著的那座；兩座都倒就用 11 等估計，和實機、模擬的讀法一樣。"""

        for key in ("enemy_left", "enemy_right"):
            ratio = self._tower_ratios.get(key, 1.0)
            current, maximum = self._absolute_tower_hp(state.towers.get(key), ratio)
            if ratio > 0.0 and (maximum or ratio == 1.0 and current):
                return maximum or current
        return float(estimate_tower_abs_hp(1.0, "princess"))

    def _open_lanes(self) -> frozenset[str]:
        opened = set()
        if self._tower_ratios.get("enemy_left", 1.0) <= 0.0:
            opened.add("left")
        if self._tower_ratios.get("enemy_right", 1.0) <= 0.0:
            opened.add("right")
        return frozenset(opened)

    def note_time(self, state: GameState) -> None:
        self.last_t = float(state.elapsed_s)

    def needs_reset(self, state: GameState) -> bool:
        if state.screen != "battle":
            return True
        return float(state.elapsed_s) + 1e-3 < self.last_t

    def vocab_of(self, name: str | None) -> int:
        if not name:
            return UNKNOWN_VOCAB
        resolved = resolve_card_name(name)
        # The pieces of an elixir golem are read as the golem, as in training.
        found = self.names.get("elixir_golem" if resolved == "elixir_golemite" else resolved)
        if found is not None:
            return int(found)
        found = self.names.get(prototype_for(resolved, self.catalog))
        if found is not None:
            return int(found)
        return UNKNOWN_VOCAB

    def raw_of(self, vocab: int) -> int:
        index = int(vocab) - 2
        if 0 <= index < len(self.raw_card_ids):
            return int(self.raw_card_ids[index])
        return 0

    def card_cost(self, name: str | None, fallback: int) -> int:
        if self.catalog is not None and name:
            cost = self.catalog.cost(resolve_card_name(name))
            if cost is not None:
                return int(cost)
        return int(fallback or 0)

    def encode(self, state: GameState):
        import torch

        self._sync_towers(state)
        plan = self._candidates(state)
        own_cards = self._own_cards(state)
        batch = UniversalSemanticBatchV4(
            match_scalars=self._scalars(state, plan),
            own_cards=own_cards,
            opponent_cards=self._opponent_cards(state),
            towers=self._towers(state),
            groups=self._groups(state),
            active_effects=self._empty_effects(),
            events=self._empty_events(),
            relation_edges=self._empty_edges(),
            explicit_spatial_planes=self._planes(state),
            previous_action=self._previous_action(),
            candidates=self._candidate_tensors(state, plan),
        )
        return batch, plan

    def remember_action(self, vocab: int, form: int, cell: int, ability: int = 0) -> None:
        self.previous = {"vocab": int(vocab), "form": int(form), "cell": int(cell), "ability": int(ability)}

    def remember_wait(self) -> None:
        self.previous = None

    def offered_ability(self, index: int) -> tuple[str, int, int] | None:
        """剛編碼的這一步，第 index 個候選若是技能，回傳英雄名、牌的編號和技能編號。"""
        return self._offered.get(index)

    def command_from(self, output, plan: list[dict]) -> ActionCommand:
        actions = output.actions
        if int(actions.gate[0].item()) != 1 or int(actions.micro_action_count[0].item()) <= 0:
            self.remember_wait()
            return wait_action()
        index = int(actions.candidate_index[0, 0].item())
        legal = [item for item in plan if item["legal"]]
        button = self.offered_ability(index)
        if button is not None:
            name, vocab, ability_id = button
            self.remember_action(vocab, 0, -1, ability_id)
            return ability_action(name, reason="firstlight")
        if not 0 <= index < len(legal):
            self.remember_wait()
            return wait_action()
        chosen = legal[index]
        cell = int(actions.target_cell[0, 0].item())
        if cell < 0:
            x, y = 9.0, 12.0
        else:
            x, y = cell_to_cr_tile(cell)
        self.remember_action(chosen["vocab"], chosen["form"], cell if cell >= 0 else -1)
        return play_action(chosen["slot"], x, y, reason="firstlight")

    def _own_cards(self, state: GameState):
        deck = self._deck_vocabs(state)
        if deck is not None:
            return self._deck_cards(state, deck)
        return self._visible_own_cards(state)

    def _deck_vocabs(self, state: GameState) -> list[int] | None:
        names = [resolve_card_name(name) for name in state.own_deck if name]
        if len(names) != 8 or len(set(names)) != 8:
            return None
        vocabs = [self.vocab_of(name) for name in names]
        if any(vocab < 2 for vocab in vocabs) or len(set(vocabs)) != 8:
            return None
        return vocabs

    def _deck_cards(self, state: GameState, vocabs: list[int]):
        import torch

        width = int(self.config.card_runtime_feature_dim)
        info = {vocab: {"in_hand": False, "next": False, "evo": False} for vocab in vocabs}
        for slot in state.hand:
            vocab = self.vocab_of(slot.name) if slot.name else 0
            if vocab not in info:
                continue
            info[vocab]["in_hand"] = True
            info[vocab]["evo"] = bool(info[vocab]["evo"] or slot.evolution_ready)
        if state.next_card is not None and state.next_card.name:
            vocab = self.vocab_of(state.next_card.name)
            if vocab in info:
                info[vocab]["next"] = True
                info[vocab]["evo"] = bool(info[vocab]["evo"] or state.next_card.evolution_ready)
        ordered = sorted(info)
        ids = list(ordered)
        forms = [1 if info[vocab]["evo"] else 0 for vocab in ordered]
        roles = [[False, False] for _ in ordered]
        features = []
        self._own_row = {}
        for row_index, vocab in enumerate(ordered):
            row = [0.0] * width
            item = info[vocab]
            self._write_runtime(
                row,
                in_hand=item["in_hand"],
                is_next=item["next"],
                evo=item["evo"],
                revealed=False,
            )
            features.append(row)
            self._own_row[vocab] = row_index
        return CardSetV4(
            card_vocab_id=_tensor([ids], dtype=torch.long),
            runtime_form=_tensor([forms], dtype=torch.long),
            role_bits=_tensor([roles], dtype=torch.bool),
            runtime_features=_tensor([features], dtype=torch.float32),
            mask=torch.ones(1, 8, dtype=torch.bool),
        )

    def _visible_own_cards(self, state: GameState):
        import torch

        config = self.config
        width = int(config.card_runtime_feature_dim)
        rows: dict[int, dict] = {}
        for slot in state.hand:
            vocab = self._candidate_vocab(slot)
            # 亮著但沒辨識出的槽用 Unknown，網路才看得到這張手牌。
            if vocab < 2 and not (slot.ready and vocab == UNKNOWN_VOCAB):
                continue
            if vocab <= 0:
                continue
            row = rows.setdefault(vocab, {"in_hand": False, "next": False, "evo": False})
            row["in_hand"] = True
            row["evo"] = bool(row["evo"] or slot.evolution_ready)
        if state.next_card is not None and state.next_card.name:
            vocab = self.vocab_of(state.next_card.name)
            if vocab >= 2:
                row = rows.setdefault(vocab, {"in_hand": False, "next": False, "evo": False})
                row["next"] = True
                row["evo"] = bool(row["evo"] or state.next_card.evolution_ready)
        ordered = sorted(rows)[:8]
        ids = [0] * 8
        forms = [0] * 8
        roles = [[False, False] for _ in range(8)]
        features = [[0.0] * width for _ in range(8)]
        mask = [False] * 8
        self._own_row = {}
        for row_index, vocab in enumerate(ordered):
            info = rows[vocab]
            ids[row_index] = vocab
            mask[row_index] = True
            evo = bool(info["evo"])
            if evo:
                forms[row_index] = 1
            self._write_runtime(
                features[row_index],
                in_hand=info["in_hand"],
                is_next=info["next"],
                evo=evo,
                revealed=False,
            )
            self._own_row[vocab] = row_index
        return CardSetV4(
            card_vocab_id=_tensor([ids], dtype=torch.long),
            runtime_form=_tensor([forms], dtype=torch.long),
            role_bits=_tensor([roles], dtype=torch.bool),
            runtime_features=_tensor([features], dtype=torch.float32),
            mask=_tensor([mask], dtype=torch.bool),
        )

    def _write_runtime(self, row: list[float], *, in_hand: bool, is_next: bool, evo: bool, revealed: bool) -> None:
        width = len(row)
        named = {
            "in_hand": 1.0 if in_hand else 0.0,
            "is_next_card": 1.0 if is_next else 0.0,
            "revealed": 1.0 if revealed else 0.0,
            "evolution_state_known": 1.0 if evo else 0.0,
            "evolution_ready": 1.0 if evo else 0.0,
        }
        if getattr(self.config, "neutralize_pending_ticks_remaining", False):
            named["pending_ticks_remaining_over_20"] = 0.0
        for name, value in named.items():
            if name not in CARD_RUNTIME_FEATURE_NAMES:
                continue
            index = CARD_RUNTIME_FEATURE_NAMES.index(name)
            if index < width:
                row[index] = value

    def _opponent_cards(self, state: GameState):
        import torch

        width = int(self.config.card_runtime_feature_dim)
        cycle = state.opponent_cycle
        visible: list[int] = []
        sources: list[str | None] = []
        if cycle.hand:
            sources.extend(cycle.hand)
        sources.extend(cycle.known_cards)
        sources.extend(cycle.play_log)
        for name in sources:
            if not name:
                continue
            vocab = self.vocab_of(str(name))
            if vocab < 2 or vocab in visible:
                continue
            visible.append(vocab)
            if len(visible) == 8:
                break
        visible = sorted(visible)
        unknown_count = 8 - len(visible)
        ids = visible + [0] * unknown_count
        ids.append(UNKNOWN_VOCAB if unknown_count else 0)
        mask = [True] * len(visible) + [False] * unknown_count + [unknown_count > 0]
        features = [[0.0] * width for _ in range(9)]
        for row_index in range(len(visible)):
            self._write_runtime(features[row_index], in_hand=False, is_next=False, evo=False, revealed=True)
        if state.full_view:
            # How many other cards the opponent must play before this one can be back in hand.
            distance = CARD_RUNTIME_FEATURE_NAMES.index("public_cycle_distance_over_4")
            for later, name in enumerate(reversed(cycle.play_log[-4:])):
                vocab = self.vocab_of(str(name))
                if vocab in visible:
                    row = features[visible.index(vocab)]
                    row[distance] = max(row[distance], (4 - later) / 4)
        if unknown_count and "unknown_opponent_card_fraction" in CARD_RUNTIME_FEATURE_NAMES:
            index = CARD_RUNTIME_FEATURE_NAMES.index("unknown_opponent_card_fraction")
            if index < width:
                features[8][index] = unknown_count / 8.0
        return CardSetV4(
            card_vocab_id=_tensor([ids], dtype=torch.long),
            runtime_form=torch.zeros(1, 9, dtype=torch.long),
            role_bits=torch.zeros(1, 9, 2, dtype=torch.bool),
            runtime_features=_tensor([features], dtype=torch.float32),
            mask=_tensor([mask], dtype=torch.bool),
        )

    def _towers(self, state: GameState):
        import torch

        width = int(self.config.tower_feature_dim)
        hp_index = TOWER_FEATURE_NAMES.index("hitpoints_ratio")
        active_index = TOWER_FEATURE_NAMES.index("active")
        current_index = TOWER_FEATURE_NAMES.index("hitpoints_over_5000")
        maximum_index = TOWER_FEATURE_NAMES.index("max_hitpoints_over_5000")
        types, troops, owners, features, positions, extents, mask = [], [], [], [], [], [], []
        self.shown_up = self._tower_to_show_up(state)
        for kind, owner, key, default in _TOWERS:
            ratio = 1.0 if key == self.shown_up else float(self._tower_ratios.get(key, 1.0))
            alive = ratio > 0.0
            feature = [0.0] * width
            if hp_index < width:
                feature[hp_index] = ratio
            if active_index < width:
                feature[active_index] = 1.0 if alive else 0.0
            current, maximum = self._absolute_tower_hp(state.towers.get(key), ratio)
            if key == self.shown_up:
                current = maximum = self._full_enemy_tower_hp(state)
            if current is not None and current_index < width:
                feature[current_index] = current / 5000.0
            if maximum is not None and maximum_index < width:
                feature[maximum_index] = maximum / 5000.0
            if kind == "king" and state.full_view:
                # A king wakes when it is hit or loses a princess tower; both can be seen in play.
                lost = any(self._tower_ratios.get(other, 1.0) <= 0 for _, side, other, _ in _TOWERS if side == owner)
                feature[TOWER_FEATURE_NAMES.index("king_activated")] = float(ratio < 1 or lost)
            fx, fy = cr_tile_to_firstlight(*default)
            half = 2.0 if kind == "king" else 1.5
            types.append(_TOWER_TYPE[kind])
            troops.append(0 if kind == "king" else 1)
            owners.append(owner)
            features.append(feature)
            positions.append((fx, fy))
            extents.append((fx - half, fy - half, fx + half, fy + half))
            mask.append(True)
        return TowerSetV4(
            tower_type=_tensor([types], dtype=torch.long),
            tower_troop_type=_tensor([troops], dtype=torch.long),
            owner_type=_tensor([owners], dtype=torch.long),
            features=_tensor([features], dtype=torch.float32),
            position=_tensor([positions], dtype=torch.float32),
            extent=_tensor([extents], dtype=torch.float32),
            mask=_tensor([mask], dtype=torch.bool),
        )

    def _groups(self, state: GameState):
        import torch

        config = self.config
        units = [unit for unit in state.units if unit.side in {"ally", "enemy", "unknown"}][: int(config.max_battle_groups)]
        count = max(1, len(units))
        group_count = int(config.max_battle_groups)
        child_count = int(config.max_children_total)
        group_width = int(config.group_feature_dim)
        child_width = int(config.child_feature_dim)
        source, group_type, owner, form, gfeat, gpos, gext, gmask = [], [], [], [], [], [], [], []
        archetype, child_group, child_type, cfeat, cpos, cext, radius, cmask = [], [], [], [], [], [], [], []
        hp_name = "hitpoints_ratio"
        x_name = "x_over_board_width"
        y_name = "y_over_board_height"
        for index in range(count):
            present = index < len(units)
            unit = units[index] if present else None
            if unit is None:
                source.append(0)
                group_type.append(0)
                owner.append(2)
                form.append(0)
                gfeat.append([0.0] * group_width)
                gpos.append((0.0, 0.0))
                gext.append((0.0, 0.0, 0.0, 0.0))
                gmask.append(False)
                archetype.append(0)
                child_group.append(0)
                child_type.append(0)
                cfeat.append([0.0] * child_width)
                cpos.append((0.0, 0.0))
                cext.append((0.0, 0.0, 0.0, 0.0))
                radius.append(0.0)
                cmask.append(False)
                continue
            vocab = self.vocab_of(unit.name)
            fx, fy = cr_tile_to_firstlight(unit.x, unit.y)
            side = 0 if unit.side == "ally" else 1 if unit.side == "enemy" else 2
            building = unit.category == "building"
            half = 0.6 if building else spell_view.radius(unit)
            spell = spell_view.is_spell(unit)
            feature = [0.0] * group_width
            self._put(feature, GROUP_FEATURE_NAMES, "member_count_over_16", 1.0 / 16.0)
            hp = 0.0 if spell else 1.0 if unit.hp_ratio is None else float(unit.hp_ratio)
            self._put(feature, GROUP_FEATURE_NAMES, "mean_hitpoints_ratio", hp)
            child = [0.0] * child_width
            self._put(child, CHILD_FEATURE_NAMES, hp_name, hp)
            self._put(child, CHILD_FEATURE_NAMES, x_name, fx / BOARD_WIDTH)
            self._put(child, CHILD_FEATURE_NAMES, y_name, fy / BOARD_HEIGHT)
            if spell:
                spell_view.describe(unit, feature, child)
            source.append(vocab if vocab >= 2 else UNKNOWN_VOCAB)
            group_type.append(spell_view.AREA_GROUP if unit.category == spell_view.AREA else 0)
            owner.append(side)
            form.append(1 if unit.evolved or unit.category == "evolution" else 0)
            gfeat.append(feature)
            gpos.append((fx, fy))
            gext.append((fx - half, fy - half, fx + half, fy + half))
            gmask.append(True)
            archetype.append(UNKNOWN_VOCAB)
            child_group.append(index)
            child_type.append(1 if building else spell_view.CHILD_TYPE.get(unit.category, 0))
            cfeat.append(child)
            cpos.append((fx, fy))
            cext.append((fx - half, fy - half, fx + half, fy + half))
            radius.append(spell_view.radius(unit))
            cmask.append(True)
        while len(source) < group_count:
            source.append(0)
            group_type.append(0)
            owner.append(2)
            form.append(0)
            gfeat.append([0.0] * group_width)
            gpos.append((0.0, 0.0))
            gext.append((0.0, 0.0, 0.0, 0.0))
            gmask.append(False)
        while len(archetype) < child_count:
            archetype.append(0)
            child_group.append(0)
            child_type.append(0)
            cfeat.append([0.0] * child_width)
            cpos.append((0.0, 0.0))
            cext.append((0.0, 0.0, 0.0, 0.0))
            radius.append(0.0)
            cmask.append(False)
        return BattleGroupSetV4(
            source_card_vocab_id=_tensor([source], dtype=torch.long),
            group_type=_tensor([group_type], dtype=torch.long),
            owner_type=_tensor([owner], dtype=torch.long),
            runtime_form=_tensor([form], dtype=torch.long),
            features=_tensor([gfeat], dtype=torch.float32),
            position=_tensor([gpos], dtype=torch.float32),
            extent=_tensor([gext], dtype=torch.float32),
            mask=_tensor([gmask], dtype=torch.bool),
            child_archetype_id=_tensor([archetype], dtype=torch.long),
            child_group_index=_tensor([child_group], dtype=torch.long),
            child_type=_tensor([child_type], dtype=torch.long),
            child_features=_tensor([cfeat], dtype=torch.float32),
            child_position=_tensor([cpos], dtype=torch.float32),
            child_extent=_tensor([cext], dtype=torch.float32),
            child_radius=_tensor([radius], dtype=torch.float32),
            child_mask=_tensor([cmask], dtype=torch.bool),
        )

    def _planes(self, state: GameState):
        import torch

        config = self.config
        planes = torch.zeros(1, int(config.explicit_spatial_channels), int(config.board_height), int(config.board_width))
        for unit in state.units:
            if unit.side not in {"ally", "enemy"} or unit.category == spell_view.AREA:
                continue
            fx, fy = cr_tile_to_firstlight(unit.x, unit.y)
            cell_x = min(int(config.board_width) - 1, max(0, int(fx)))
            cell_y = min(int(config.board_height) - 1, max(0, int(fy)))
            base = 0 if unit.side == "ally" else 7
            if base + 6 >= planes.shape[1]:
                continue
            if unit.category == "building":
                category = 2
            elif unit.category == "spell_projectile":
                category = 3
            elif unit.air:
                category = 1
            else:
                category = 0
            planes[0, base + category, cell_y, cell_x] += 1.0
            hp = 0.0 if unit.hp_ratio is None else float(unit.hp_ratio)
            planes[0, base + 4, cell_y, cell_x] += hp
        return planes

    def _scalars(self, state: GameState, plan: list[dict]):
        import torch

        width = int(self.config.generic_scalar_dim)
        row = [0.0] * width
        remaining = state.time_left_s
        if remaining is None:
            # 上游 remaining_ms 算到五分鐘時間軸終點，不是正規賽的 180 秒。
            remaining = max(0.0, GAMEPLAY_END_S - float(state.elapsed_s))
        legal = sum(1 for item in plan if item["legal"])
        high = min(10.0, max(0.0, float(state.opponent_elixir.high)))
        values = {
            "remaining_time_over_300000ms": float(remaining) / 300.0,
            "elixir_multiplier_over_3": float(state.phase) / 3.0,
            "overtime_or_sudden_death": 1.0 if state.overtime else 0.0,
            "own_elixir_over_10": min(10.0, max(0.0, float(state.own_elixir))) / 10.0,
            "visible_entity_count_over_capacity": min(sum(not spell_view.is_spell(unit) for unit in state.units), 24) / float(self.config.max_children_total),
            "candidate_count_over_capacity": legal / float(self.config.max_action_candidates),
            # 公平觀測的追蹤器會把對手下界收成 0，不確定度就等於上界。
            "enemy_elixir_upper_over_10": high / 10.0,
            "enemy_elixir_uncertainty_over_10": high / 10.0,
            "actor_is_true_red": 1.0,
        }
        for name, value in values.items():
            if name not in MATCH_SCALAR_NAMES:
                continue
            index = MATCH_SCALAR_NAMES.index(name)
            if index < width:
                row[index] = value
        return _tensor([row], dtype=torch.float32)

    def _candidate_vocab(self, slot) -> int:
        vocab = self.vocab_of(slot.name) if slot.name else 0
        if slot.ready and vocab < 2:
            return UNKNOWN_VOCAB
        return int(vocab)

    def _candidates(self, state: GameState) -> list[dict]:
        elixir = min(10.0, max(0.0, float(state.own_elixir)))
        plan = []
        for slot in state.hand:
            vocab = self._candidate_vocab(slot)
            cost = self.card_cost(slot.name, slot.cost) if slot.name else int(slot.cost or 0)
            resolved_name = resolve_card_name(slot.name) if slot.name else None
            kind = "unknown"
            if self.catalog is not None and slot.name:
                stats = self.catalog.get(slot.name)
                kind = "unknown" if stats is None else stats.kind
            # HUD 判定 ready 就是合法候選。冷門卡或沒讀到名字不得把整排 mask 清掉。
            legal = bool(slot.ready)
            placement_rows = (
                _physical_mask_for(
                    card_name=resolved_name,
                    card_kind=kind,
                    ready=legal,
                    state=state,
                    destroyed=self._open_lanes(),
                )
                if legal
                else None
            )
            legal_tiles = 0 if placement_rows is None else sum(1 for row in placement_rows for cell in row if cell)
            plan.append(
                {
                    "slot": int(slot.index),
                    "legal": legal,
                    "vocab": int(vocab if vocab >= 2 or (legal and vocab == UNKNOWN_VOCAB) else 0),
                    "form": 1 if slot.evolution_ready else 0,
                    "cost": float(cost if legal else 0.0),
                    "kind": kind,
                    "name": resolved_name,
                    "elixir": elixir,
                    "placement_rows": placement_rows,
                    "legal_tiles": legal_tiles,
                }
            )
        return plan

    def _placement(self, rows):
        """落點遮罩的張量，以及可放格子的比例。"""
        import torch

        tensor = _tensor(rows, dtype=torch.bool)
        return tensor, float(tensor.float().mean().item())

    def _candidate_tensors(self, state: GameState, plan: list[dict]):
        import torch

        config = self.config
        height = int(config.board_height)
        width = int(config.board_width)
        runtime_width = int(config.candidate_runtime_feature_dim)
        capacity = int(config.max_action_candidates)
        legal_items = [item for item in plan if item["legal"]][:capacity]
        count = capacity
        placement = torch.zeros(1, count, height, width, dtype=torch.bool)
        mask, uid, variant = [], [], []
        visible, effective, forms = [], [], []
        own_row, group_row, child_row, ability = [], [], [], []
        cost, target_mode, building = [], [], []
        half_w, half_h, off_x, off_y = [], [], [], []
        exclusion, hand_slot, source_entity, native_id = [], [], [], []
        runtime = []

        def pad() -> None:
            mask.append(False)
            uid.append(0)
            variant.append(0)
            visible.append(0)
            effective.append(0)
            forms.append(0)
            own_row.append(-1)
            group_row.append(-1)
            child_row.append(-1)
            ability.append(0)
            cost.append(0.0)
            target_mode.append(TARGET_NONE)
            building.append(False)
            half_w.append(0.0)
            half_h.append(0.0)
            off_x.append(0.0)
            off_y.append(0.0)
            exclusion.append(-1)
            hand_slot.append(-1)
            source_entity.append(-1)
            native_id.append(-1)
            runtime.append([0.0] * runtime_width)

        for index, item in enumerate(legal_items):
            mask.append(True)
            uid.append(_candidate_uid(item["vocab"], item["vocab"], item["slot"]))
            variant.append(0)
            visible.append(item["vocab"])
            effective.append(item["vocab"])
            forms.append(item["form"])
            own_row.append(self._own_row.get(item["vocab"], -1))
            group_row.append(-1)
            child_row.append(-1)
            ability.append(0)
            cost.append(item["cost"])
            target_mode.append(TARGET_GRID)
            is_building = item["kind"] == "building"
            building.append(is_building)
            half_w.append(1.0 if is_building else 0.0)
            half_h.append(1.0 if is_building else 0.0)
            off_x.append(0.0)
            off_y.append(0.0)
            exclusion.append(1000 + int(item["slot"]))
            hand_slot.append(item["slot"])
            source_entity.append(-1)
            native_id.append(self.raw_of(item["vocab"]))
            fraction = 0.0
            if item["placement_rows"] is not None:
                rows, fraction = self._placement(item["placement_rows"])
                placement[0, index] = rows
            runtime.append([item["cost"] / 10.0, fraction][:runtime_width] + [0.0] * max(0, runtime_width - 2))
        self._offered = {}
        for button in state.abilities:
            known = CHAMPION_ABILITIES.get(button.name)
            if known is None or not button.ready or len(mask) >= capacity:
                continue
            ability_id, price = known
            vocab = self.vocab_of(button.name)
            unit = self._group_row(state, button.track_id)
            pad()
            last = len(mask) - 1
            mask[last] = True
            uid[last] = _candidate_uid(vocab, vocab, -1 - button.slot)
            variant[last] = CANDIDATE_ABILITY
            visible[last] = effective[last] = vocab
            own_row[last] = self._own_row.get(vocab, -1)
            group_row[last] = child_row[last] = unit
            ability[last] = ability_id
            self._offered[last] = (button.name, vocab, ability_id)
            cost[last] = float(price)
            exclusion[last] = 2000 + button.slot
            source_entity[last] = button.slot
            native_id[last] = self.raw_of(vocab)
            runtime[last] = [price / 10.0] + [0.0] * (runtime_width - 1)
        while len(mask) < capacity:
            pad()
        elixir = plan[0]["elixir"] if plan else 0.0
        return ActionCandidatesV4(
            mask=_tensor([mask], dtype=torch.bool),
            elixir=_tensor([elixir], dtype=torch.float32),
            uid=_tensor([uid], dtype=torch.long),
            variant=_tensor([variant], dtype=torch.long),
            visible_card_vocab_id=_tensor([visible], dtype=torch.long),
            effective_card_vocab_id=_tensor([effective], dtype=torch.long),
            effective_form=_tensor([forms], dtype=torch.long),
            own_card_row=_tensor([own_row], dtype=torch.long),
            source_group_index=_tensor([group_row], dtype=torch.long),
            source_child_index=_tensor([child_row], dtype=torch.long),
            ability_vocab_id=_tensor([ability], dtype=torch.long),
            cost=_tensor([cost], dtype=torch.float32),
            runtime_features=_tensor([runtime], dtype=torch.float32),
            target_mode=_tensor([target_mode], dtype=torch.long),
            placement=placement,
            is_building=_tensor([building], dtype=torch.bool),
            building_half_width=_tensor([half_w], dtype=torch.float32),
            building_half_height=_tensor([half_h], dtype=torch.float32),
            building_offset_x=_tensor([off_x], dtype=torch.float32),
            building_offset_y=_tensor([off_y], dtype=torch.float32),
            exclusion_group_id=_tensor([exclusion], dtype=torch.long),
            native_hand_slot=_tensor([hand_slot], dtype=torch.long),
            native_source_entity=_tensor([source_entity], dtype=torch.long),
            native_visible_card_id=_tensor([native_id], dtype=torch.long),
        )

    def _group_row(self, state: GameState, track_id) -> int:
        """Row of one unit among the encoded groups, -1 if it has none."""
        shown = [unit for unit in state.units if unit.side in {"ally", "enemy", "unknown"}]
        for row, unit in enumerate(shown[:int(self.config.max_battle_groups)]):
            if track_id is not None and unit.side == "ally" and unit.track_id == track_id:
                return row
        return -1

    def _previous_action(self):
        import torch

        steps = int(self.config.max_micro_actions)
        previous = self.previous
        active = previous is not None
        gate = 1 if active else 0
        count = 1 if active else 0
        vocab = [0] * steps
        form = [0] * steps
        cell = [-1] * steps
        delay = [-1] * steps
        action_mask = [False] * steps
        ability = [0] * steps
        variant = [0] * steps
        if active:
            ability[0] = int(previous.get("ability", 0))
            variant[0] = CANDIDATE_ABILITY if ability[0] else 0
            vocab[0] = int(previous["vocab"])
            form[0] = int(previous["form"])
            cell[0] = int(previous["cell"])
            delay[0] = 0
            action_mask[0] = True
        return PreviousActionV4(
            gate=_tensor([gate], dtype=torch.long),
            micro_action_count=_tensor([count], dtype=torch.long),
            variant=_tensor([variant], dtype=torch.long),
            visible_card_vocab_id=_tensor([vocab], dtype=torch.long),
            effective_card_vocab_id=_tensor([vocab], dtype=torch.long),
            effective_form=_tensor([form], dtype=torch.long),
            ability_vocab_id=_tensor([ability], dtype=torch.long),
            target_cell=_tensor([cell], dtype=torch.long),
            delay_offset_bin=_tensor([delay], dtype=torch.long),
            source_position=torch.zeros(1, steps, 2, dtype=torch.float32),
            source_mask=torch.zeros(1, steps, dtype=torch.bool),
            action_mask=_tensor([action_mask], dtype=torch.bool),
        )

    def _empty_effects(self):
        import torch

        width = len(ACTIVE_EFFECT_RUNTIME_FEATURE_NAMES)
        return ActiveEffectSetV4(
            effect_vocab_id=torch.zeros(1, 0, dtype=torch.long),
            parent_type=torch.zeros(1, 0, dtype=torch.long),
            parent_index=torch.full((1, 0), -1, dtype=torch.long),
            source_owner_type=torch.zeros(1, 0, dtype=torch.long),
            runtime_features=torch.zeros(1, 0, width, dtype=torch.float32),
            mask=torch.zeros(1, 0, dtype=torch.bool),
        )

    def _empty_events(self):
        import torch

        width = int(self.config.event_feature_dim)
        count = int(self.config.max_recent_events)
        return EventSetV4(
            event_type=torch.zeros(1, count, dtype=torch.long),
            owner_type=torch.full((1, count), 2, dtype=torch.long),
            source_card_vocab_id=torch.zeros(1, count, dtype=torch.long),
            source_form=torch.zeros(1, count, dtype=torch.long),
            source_group_index=torch.full((1, count), -1, dtype=torch.long),
            target_token_index=torch.full((1, count), -1, dtype=torch.long),
            features=torch.zeros(1, count, width, dtype=torch.float32),
            mask=torch.zeros(1, count, dtype=torch.bool),
        )

    def _empty_edges(self):
        import torch

        return RelationEdgesV4(
            source=torch.zeros(1, 1, dtype=torch.long),
            target=torch.zeros(1, 1, dtype=torch.long),
            relation_type=torch.zeros(1, 1, dtype=torch.long),
            mask=torch.zeros(1, 1, dtype=torch.bool),
        )

    @staticmethod
    def _put(row: list[float], names: tuple[str, ...], key: str, value: float) -> None:
        if key not in names:
            return
        index = names.index(key)
        if index < len(row):
            row[index] = float(value)
