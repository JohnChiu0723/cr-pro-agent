"""跨模組共用的資料結構。這裡沒有畫面、模型或觸控。"""

from __future__ import annotations

from dataclasses import dataclass, field


TOWER_ORDER: tuple[str, ...] = (
    "ally_left",
    "ally_right",
    "ally_king",
    "enemy_left",
    "enemy_right",
    "enemy_king",
)


@dataclass(frozen=True)
class UnitState:
    name: str
    category: str
    side: str
    x: float
    y: float
    hp_ratio: float | None = None
    evolved: bool = False
    air: bool = False
    track_id: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    velocity: tuple[float, float] | None = None  # 格／秒，只有飛行、滾動中的法術有。


@dataclass(frozen=True)
class CardSlot:
    index: int
    name: str | None
    cost: int
    ready: bool
    evolution_ready: bool = False
    evolution_charges: int = 0
    evolution_required: int | None = None


@dataclass(frozen=True)
class ElixirInterval:
    """對手聖水的可能區間。low/high 都在 0 到 10。"""

    low: float
    high: float
    leaked: float = 0.0
    misses: int = 0


@dataclass(frozen=True)
class CycleState:
    known_cards: tuple[str, ...]
    play_log: tuple[str, ...]
    hand: tuple[str, ...] | None
    hand_excluded: tuple[str, ...]
    unseen_count: int
    evolution_charges: dict[str, int]
    evolution_ready: tuple[str, ...]
    ready_in_hand: tuple[str, ...]
    broken: bool = False


@dataclass(frozen=True)
class TowerState:
    hp: float | None = None
    hp_ratio: float | None = None
    troop: str = "princess"


# 模型能用的英雄技能：技能編號和要花的聖水。
CHAMPION_ABILITIES = {"musketeer": (19, 3), "skeleton_king": (20, 2)}


@dataclass(frozen=True)
class AbilityState:
    """己方場上英雄的技能按鈕。"""

    name: str
    slot: int  # 第幾個技能按鈕
    ready: bool  # 現在按得下去
    track_id: int | None = None  # 英雄本體在 units 裡的編號


@dataclass(frozen=True)
class GameState:
    elapsed_s: float
    phase: int
    own_elixir: float
    hand: tuple[CardSlot, ...]
    opponent_elixir: ElixirInterval
    opponent_cycle: CycleState
    time_left_s: float | None = None
    overtime: bool = False
    next_card: CardSlot | None = None
    units: tuple[UnitState, ...] = ()
    towers: dict[str, TowerState] = field(default_factory=dict)
    screen: str = "battle"
    own_deck: tuple[str, ...] = ()
    abilities: tuple[AbilityState, ...] = ()
    full_view: bool = False  # 也告訴模型國王塔是否啟動、對手每張牌離回手還差幾張；只給學過的版本

    def __post_init__(self) -> None:
        if len(self.hand) != 4:
            raise ValueError("手牌必須是 4 張")
        if self.phase not in (1, 2, 3):
            raise ValueError("倍率只能是 1、2 或 3")


@dataclass(frozen=True)
class ActionCommand:
    kind: str
    card_slot: int | None = None
    target_x: float | None = None
    target_y: float | None = None
    is_drag: bool = False
    reason: str = ""
    ability: str | None = None  # kind 是 ability 時，要按哪個英雄的技能

    def __post_init__(self) -> None:
        if self.kind not in ("play", "wait", "ability"):
            raise ValueError("kind 只能是 play、wait 或 ability")
        if self.kind == "ability" and not self.ability:
            raise ValueError("按技能需要英雄名")
        if self.kind != "play":
            return
        if self.card_slot is None or not 0 <= self.card_slot <= 3:
            raise ValueError("出牌槽位必須是 0 到 3")
        if self.target_x is None or self.target_y is None:
            raise ValueError("出牌需要連續座標")


def wait_action() -> ActionCommand:
    return ActionCommand("wait")


def ability_action(name: str, *, reason: str = "") -> ActionCommand:
    return ActionCommand("ability", ability=name, reason=reason)


def play_action(
    slot: int,
    x: float,
    y: float,
    *,
    drag: bool = False,
    reason: str = "",
) -> ActionCommand:
    return ActionCommand("play", slot, float(x), float(y), drag, reason)


@dataclass(frozen=True)
class DamageEvent:
    amount: float
    explained_by_unit: bool = False
