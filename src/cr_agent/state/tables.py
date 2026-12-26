"""卡表與競技場校正。數值以 YAML 為準，平衡改設定檔，不改程式。"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache


_ALIASES: dict[str, str] = {}


def set_aliases(aliases: dict[str, str] | None) -> None:
    """整張別名表換掉。載入 cards.yaml 時呼叫，讓 resolve_card_name 全程式一致。"""
    global _ALIASES
    _ALIASES = {str(key): str(value) for key, value in (aliases or {}).items()}
    _resolve.cache_clear()


def resolve_card_name(raw_name: str) -> str:
    """把 log、enemy_log_evo、ally_skeletons 收成卡表裡的正式名稱。

    先去掉敵我前綴與進化前後綴，再查 aliases。別名指到自己時就停。
    """
    return _resolve(str(raw_name))


@lru_cache(maxsize=4096)
def _resolve(raw_name: str) -> str:
    name = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if name.startswith("ally_"):
        name = name[5:]
    elif name.startswith("enemy_"):
        name = name[6:]
    if name.startswith("evo_"):
        name = name[4:]
    if name.endswith("_evo"):
        name = name[:-4]
    seen: set[str] = set()
    while name in _ALIASES and name not in seen:
        seen.add(name)
        mapped = _ALIASES[name]
        if mapped == name:
            break
        name = mapped
    return name


def missing_card_names(catalog: Catalog, names: list[str] | tuple[str, ...]) -> list[str]:
    """YOLO data.yaml 的類別名稱，解析後仍不在卡表裡的那些。"""
    missing: list[str] = []
    for raw in names:
        if catalog.get(str(raw)) is None:
            missing.append(str(raw))
    return missing


@dataclass(frozen=True)
class CardStats:
    name: str
    cost: int
    kind: str
    evo_cycles: int | None = None
    area_damage_l11: float | None = None
    crown_tower_ratio: float | None = None
    crown_tower_damage: float | None = None
    hit_damage_l11: float | None = None
    hit_speed: float | None = None
    move_speed: float | None = None
    attack_range: float | None = None
    travel_time_s: float | None = None
    instant: bool = True
    air: bool = False
    counts_as_play: bool = True
    spawn_count: int = 1
    on_death_elixir: float = 0.0
    is_champion: bool = False


@dataclass
class Catalog:
    cards: dict[str, CardStats]
    aliases: dict[str, str] = field(default_factory=dict)

    def get(self, name: str) -> CardStats | None:
        if not name:
            return None
        resolved = resolve_card_name(name)
        card = self.cards.get(resolved)
        if card is not None:
            return card
        return self.cards.get(name)

    def cost(self, name: str) -> int | None:
        card = self.get(name)
        if card is None or not card.counts_as_play:
            return None
        return card.cost

    def crown_damage(self, name: str, level: int = 11) -> int | None:
        """11 等的對塔傷害寫在 crown_tower_damage，等級只做 1.1 倍縮放。"""
        card = self.get(name)
        if card is None or not card.instant:
            return None
        base = card.crown_tower_damage
        if base is None and card.area_damage_l11 is not None and card.crown_tower_ratio is not None:
            base = card.area_damage_l11 * card.crown_tower_ratio
        if base is None:
            return None
        scaled = base * (1.1 ** (level - 11))
        return int(round(scaled))

    def hit_damage(self, name: str, level: int = 11) -> float | None:
        card = self.get(name)
        if card is None or card.hit_damage_l11 is None or not card.hit_speed:
            return None
        return card.hit_damage_l11 * (1.1 ** (level - 11))

    def costs(self) -> dict[str, int]:
        return {
            name: card.cost
            for name, card in self.cards.items()
            if card.counts_as_play and card.cost > 0
        }

    def evo_map(self) -> dict[str, int]:
        return {
            name: card.evo_cycles
            for name, card in self.cards.items()
            if card.evo_cycles
        }

    def crown_table(self, level: int = 11) -> dict[str, float]:
        table: dict[str, float] = {}
        for name in self.cards:
            damage = self.crown_damage(name, level)
            if damage is not None and damage > 0:
                table[name] = float(damage)
        return table

    def names_of_kind(self, kind: str) -> frozenset[str]:
        return frozenset(name for name, card in self.cards.items() if card.kind == kind)

    @staticmethod
    def from_mapping(data: dict) -> Catalog:
        aliases = {str(key): str(value) for key, value in (data.get("aliases") or {}).items()}
        set_aliases(aliases)
        cards: dict[str, CardStats] = {}
        for name, raw in (data.get("cards") or {}).items():
            kind = str(raw.get("kind", "troop"))
            cards[name] = CardStats(
                name=name,
                cost=int(raw.get("cost", 0)),
                kind=kind,
                evo_cycles=(int(raw["evo_cycles"]) if raw.get("evo_cycles") else None),
                area_damage_l11=(
                    float(raw["area_damage_l11"]) if raw.get("area_damage_l11") is not None else None
                ),
                crown_tower_ratio=(
                    float(raw["crown_tower_ratio"])
                    if raw.get("crown_tower_ratio") is not None
                    else None
                ),
                crown_tower_damage=(
                    float(raw["crown_tower_damage"])
                    if raw.get("crown_tower_damage") is not None
                    else None
                ),
                hit_damage_l11=(
                    float(raw["hit_damage_l11"]) if raw.get("hit_damage_l11") is not None else None
                ),
                hit_speed=(float(raw["hit_speed"]) if raw.get("hit_speed") is not None else None),
                move_speed=_optional_float(raw.get("move_speed"), _default_move_speed(kind)),
                attack_range=_optional_float(raw.get("attack_range"), _default_attack_range(kind)),
                travel_time_s=_optional_float(raw.get("travel_time_s"), None),
                instant=bool(raw.get("instant", True)),
                air=bool(raw.get("air", False)),
                counts_as_play=bool(raw.get("counts_as_play", True)),
                spawn_count=max(1, int(raw.get("spawn_count", 1) or 1)),
                on_death_elixir=float(raw.get("on_death_elixir") or 0.0),
                is_champion=bool(raw.get("is_champion", False)),
            )
        return Catalog(cards, aliases)


@dataclass
class ArenaCalibration:
    """螢幕像素與競技場連續座標的對應。x 為 0..18，y 為 0..32，原點在我方左下。"""

    roi: tuple[float, float, float, float]
    slots: tuple[tuple[float, float], ...]
    next_slot: tuple[float, float]
    anchors: dict[str, tuple[float, float]]
    homography: tuple[tuple[float, float], ...] | None = None
    elixir_roi: tuple[float, float, float, float] | None = None
    hand_rois: tuple[tuple[float, float, float, float], ...] = ()
    next_roi: tuple[float, float, float, float] | None = None
    tower_rois: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    snap_radius: float = 1.25
    spread_radius: float = 0.85
    spread_distance: float = 1.3
    threat_y: float = 8.0
    viewport_crop: tuple[float, float, float, float] | None = None
    kite_cards: frozenset[str] = frozenset()
    building_cards: frozenset[str] = frozenset()
    device_size: tuple[int, int] = (720, 1280)
    window_origin: tuple[float, float] = (0.0, 0.0)
    window_size: tuple[float, float] = (720.0, 1280.0)
    tower_level: int = 11
    _inverse: tuple[tuple[float, float, float], ...] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if len(self.slots) != 4:
            raise ValueError("卡槽螢幕座標要有 4 個")
        if self.homography is not None:
            matrix = _as_matrix(self.homography)
            object.__setattr__(self, "homography", matrix)
            object.__setattr__(self, "_inverse", _invert_3x3(matrix))

    def screen_to_arena(self, px: float, py: float) -> tuple[float, float]:
        if self.homography is not None:
            return _apply_h(self.homography, px, py)
        left, top, right, bottom = self.roi
        x = (px - left) / (right - left) * 18.0
        y = (bottom - py) / (bottom - top) * 32.0
        return x, y

    def arena_to_screen(self, x: float, y: float) -> tuple[float, float]:
        if self._inverse is not None:
            return _apply_h(self._inverse, x, y)
        left, top, right, bottom = self.roi
        px = left + (x / 18.0) * (right - left)
        py = bottom - (y / 32.0) * (bottom - top)
        return px, py

    def screen_to_device(self, px: float, py: float) -> tuple[int, int]:
        origin_x, origin_y = self.window_origin
        width, height = self.window_size
        device_w, device_h = self.device_size
        dx = (px - origin_x) / width * device_w
        dy = (py - origin_y) / height * device_h
        return int(round(dx)), int(round(dy))


def load_mapping(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("讀取設定需要 PyYAML：py -3.12 -m pip install pyyaml") from exc
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"設定檔不是對照表：{path}")
    return data


def load_catalog(path: str) -> Catalog:
    return Catalog.from_mapping(load_mapping(path))


def load_arena(path: str) -> ArenaCalibration:
    raw = load_mapping(path)
    homography = raw.get("homography")
    return ArenaCalibration(
        roi=_quad(raw["arena_roi"]),
        slots=tuple(_pair(item) for item in raw["slots_screen"]),
        next_slot=_pair(raw["next_screen"]),
        anchors={key: _pair(value) for key, value in raw.get("anchors", {}).items()},
        homography=homography,
        elixir_roi=_maybe_quad(raw.get("elixir_roi")),
        hand_rois=tuple(_quad(item) for item in raw.get("hand_rois", ())),
        next_roi=_maybe_quad(raw.get("next_roi")),
        tower_rois={key: _quad(value) for key, value in raw.get("tower_rois", {}).items()},
        snap_radius=float(raw.get("snap_radius", 1.25)),
        spread_radius=float(raw.get("spread_radius", 0.85)),
        spread_distance=float(raw.get("spread_distance", 1.3)),
        threat_y=float(raw.get("threat_y", 8.0)),
        viewport_crop=_maybe_quad(raw.get("viewport_crop")),
        kite_cards=frozenset(raw.get("kite_cards", ())),
        building_cards=frozenset(raw.get("building_cards", ())),
        device_size=_int_pair(raw.get("device_size", (720, 1280))),
        window_origin=_pair(raw.get("window_origin", (0, 0))),
        window_size=_pair(raw.get("window_size", (720, 1280))),
        tower_level=int(raw.get("tower_level", 11)),
    )


def _default_move_speed(kind: str) -> float | None:
    if kind == "troop":
        return 1.5
    if kind == "building":
        return 0.0
    return None


def _default_attack_range(kind: str) -> float | None:
    if kind in ("troop", "building"):
        return 1.0
    return None


def _optional_float(value, fallback):
    if value is None:
        return fallback
    return float(value)


def _pair(value) -> tuple[float, float]:
    x, y = value
    return float(x), float(y)


def _int_pair(value) -> tuple[int, int]:
    x, y = value
    return int(x), int(y)


def _quad(value) -> tuple[float, float, float, float]:
    left, top, right, bottom = value
    return float(left), float(top), float(right), float(bottom)


def _maybe_quad(value):
    if value is None:
        return None
    return _quad(value)


def _as_matrix(value) -> tuple[tuple[float, float, float], ...]:
    rows = tuple(tuple(float(item) for item in row) for row in value)
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError("單應性矩陣要是 3x3")
    return rows


def _apply_h(
    matrix: tuple[tuple[float, float, float], ...], x: float, y: float
) -> tuple[float, float]:
    z = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(z) < 1e-12:
        raise ValueError("單應性投影落在無窮遠")
    ax = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / z
    ay = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / z
    return ax, ay


def _invert_3x3(
    matrix: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    c00 = e * i - f * h
    c01 = f * g - d * i
    c02 = d * h - e * g
    c10 = c * h - b * i
    c11 = a * i - c * g
    c12 = b * g - a * h
    c20 = b * f - c * e
    c21 = c * d - a * f
    c22 = a * e - b * d
    det = a * c00 + b * c01 + c * c02
    if abs(det) < 1e-12:
        raise ValueError("單應性矩陣不可逆")
    scale = 1.0 / det
    return (
        (c00 * scale, c10 * scale, c20 * scale),
        (c01 * scale, c11 * scale, c21 * scale),
        (c02 * scale, c12 * scale, c22 * scale),
    )
