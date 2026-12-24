"""單位從畫面消失後最多再留 max_hold_frames 幀。

只看過一次、又不確定是真的單位，只多留兩幀：特效和塔的誤認多半只閃一下，留滿會被放大成好幾倍。
血量已經低於 0.25 的不留。讀不到血量的漏幀仍留，避免偵測閃一下就把同一隻拆成新軌。
同一條軌的 side 黏住：對上了就沿用，不因單幀類別前綴翻轉。只有新軌才重定 side。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from cr_agent.state.schemas import UnitState


BOARD_W = 18.0
BOARD_H = 32.0


def _iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return inter / max(1e-9, area_left + area_right - inter)


def _box(
    unit: UnitState,
    given: tuple[float, float, float, float] | None,
    half: float,
) -> tuple[float, float, float, float]:
    if given is not None:
        return (float(given[0]), float(given[1]), float(given[2]), float(given[3]))
    return (unit.x - half, unit.y - half, unit.x + half, unit.y + half)


@dataclass
class _Track:
    unit: UnitState
    box: tuple[float, float, float, float]
    missing: int = 0
    confidence: float = 1.0
    seen_side: str | None = None
    hits: int = 1


class UnitTracker:
    def __init__(
        self,
        *,
        max_hold_frames: int = 8,
        max_hold_unconfirmed: int = 2,
        hp_keep: float = 0.25,
        match_radius: float = 1.75,
        iou_min: float = 0.15,
        box_half: float = 0.45,
    ) -> None:
        self.max_hold_frames = int(max_hold_frames)
        self.max_hold_unconfirmed = int(max_hold_unconfirmed)
        self.hp_keep = float(hp_keep)
        self.match_radius = float(match_radius)
        self.iou_min = float(iou_min)
        self.box_half = float(box_half)
        self._next_id = 1
        self._tracks: list[_Track] = []
        self.confidences: list[float] = []
        self.held: list[bool] = []
        # 這一幀偵測器給的敵我，還沒被黏住的 side 蓋掉。漏幀是 None。
        self.seen_sides: list[str | None] = []

    @property
    def units(self) -> list[UnitState]:
        return [track.unit for track in self._tracks]

    @property
    def gone(self) -> list[UnitState]:
        """多半已經不在場上的單位。軌還留著，好讓同一隻再出現時接得上，但不該再給模型看。

        12 場實戰裡，看過兩次以上的單位漏看 1 幀，約五成五會再出現；漏看 2 幀剩三成五。
        只看過一次的多半是認錯的特效，飛行中的法術則是已經落地，漏看 1 幀都只剩兩成。
        """
        return [
            track.unit
            for track in self._tracks
            if track.missing > (1 if track.hits > 1 and track.unit.category != "spell_projectile" else 0)
        ]

    def reset(self) -> None:
        self._tracks.clear()
        self.confidences.clear()
        self.held.clear()
        self.seen_sides.clear()

    def update(
        self,
        units: list[UnitState],
        boxes: list[tuple[float, float, float, float]] | None = None,
        side_of_new=None,
        trust_ally: bool = False,
    ) -> list[UnitState]:
        """``trust_ally``：我方單位已經用牌組濾過，只看過一次也照留。"""
        incoming = [
            (
                unit,
                _box(unit, None if boxes is None or index >= len(boxes) else boxes[index], self.box_half),
            )
            for index, unit in enumerate(units)
        ]
        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for unit_index, (unit, box) in enumerate(incoming):
                if track.unit.name != unit.name:
                    continue
                distance = ((track.unit.x - unit.x) ** 2 + (track.unit.y - unit.y) ** 2) ** 0.5
                overlap = _iou(track.box, box)
                if distance > self.match_radius and overlap < self.iou_min:
                    continue
                # 同一邊優先黏住。類別前綴翻轉時，距離夠近仍算同一隻。
                side_penalty = 0.0 if track.unit.side == unit.side else 0.35
                pairs.append((distance - overlap + side_penalty, track_index, unit_index))
        pairs.sort()
        used_tracks: set[int] = set()
        used_units: set[int] = set()
        matched: dict[int, int] = {}
        for _score, track_index, unit_index in pairs:
            if track_index in used_tracks or unit_index in used_units:
                continue
            used_tracks.add(track_index)
            used_units.add(unit_index)
            matched[track_index] = unit_index
        output: list[_Track] = []
        for track_index, track in enumerate(self._tracks):
            if track_index in matched:
                unit, box = incoming[matched[track_index]]
                kept = unit if unit.side == track.unit.side else replace(unit, side=track.unit.side)
                output.append(_Track(self._carry_id(kept, track.unit.track_id), box, 0, 1.0, _known_side(unit),
                                     track.hits + 1))
                continue
            if not _holdable(track.unit, self.hp_keep):
                continue
            missing = track.missing + 1
            if missing > (
                self.max_hold_frames if track.hits > 1 or (trust_ally and track.unit.side == "ally")
                else min(self.max_hold_unconfirmed, self.max_hold_frames)
            ):
                continue
            confidence = max(0.0, 1.0 - missing / float(self.max_hold_frames))
            output.append(_Track(track.unit, track.box, missing, confidence, hits=track.hits))
        for unit_index, (unit, box) in enumerate(incoming):
            if unit_index in used_units:
                continue
            seen = _known_side(unit)
            if side_of_new is not None:
                resolved = side_of_new(unit)
                track_id = None
                if isinstance(resolved, tuple):
                    side, track_id = resolved
                else:
                    side = resolved
                if side in ("ally", "enemy") and side != unit.side:
                    unit = replace(unit, side=side)
                if track_id is not None:
                    unit = replace(unit, track_id=int(track_id))
            output.append(_Track(self._carry_id(unit, unit.track_id), box, 0, 1.0, seen))
        self._tracks = output
        self.confidences = [item.confidence for item in output]
        self.held = [item.missing > 0 for item in output]
        self.seen_sides = [item.seen_side for item in output]
        return [item.unit for item in output]

    def _carry_id(self, unit: UnitState, previous: int | None) -> UnitState:
        track_id = previous if previous is not None else unit.track_id
        if track_id is None:
            track_id = self._next_id
            self._next_id += 1
        elif int(track_id) >= self._next_id:
            self._next_id = int(track_id) + 1
        if unit.track_id == track_id:
            return unit
        return replace(unit, track_id=track_id)

    def force_sides(self, sides: dict[int, str]) -> None:
        """敵我翻轉後，把黏住的 side 同步到下一幀。"""
        for track in self._tracks:
            tid = track.unit.track_id
            if tid in sides:
                track.unit = replace(track.unit, side=sides[tid])


def _known_side(unit: UnitState) -> str | None:
    return unit.side if unit.side in ("ally", "enemy") else None


def _holdable(unit: UnitState, hp_keep: float) -> bool:
    if unit.hp_ratio is not None and float(unit.hp_ratio) <= hp_keep:
        return False
    # 線性校正會把畫面右緣放到 18 外面一點。還在場上的單位要留得住軌。
    return -2.0 <= float(unit.x) <= BOARD_W + 2.0 and -2.0 <= float(unit.y) <= BOARD_H + 2.0
