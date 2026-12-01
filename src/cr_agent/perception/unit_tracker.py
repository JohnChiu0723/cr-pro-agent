"""單位從畫面消失後最多再留 1 幀。只留上一幀 hp_ratio > 0.25 的單位，不套用出牌規則。"""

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


class UnitTracker:
    def __init__(
        self,
        *,
        max_hold_frames: int = 1,
        hp_keep: float = 0.25,
        match_radius: float = 1.75,
        iou_min: float = 0.15,
        box_half: float = 0.45,
    ) -> None:
        self.max_hold_frames = int(max_hold_frames)
        self.hp_keep = float(hp_keep)
        self.match_radius = float(match_radius)
        self.iou_min = float(iou_min)
        self.box_half = float(box_half)
        self._next_id = 1
        self._tracks: list[_Track] = []
        self.confidences: list[float] = []
        self.held: list[bool] = []

    def reset(self) -> None:
        self._tracks.clear()
        self.confidences.clear()
        self.held.clear()

    def update(
        self,
        units: list[UnitState],
        boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> list[UnitState]:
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
                if track.unit.name != unit.name or track.unit.side != unit.side:
                    continue
                distance = ((track.unit.x - unit.x) ** 2 + (track.unit.y - unit.y) ** 2) ** 0.5
                overlap = _iou(track.box, box)
                if distance > self.match_radius and overlap < self.iou_min:
                    continue
                pairs.append((distance - overlap, track_index, unit_index))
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
                output.append(_Track(self._carry_id(unit, track.unit.track_id), box, 0, 1.0))
                continue
            if not _holdable(track.unit, self.hp_keep):
                continue
            missing = track.missing + 1
            if missing > self.max_hold_frames:
                continue
            confidence = max(0.0, 1.0 - missing / float(self.max_hold_frames))
            output.append(_Track(track.unit, track.box, missing, confidence))
        for unit_index, (unit, box) in enumerate(incoming):
            if unit_index in used_units:
                continue
            output.append(_Track(self._carry_id(unit, unit.track_id), box, 0, 1.0))
        self._tracks = output
        self.confidences = [item.confidence for item in output]
        self.held = [item.missing > 0 for item in output]
        return [item.unit for item in output]

    def _carry_id(self, unit: UnitState, previous: int | None) -> UnitState:
        track_id = previous if previous is not None else unit.track_id
        if track_id is None:
            track_id = self._next_id
            self._next_id += 1
        if unit.track_id == track_id:
            return unit
        return replace(unit, track_id=track_id)


def _holdable(unit: UnitState, hp_keep: float) -> bool:
    if unit.hp_ratio is None or float(unit.hp_ratio) <= hp_keep:
        return False
    return 0.0 <= float(unit.x) <= BOARD_W and 0.0 <= float(unit.y) <= BOARD_H
