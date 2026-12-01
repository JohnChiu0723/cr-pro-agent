"""新出現的單位只記一次。同一條軌在半徑內移動不會重複扣費。"""

from __future__ import annotations

from dataclasses import replace

from cr_agent.state.schemas import UnitState


class DeploymentTracker:
    def __init__(self, radius: float = 1.5) -> None:
        self.radius = radius
        self._next_id = 1
        self._tracks: list[UnitState] = []

    def update(self, units: list[UnitState]) -> tuple[list[UnitState], list[UnitState]]:
        used: set[int] = set()
        output: list[UnitState] = []
        fresh: list[UnitState] = []
        previous_ids = {
            unit.track_id: index
            for index, unit in enumerate(self._tracks)
            if unit.track_id is not None
        }
        pending: list[UnitState] = []
        for unit in units:
            index = previous_ids.get(unit.track_id)
            if unit.track_id is None or index is None or index in used:
                pending.append(unit)
                continue
            used.add(index)
            output.append(unit)
        for unit in pending:
            match_at = None
            best = self.radius
            for index, prev in enumerate(self._tracks):
                if index in used or prev.side != unit.side or prev.name != unit.name:
                    continue
                distance = ((prev.x - unit.x) ** 2 + (prev.y - unit.y) ** 2) ** 0.5
                if distance <= best:
                    best = distance
                    match_at = index
            if match_at is None:
                track_id = unit.track_id
                if track_id is None:
                    track_id = self._next_id
                    self._next_id += 1
                    unit = replace(unit, track_id=track_id)
                fresh.append(unit)
                output.append(unit)
            else:
                used.add(match_at)
                output.append(replace(unit, track_id=self._tracks[match_at].track_id))
        self._tracks = output
        return output, fresh
