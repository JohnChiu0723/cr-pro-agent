"""對手聖水區間。

時間往前時，下限與上限一起加、一起卡在 10。
只有連下限都溢出來的那一段才算確定漏費；上限先頂到 10 只代表「有可能在漏」，
不寫進 leaked，避免把不確定的浪費當成事實。

看到費用 C 的出牌時，先把下限抬到至少 C 再扣 C，上限也扣 C。
若原本上限仍小於 C，代表先前少估了。他剛花掉 C，手上不會剩多少：下限歸 0，
上限只放寬到「少估的量 + 1」，並記一次失準。以前重設成 [0, 10-C]，差一點點也會憑空多出好幾滴。
"""

from __future__ import annotations

import logging

from cr_agent.state.schemas import ElixirInterval
from cr_agent.state.tables import resolve_card_name

CAP = 10.0
# 看到落兵時鐘但認不出是哪張牌時，費用多半落在這個範圍。
UNNAMED_COST = (2.0, 5.0)
_LOG = logging.getLogger(__name__)


class OpponentElixir:
    def __init__(self, low: float = 5.0, high: float = 5.0) -> None:
        low_f = float(low)
        high_f = float(high)
        if not 0.0 <= low_f <= high_f <= CAP:
            raise ValueError("起始區間必須落在 0 到 10，且下限不大於上限")
        self.low = low_f
        self.high = high_f
        self.leaked = 0.0
        self.misses = 0

    def advance(self, dt: float, multiplier: int) -> None:
        if dt < 0:
            raise ValueError("時間不能倒流")
        if dt == 0:
            return
        if multiplier not in (1, 2, 3):
            raise ValueError("倍率只能是 1、2 或 3")
        gain = multiplier / 2.8 * dt
        self.leaked += max(0.0, self.low + gain - CAP)
        self.low = min(CAP, self.low + gain)
        self.high = min(CAP, self.high + gain)

    def observe_play(self, cost: float) -> None:
        if cost <= 0:
            raise ValueError("費用必須是正數")
        if self.high + 1e-9 < cost:
            short = cost - self.high
            self.low = 0.0
            self.high = max(0.0, min(CAP - cost, short + 1.0))
            self.misses += 1
            return
        self.low = max(self.low, cost) - cost
        self.high -= cost
        if self.low > self.high:
            self.low = self.high
        self.low = min(CAP, max(0.0, self.low))
        self.high = min(CAP, max(0.0, self.high))

    def observe_unknown(self, card: str) -> None:
        """卡表沒有這張牌時不扣費，把區間放寬成整條聖水，避免把猜的費用寫死。"""
        _LOG.warning("cards.yaml 尚未收錄 %s，不扣費，對手聖水區間放寬為 [0.0, 10.0]", card)
        self.low = 0.0
        self.high = CAP

    def observe_unnamed(self) -> None:
        """確定出了一張牌但不知道是哪張：下限扣多、上限扣少，區間變寬而不是整條重設。"""
        cheap, dear = UNNAMED_COST
        self.high = max(0.0, max(self.high, cheap) - cheap)
        self.low = min(self.high, max(0.0, self.low - dear))

    def snapshot(self) -> ElixirInterval:
        return ElixirInterval(self.low, self.high, self.leaked, self.misses)


def collapse_swarm_plays(
    plays: list[tuple[str, bool | None]],
    spawn_counts: dict[str, int] | None = None,
) -> list[tuple[str, bool | None]]:
    """同一張群體卡在這一幀只扣一次費。看到的隻數不超過 spawn_count 時算一張牌。"""
    counts = spawn_counts or {}
    order: list[str] = []
    bucket: dict[str, list[bool | None]] = {}
    for name, evolved in plays:
        key = resolve_card_name(name)
        if key not in bucket:
            order.append(key)
            bucket[key] = []
        bucket[key].append(evolved)
    collapsed: list[tuple[str, bool | None]] = []
    for key in order:
        flags = bucket[key]
        spawn = max(1, int(counts.get(key, 1) or 1))
        plays_needed = (len(flags) + spawn - 1) // spawn
        evolved: bool | None = None
        if any(flag is True for flag in flags):
            evolved = True
        elif any(flag is False for flag in flags):
            evolved = False
        collapsed.extend((key, evolved) for _ in range(plays_needed))
    return collapsed
