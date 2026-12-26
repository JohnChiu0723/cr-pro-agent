"""把時鐘、聖水區間、牌序和法術歸因收成一個對局信念。"""

from __future__ import annotations

from cr_agent.estimator.card_cycle import CardCycle
from cr_agent.estimator.clock import STARTING_ELIXIR, elixir_per_second, multiplier
from cr_agent.estimator.opponent_elixir import OpponentElixir
from cr_agent.state.tables import resolve_card_name
from cr_agent.estimator.spell_reconciler import SpellReconciler
from cr_agent.state.schemas import CycleState, ElixirInterval

_BOUNDARIES = (120.0, 180.0, 240.0)


class BeliefEngine:
    def __init__(
        self,
        costs: dict[str, int],
        evo_cycles: dict[str, int] | None = None,
        damage_table: dict[str, float] | None = None,
        *,
        start_low: float = STARTING_ELIXIR,
        start_high: float = STARTING_ELIXIR,
    ) -> None:
        self.costs = dict(costs)
        self._start = (start_low, start_high)
        self._evo_cycles = evo_cycles
        self._damage_table = damage_table
        self.reset()

    def reset(self) -> None:
        """新的一局：時間、對手聖水、牌序與法術紀錄全部回到開局值。"""
        self.elixir = OpponentElixir(*self._start)
        self.cycle = CardCycle(self._evo_cycles)
        self.spells = SpellReconciler(self._damage_table)
        self.elapsed = 0.0
        self.unknown_cards = 0

    def advance_to(self, elapsed_s: float) -> None:
        if elapsed_s + 1e-9 < self.elapsed:
            raise ValueError(f"時間倒流：{elapsed_s} < {self.elapsed}")
        _integrate(self.elixir, self.elapsed, elapsed_s)
        self.elapsed = elapsed_s

    def observe_card(
        self,
        elapsed_s: float,
        card: str,
        deployed_evolved: bool | None = None,
    ) -> None:
        self.advance_to(elapsed_s)
        resolved = resolve_card_name(card)
        cost = self.costs.get(resolved)
        if cost is None:
            cost = self.costs.get(card)
        if cost is None:
            # 新賽季單位不在卡表裡：不猜費用，區間放寬。牌仍然進牌序。
            self.elixir.observe_unknown(card)
            self.unknown_cards += 1
        else:
            self.elixir.observe_play(float(cost))
        self.cycle.observe_play(resolved, deployed_evolved)

    def observe_unnamed(self, elapsed_s: float) -> None:
        """對手確定出了一張牌，但認不出是哪張。牌序不動，只放寬聖水。"""
        self.advance_to(elapsed_s)
        self.elixir.observe_unnamed()

    def attribute_damage(
        self,
        elapsed_s: float,
        amount: float,
        *,
        explained_by_unit: bool = False,
    ) -> str | None:
        name = self.spells.attribute_damage(amount, explained_by_unit)
        if name is None:
            self.advance_to(elapsed_s)
            return None
        self.observe_card(elapsed_s, name)
        return name

    def phase(self) -> int:
        return multiplier(self.elapsed)

    def elixir_per_second(self) -> float:
        return elixir_per_second(self.phase())

    def elixir_interval(self) -> ElixirInterval:
        return self.elixir.snapshot()

    def cycle_state(self) -> CycleState:
        return self.cycle.snapshot()


def _integrate(elixir: OpponentElixir, start: float, end: float) -> None:
    """跨過 120/180/240 秒時拆段，避免一整段都用起始倍率。"""
    cursor = start
    while cursor < end - 1e-12:
        step_end = end
        for boundary in _BOUNDARIES:
            if cursor < boundary < step_end:
                step_end = boundary
        elixir.advance(step_end - cursor, multiplier(cursor))
        cursor = step_end
