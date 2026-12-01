"""法術歸因。

飛行投射物由呼叫端優先記成出牌。這裡只處理「沒有單位來源的突然掉血」：
傷害和表上某一張法術的對塔傷害夠接近、而且只有一張對得上，才命名。
兩張都像，就保持無名，不把猜錯的牌寫進 8 張牌序。
"""

from __future__ import annotations


class SpellReconciler:
    def __init__(
        self,
        damage_table: dict[str, float] | None = None,
        *,
        tolerance: float = 0.12,
    ) -> None:
        self.damage_table = {
            name: float(damage) for name, damage in (damage_table or {}).items() if damage > 0
        }
        self.tolerance = tolerance

    def attribute_damage(self, amount: float, explained_by_unit: bool) -> str | None:
        if explained_by_unit or amount <= 0:
            return None
        matches = [
            name
            for name, damage in self.damage_table.items()
            if abs(damage - amount) / damage <= self.tolerance
        ]
        if len(matches) == 1:
            return matches[0]
        return None
