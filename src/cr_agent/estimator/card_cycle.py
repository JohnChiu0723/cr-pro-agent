"""8 張牌序與進化充能。

牌組看齊 8 張、而且最近 4 次出牌彼此不同時，手上的 4 張就是這 8 張減掉最近 4 張。
鏡像或英雄（較短輪轉）會讓 4 張窗口出現重複，偶發誤認也會多出第 9 張。
這種情況只把這一手的 hand 放空，仍排除最近打出且沒有立刻再出現的牌。
只要之後又出現連續 4 張不重複，就用最近出現的 8 張重新鎖手牌，不把整局標成永久損壞。

進化：鑽石要先打滿 cycles 次普通出牌，下一次部署才是進化型。
打出進化型之後計數歸零。1 週期是打 1 次普通、下一次進化；2 週期則是第 3 次才進化。
開局第一次一定是普通型。場上直接看到進化型時，用 sync_observed_evolution 把計數歸零。
"""

from __future__ import annotations

from cr_agent.state.schemas import CycleState

DECK_SIZE = 8


def empty_cycle() -> CycleState:
    return CycleState(
        known_cards=(),
        play_log=(),
        hand=None,
        hand_excluded=(),
        unseen_count=DECK_SIZE,
        evolution_charges={},
        evolution_ready=(),
        ready_in_hand=(),
        broken=False,
    )


class EvolutionCounter:
    """己方或對手都能用的進化充能。charges 是距離上一次進化後的普通出牌次數。"""

    def __init__(self, cycles: dict[str, int] | None = None) -> None:
        self.cycles = {name: int(n) for name, n in (cycles or {}).items() if n > 0}
        self.charges: dict[str, int] = {}

    def observe_play(self, card: str, deployed_evolved: bool | None = None) -> None:
        required = self.cycles.get(card)
        if required is None:
            return
        held = self.charges.get(card, 0)
        if deployed_evolved is True:
            self.charges[card] = 0
            return
        if deployed_evolved is False:
            self.charges[card] = held + 1
            return
        # 沒有畫面證據時，用充能自行判斷這次是不是進化型。
        if held >= required:
            self.charges[card] = 0
        else:
            self.charges[card] = held + 1

    def ready_cards(self) -> tuple[str, ...]:
        ready = [
            name
            for name, required in self.cycles.items()
            if self.charges.get(name, 0) >= required
        ]
        return tuple(ready)

    def sync_observed_evolution(self, card_name: str) -> None:
        """場上看到這張牌的進化型，充能與實際部署對齊，歸零。"""
        self.charges[card_name] = 0


class CardCycle:
    def __init__(self, evo_cycles: dict[str, int] | None = None) -> None:
        self._log: list[str] = []
        self._seen: list[str] = []
        self.evolution = EvolutionCounter(evo_cycles)

    def observe_play(self, card: str, deployed_evolved: bool | None = None) -> None:
        self._log.append(card)
        if card not in self._seen:
            self._seen.append(card)
        self.evolution.observe_play(card, deployed_evolved)

    def sync_observed_evolution(self, card_name: str) -> None:
        self.evolution.sync_observed_evolution(card_name)

    def snapshot(self) -> CycleState:
        play_log = tuple(self._log)
        window = play_log[-4:] if len(play_log) >= 4 else play_log
        window_unique = len(window) == 4 and len(set(window)) == 4
        deck = self._recent_deck()
        hand: tuple[str, ...] | None = None
        if window_unique and len(deck) == DECK_SIZE and set(window) <= set(deck):
            banned = set(window)
            hand = tuple(card for card in deck if card not in banned)
        excluded = window if hand is not None else _once_in_window(window)
        ready = self.evolution.ready_cards()
        in_hand = tuple(card for card in (hand or ()) if card in ready)
        unseen = 0 if len(self._seen) >= DECK_SIZE else DECK_SIZE - len(self._seen)
        # 只有「這一手還鎖不起來」才算不確定，下一組乾淨的 4 張會自己恢復。
        uncertain = hand is None and (
            (len(play_log) >= 4 and not window_unique) or len(self._seen) > DECK_SIZE
        )
        return CycleState(
            known_cards=deck,
            play_log=play_log,
            hand=hand,
            hand_excluded=excluded,
            unseen_count=unseen,
            evolution_charges=dict(self.evolution.charges),
            evolution_ready=ready,
            ready_in_hand=in_hand,
            broken=uncertain,
        )

    def _recent_deck(self) -> tuple[str, ...]:
        """從出牌尾端往回收集 8 張不同的牌，再依第一次見到的順序排列。"""
        recent: list[str] = []
        for card in reversed(self._log):
            if card not in recent:
                recent.append(card)
            if len(recent) == DECK_SIZE:
                break
        wanted = set(recent)
        return tuple(card for card in self._seen if card in wanted)


def _once_in_window(window: tuple[str, ...]) -> tuple[str, ...]:
    """窗口裡只出現一次的牌視為還沒轉回手上；重複的那張可能已回來。"""
    counts: dict[str, int] = {}
    for card in window:
        counts[card] = counts.get(card, 0) + 1
    return tuple(card for card in window if counts[card] == 1)
