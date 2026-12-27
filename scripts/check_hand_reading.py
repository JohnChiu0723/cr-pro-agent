"""從 decision.jsonl 算每張手牌「真的在手上時」有多少時間沒讀到。只讀紀錄，不影響出牌。

遊戲的牌序固定：打出去的牌排到最後，四次出牌後再回到手上。所以某一格現在是哪張牌，
可以由出牌順序推出來，不靠當下讀到什麼。剛出牌、還在補牌的那一小段時間不算。

用法：py -3.12 scripts/check_hand_reading.py <decision.jsonl 或資料夾> ...
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


REFILL_S = 2.0  # 出牌到新牌補上並讀到；60 場實機的 99% 在這之內。
# 四格同時全空多半是手牌不在畫面上（開打前後的城堡畫面，中位 3 秒），不是認不出牌。92 場實機最長 5 秒；
# 更久就當成真的讀不到。
MAX_HIDDEN_S = 6.0
MAX_GAP_S = 1.0  # 兩次觀察隔更久就只算這麼久。
# 停打的線。2026-12-27 用第四段 60 場實機訂：每場最差的牌最多 11.4%；另外 52 場正常的最多 13.2%；
# 12/26 已知有毛病的各場是 19.6% 到 99.7%。
MAX_UNREAD = .16
MIN_HELD_S = 20.0  # 在手上不到這麼久，比例不可靠。
MIN_MATCH_S = 120.0  # 更短的對局只提醒。
MIN_AGREEMENT = .95  # 牌序推錯時不判斷。


@dataclass
class Look:
    t: float
    names: tuple[str | None, ...]
    next_name: str | None
    elixir: float
    played: int | None  # 這次觀察之後從哪一格出牌


@dataclass
class Card:
    held_s: float = 0.0
    unread_s: float = 0.0
    wrong_s: float = 0.0
    dim_s: float = 0.0  # 聖水不夠、牌面是灰的
    dim_unread_s: float = 0.0
    plays: int = 0
    runs: list[float] = field(default_factory=list)  # 每次連續讀不到多久


@dataclass
class Report:
    seconds: float
    blank: float  # 所有格子的空格比例，含補牌時間
    cards: dict[str, Card]
    agreement: float  # 讀到的名字和牌序推出來的一樣的比例；低就代表推錯了，不能用


def load(path: Path) -> tuple[list[Look], list[str]]:
    looks, deck = [], []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("screen") != "battle" or len(row.get("hand") or ()) != 4:
            continue
        deck = row.get("own_deck") or deck
        engine = row.get("engine") or {}
        names = tuple(card["name"] for card in row["hand"])
        looks.append(Look(row["mono"], names, (row.get("next_card") or {}).get("name"), row.get("elixir") or 0.0,
                          engine.get("slot") if engine.get("action") == "play" and row.get("driver_called") else None))
    first = next((i for i, look in enumerate(looks) if sum(name is not None for name in look.names) >= 3), len(looks))
    return looks[first:], deck


def _confirmed(looks: list[Look]) -> list[tuple[int, int]]:
    """遊戲真的收下的出牌：(第幾次觀察, 格子)。收下後那一格會空一秒以上，再換成別張牌。"""
    plays = []
    for i, look in enumerate(looks):
        if look.played is None:
            continue
        name = look.names[look.played]
        back = [other.names[look.played] for other in looks[i + 1:i + 60] if .6 < other.t - look.t < 4]
        if name is not None and sum(other == name for other in back) >= 2:
            continue  # 空了一下又回到同一張，遊戲退回了這次出牌
        # 網路慢時會晚一點才空，所以看兩秒內有沒有連續空半秒。
        blank_from = None
        for other in looks[i + 1:]:
            if other.names[look.played] is not None:
                blank_from = None
                if other.t - look.t > 2:
                    break
            elif blank_from is None:
                if other.t - look.t > 2:
                    break
                blank_from = other.t
            elif other.t - blank_from >= .5:
                plays.append((i, look.played))
                break
    return plays


def _assign(scores: list[list[int]], deck: list[str]) -> list[str]:
    """每段配一張不同的牌，讓總分最高。"""
    best = {0: (0, ())}
    for row in scores:
        step = {}
        for used, (score, chosen) in best.items():
            for column, value in enumerate(row):
                if used >> column & 1:
                    continue
                key, total = used | 1 << column, score + value
                if key not in step or total > step[key][0]:
                    step[key] = (total, (*chosen, column))
        best = step
    return [deck[column] for column in max(best.values())[1]]


def _shown(looks: list[Look]) -> list[Look]:
    """去掉手牌不在畫面上的短暫時間。"""
    kept, empty = [], []
    for look in looks:
        if not any(look.names):
            empty.append(look)
            continue
        if empty and look.t - empty[0].t > MAX_HIDDEN_S:
            kept += empty
        kept.append(look)
        empty = []
    return kept + empty if empty and empty[-1].t - empty[0].t > MAX_HIDDEN_S else kept


def analyse(looks: list[Look], deck: list[str], refill_s: float = REFILL_S) -> Report | None:
    blank = sum(name is None for look in looks for name in look.names) / (4 * max(1, len(looks)))
    looks = _shown(looks)
    if len(looks) < 2 or len(deck) != 8:
        return None
    plays = _confirmed(looks)
    # 一段 = 某一格兩次出牌之間。前四段是開局手牌，之後每出一張多一段。
    stays, current = [[slot, 0, len(looks)] for slot in range(4)], list(range(4))
    ended = []
    for index, slot in plays:
        stays[current[slot]][2] = index + 1
        ended.append(current[slot])
        current[slot] = len(stays)
        stays.append([slot, index + 1, len(looks)])
    read = [Counter(looks[i].names[slot] for i in range(start, end)) for slot, start, end in stays]
    for n, (index, _) in enumerate(plays):  # 「下一張」格子預告了補上來的牌
        read[4 + n][looks[index].next_name] += 1
    # 前八段剛好是八張不同的牌，找整體最吻合的配法；某張牌整場讀不到，也會由剩下的那張補上。
    truth = _assign([[min(counts[name], 40) for name in deck] for counts in read[:8]], deck) + [None] * (len(stays) - 8)
    for n in range(8, len(stays)):
        truth[n] = truth[ended[n - 8]]
    cards, right, named, total = defaultdict(Card), 0, 0, looks[-1].t - looks[0].t
    for n, (slot, start, end) in enumerate(stays):
        card, run = cards[truth[n]], 0.0
        card.plays += n in ended
        for i in range(start, min(end, len(looks) - 1)):
            if n >= 4 and looks[i].t - looks[start - 1].t < refill_s:
                continue
            seconds = min(looks[i + 1].t - looks[i].t, MAX_GAP_S)
            name = looks[i].names[slot]
            dim = looks[i].elixir < COST.get(truth[n], 0)
            card.held_s += seconds
            card.dim_s += seconds * dim
            named, right = named + (name is not None), right + (name == truth[n])
            if name == truth[n]:
                if run:
                    card.runs.append(run)
                run = 0.0
                continue
            card.unread_s += seconds
            card.wrong_s += seconds * (name is not None)
            card.dim_unread_s += seconds * dim
            run += seconds
        if run:
            card.runs.append(run)
    return Report(total, blank, dict(cards), right / named if named else 0.0)


def unread_cards(report: Report) -> dict[str, float]:
    """讀不到的時間超過上限的牌。只看辨識有沒有壞，和 AI 出不出那張牌無關。"""
    if report.agreement < MIN_AGREEMENT:
        return {}
    return {name: card.unread_s / card.held_s for name, card in report.cards.items()
            if card.held_s >= MIN_HELD_S and card.unread_s / card.held_s > MAX_UNREAD}


def _costs() -> dict[str, int]:
    import yaml
    path = Path(__file__).resolve().parents[1] / "configs" / "cards.yaml"
    return {name: card["cost"] for name, card in yaml.safe_load(path.read_text(encoding="utf-8"))["cards"].items()}


COST: dict[str, int] = {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    COST.update(_costs())
    files = [file for path in args.paths for file in ([path] if path.is_file() else sorted(path.rglob("decision.jsonl")))]
    for file in files:
        report = analyse(*load(file))
        if report is None:
            print(f"{file}: 沒有對戰")
            continue
        worst = max(report.cards, key=lambda name: report.cards[name].unread_s / max(1e-9, report.cards[name].held_s))
        bad = unread_cards(report)
        verdict = "牌序推不出來" if report.agreement < MIN_AGREEMENT else "正常" if not bad else "停打" if report.seconds >= MIN_MATCH_S else "提醒"
        print(f"{verdict} {file.parent.parent.name}/{file.parent.name} {report.seconds:.0f}s 空格 {report.blank:.1%} 牌序吻合 {report.agreement:.1%} "
              f"最差 {worst} {report.cards[worst].unread_s / max(1e-9, report.cards[worst].held_s):.1%} / {report.cards[worst].held_s:.0f}s")


if __name__ == "__main__":
    main()
