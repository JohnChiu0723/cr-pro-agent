"""從一場紀錄抽出「哪些弱點出現過」。只讀檔，不碰遊戲、不用顯示卡，也不問 AI。

實機一場 = metrics.jsonl 加 decision.jsonl；模擬考試一場 = arena.py 或 exam.py 報告裡的一列。
紀錄裡沒有的東西一律記成 None（量不到），不補猜的值。

下面的門檻是 2026-12-31 看到任何成績之前寫定的。看過成績再改門檻，之前算的就不能互相比。
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from . import check_hand_reading as hand_reading
    from .analyze_live_match import _rows
else:
    import check_hand_reading as hand_reading
    from analyze_live_match import _rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cr_agent.perception.spell_flight import KING, LAUNCH_S, ROLL_S, ROLLS, SPEED  # noqa: E402

RIVER_Y = 16.0
OWN_TOWERS = {"ally_left": (3.5, 6.5), "ally_right": (14.5, 6.5), "ally_king": (9.0, 3.0)}
ENEMY_TOWERS = {"enemy_left": (3.5, 25.5), "enemy_right": (14.5, 25.5), "enemy_king": (9.0, 29.0)}
MIN_DROP = .03       # 比這小的塔血變動當成讀數誤差（和 match_report 相同）
NEAR_TILES = 7.0     # 敵人多近算打得到我方塔（和 match_report 相同）
HOG_TILES = 3.5      # 主攻手離敵塔多近才把掉血算給它
LOOKBACK_S = 2.0     # 打塔的單位可能剛死
MAX_GAP_S = 1.0      # 兩次觀察隔更久，中間那段不算時間
EARLY_S = 120.0      # 「有沒有出現」只看這之前，免得打得久的場自然出現比較多
CAUSE_S = 6.0        # 塔掉血前，往回看多久我方做了什麼
AFTER_PLAY_S = 15.0  # 主攻手出手後，多久內的塔血算給它；花光聖水後也看這麼久
MISS_AFTER_S = 2.2   # run_live 等這麼久沒看到新單位，才寫 spawn_miss
FULL = 9.5
EMPTY = 3.0          # 出完牌剩不到這麼多算花光
BIG_PUSH = 4         # 對手這麼多滴以上的牌算進攻
MIN_EARLY_S = 30.0   # 前段太短就不判斷比例
MIN_LOOKS_PER_S = 3.95  # AGENTS.md 第 8 條
MAX_BLANK = .12         # AGENTS.md 第 8 條

# 主要用來打塔的牌。只用來分類報表，不會拿去影響訓練或出牌。
MAIN_ATTACK = frozenset(
    "hog_rider ram_rider battle_ram giant golem royal_giant electro_giant goblin_giant rune_giant lava_hound balloon "
    "graveyard miner goblin_barrel goblin_drill mortar x_bow skeleton_barrel wall_breakers royal_hogs elixir_golem "
    "three_musketeers mega_knight pekka".split())
# 2027-01-01 對錄影後修正三處算錯（不是調門檻）：血條被蓋住當成掉血、攻城建築射程、放出來的兵算到別張牌。
COVERED_S = 3.0      # 血條被特效蓋住最多這麼久
LONG_REACH = {"x_bow": 12.5, "mortar": 12.5, "princess": 10.0}  # 射程加塔的半徑
RELEASED_S = 20.0
RELEASES = {
    "goblin_barrel": ("goblins",), "goblin_gang": ("goblins", "spear_goblins"), "goblin_drill": ("goblins",),
    "goblin_hut": ("spear_goblins",), "goblin_giant": ("spear_goblins",), "goblin_cage": ("goblin_brawler",),
    "battle_ram": ("barbarians",), "barbarian_hut": ("barbarians",), "barbarian_barrel": ("barbarians",),
    "skeleton_army": ("skeletons",), "skeleton_barrel": ("skeletons",), "witch": ("skeletons",),
    "tombstone": ("skeletons",), "graveyard": ("skeletons",), "lava_hound": ("lava_pups",),
}
SWARM_COUNT = 3  # 一張牌放出這麼多隻以上算成群


@dataclass(frozen=True)
class Seen:
    """一個項目在一場裡的樣子。exposed 是 None 代表這場量不到。"""

    exposed: bool | None
    times: float = 0
    cost: float | None = None  # 因此掉的我方塔血，1.0 是一座滿血的塔


@dataclass
class Match:
    name: str
    source: str  # live 或 sim
    won: bool | None  # None：平手或沒讀到，紀錄裡分不出是哪一種
    deck: tuple[str, ...] = ()
    model: str | None = None
    seen: dict[str, Seen] = field(default_factory=dict)
    facts: dict = field(default_factory=dict)  # 不拿來排名的描述數字


def load_cards(path: Path | None = None) -> dict[str, dict]:
    import yaml

    return yaml.safe_load((path or ROOT / "configs" / "cards.yaml").read_text(encoding="utf-8"))["cards"]


def is_air(cards: dict, name: str) -> bool:
    return bool(cards.get(name, {}).get("air"))


def is_swarm(cards: dict, name: str) -> bool:
    return cards.get(name, {}).get("spawn_count", 1) >= SWARM_COUNT


def deck_items(cards: dict, names, cost: dict[str, float] | None = None, times: Counter | None = None) -> dict[str, Seen]:
    """對手牌組：每張牌、有沒有空軍、有沒有成群小兵。沒出現的牌由彙整時補成「沒出現」。"""
    names = set(names)
    times = times or Counter(names)
    found = {f"deck.{name}": Seen(True, times[name], None if cost is None else cost.get(name, 0.0)) for name in names}
    for key, test in (("deck.any_air", is_air), ("deck.any_swarm", is_swarm)):
        group = [name for name in names if test(cards, name)]
        found[key] = Seen(bool(group), sum(times[name] for name in group),
                          None if cost is None else sum(cost.get(name, 0.0) for name in group))
    return found


# ---- 實機 ----

def _settled(series: list[tuple[int, float, float]]) -> list[tuple[int, float]]:
    """特效會蓋住血條，讀起來像掉血，過一下又回來。塔不會補血，所以之後 COVERED_S 秒內還有更高的讀數就用那個。"""
    level, found = math.inf, []
    for k, (index, t, _) in enumerate(series):
        after = max(ratio for _, when, ratio in itertools.takewhile(lambda item: item[1] <= t + COVERED_S, series[k:]))
        level = min(level, after)
        found.append((index, level))
    return found


def _drops(frames: list[dict], towers: dict) -> list[dict]:
    """塔每次掉血。國王塔的血條被打到才出現，所以第一次讀到之前掉的血量不到。"""
    events = []
    for name in towers:
        series = [(i, f["elapsed_s"], ratio) for i, f in enumerate(frames)
                  if (ratio := (f["towers"].get(name) or {}).get("hp_ratio")) is not None]
        last = None
        for index, ratio in _settled(series):
            if last is None:
                last = ratio
            elif last - ratio >= MIN_DROP or ratio == 0 < last:
                events.append({"i": index, "t": frames[index]["elapsed_s"], "tower": name, "drop": last - ratio, "left": ratio})
                last = ratio
    return sorted(events, key=lambda event: event["i"])


def _near(frames, index, xy, side, tiles, back_s) -> set[str]:
    """掉血當下和往前 back_s 秒內，塔附近看得到的單位。攻城建築射得遠，用自己的射程。"""
    names, end = set(), frames[index]["elapsed_s"]
    while index >= 0 and end - frames[index]["elapsed_s"] <= back_s:
        names.update(u["name"] for u in frames[index]["units"]
                     if u["side"] == side and math.dist((u["x"], u["y"]), xy) <= max(tiles, LONG_REACH.get(u["name"], 0)))
        index -= 1
    return names


def _released_by(unit: str, t: float, opponent: list[tuple[float, str]]) -> str:
    """這個單位是哪張牌放出來的：看對手最近出的、會放出它的牌。單位自己那張牌出得更晚就算自己的。"""
    return next((card for when, card in reversed(opponent)
                 if t - RELEASED_S <= when <= t and (card == unit or unit in RELEASES.get(card, ()))), unit)


def _plays(frames: list[dict]) -> list[dict]:
    """真的送出去的出牌。"""
    found = []
    for index, frame in enumerate(frames):
        engine = frame.get("engine") or {}
        if engine.get("action") != "play" or not frame.get("driver_called") or engine.get("slot") is None:
            continue
        card = frame["hand"][engine["slot"]]
        details = (frame.get("hand_details") or [{}] * 4)[engine["slot"]]
        if card["name"]:
            found.append({"i": index, "t": frame["elapsed_s"], "card": card["name"], "cost": card["cost"],
                          "elixir": frame["own_elixir"], "target": engine.get("target"),
                          "evolved": bool(details.get("evolution_ready"))})
    return found


def _opponent_plays(frames: list[dict]) -> list[tuple[float, str]]:
    found, known = [], 0
    for frame in frames:
        log = (frame.get("opponent_cycle") or {}).get("play_log") or ()
        found += [(frame["elapsed_s"], name) for name in log[known:]]
        known = max(known, len(log))
    return found


def _seconds(frames: list[dict]):
    """(這一幀, 到下一幀的秒數)。中斷太久的不算。"""
    for frame, after in zip(frames, frames[1:]):
        gap = after["elapsed_s"] - frame["elapsed_s"]
        if 0 < gap <= MAX_GAP_S:
            yield frame, gap


def _cause(frames, event, plays, missed, spells) -> str:
    """塔這次掉血前，我方哪裡沒做到。由上往下第一個符合的算，所以是粗分，不是證明。"""
    t, start = event["t"], event["t"] - CAUSE_S
    if not event["near"]:
        return "enemy_spell" if any(t - 3 <= when <= t for when in spells) else "unseen"
    if any(start <= when <= t for when in missed):
        return "tap_failed"
    window = [f for f in frames[max(0, event["i"] - 60):event["i"] + 1] if f["elapsed_s"] >= start]
    if any(b["elapsed_s"] - a["elapsed_s"] > MAX_GAP_S for a, b in zip(window, window[1:])):
        return "slow"
    if any(start <= play["t"] <= t for play in plays):
        return "held_badly"
    costs = [card["cost"] for f in window for card in f["hand"] if card["name"]]
    if not costs or max(f["own_elixir"] for f in window) < min(costs):
        return "no_elixir"
    return "no_answer"


def _two_lanes(frames: list[dict], drops: list[dict], until: float) -> tuple[int, float]:
    """兩路同時有敵兵過河、持續 1 秒以上算一次；塔血算到結束後 5 秒。"""
    episodes, start, last = [], None, None
    for frame in frames:
        lanes = {u["x"] < 9 for u in frame["units"]
                 if u["side"] == "enemy" and u["y"] < RIVER_Y and u.get("category") not in ("spell_projectile", "tower_troop")}
        t = frame["elapsed_s"]
        if len(lanes) == 2:
            start, last = (t if start is None else start), t
        elif start is not None and t - last > LOOKBACK_S:
            episodes.append((start, last))
            start = None
    if start is not None:
        episodes.append((start, last))
    episodes = [(a, b) for a, b in episodes if b - a >= 1]
    lost = sum(e["drop"] for e in drops if any(a <= e["t"] <= b + 5 for a, b in episodes))
    return sum(a <= until for a, _ in episodes), lost


def _spell_effect(frames, play) -> str:
    """法術到達時，落點附近（會滾的看整條路）有沒有東西。只看位置，沒有量實際傷害。"""
    x, y = play["target"]
    name, reach, first = play["card"], 0.0, 0.0
    if name in ROLLS:
        reach, speed = ROLLS[name]
        first, last = ROLL_S, ROLL_S + reach / speed
    elif name in SPEED:
        lands = LAUNCH_S + math.dist(KING["ally"], (x, y)) / SPEED[name]
        first, last = lands - .5, lands + .5
    else:
        last = 1.5
    for frame in frames[play["i"]:]:
        age = frame["elapsed_s"] - play["t"]
        if age > last:
            break
        if age >= first and any(u["side"] == "enemy" and u.get("category") != "spell_projectile"
                                and math.dist((u["x"], u["y"]), (x, min(max(u["y"], y), y + reach))) <= 3 for u in frame["units"]):
            return "unit"
    path = [(x, y + step * reach / 10) for step in range(11)]
    return "tower" if any(math.dist(xy, spot) <= 3 for xy in ENEMY_TOWERS.values() for spot in path) else "nothing"


def _still_in_hand(frames, plays, card: str, t: float) -> bool:
    """沒看到單位時，牌是不是還留在同一格。留著才是沒按成；牌不見了只是沒認出單位。"""
    play = min((p for p in plays if p["card"] == card and abs(p["t"] - t) <= 1), key=lambda p: abs(p["t"] - t), default=None)
    if play is None:
        return False
    slot = frames[play["i"]]["engine"]["slot"]
    names = [f["hand"][slot]["name"] for f in frames[play["i"]:play["i"] + 40] if 1 <= f["elapsed_s"] - play["t"] <= 2.4]
    return bool(names) and all(name == card for name in names)


def _opponent_high(frame) -> float:
    """對手最多有多少聖水。沒讀到當成滿的；0 是真的 0。"""
    high = (frame.get("opponent_elixir") or {}).get("high")
    return 10.0 if high is None else high


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _exposed(value: float | None, limit: float, times: float = 0, cost: float | None = None) -> Seen:
    return Seen(None if value is None else value >= limit, times, cost)


def _hand_health(path: Path) -> tuple[float | None, list[str] | None]:
    try:
        if not hand_reading.COST:
            hand_reading.COST.update(hand_reading._costs())
        report = hand_reading.analyse(*hand_reading.load(path))
    except (ValueError, KeyError, IndexError):  # 中斷時最後一行可能不完整
        return None, None
    if report is None or report.agreement < hand_reading.MIN_AGREEMENT:
        return None, None
    return report.blank, sorted(hand_reading.unread_cards(report))


def _state_blocks(frames, own_drops, enemy_drops) -> dict:
    """每種局面打了多久、雙方各掉多少塔血。勝負已經決定的倒塔本身算在倒之前的局面。"""
    falls = sorted([(e["t"], "enemy") for e in enemy_drops if e["left"] == 0] + [(e["t"], "own") for e in own_drops if e["left"] == 0])

    def labels(t):
        lead = sum(1 if side == "enemy" else -1 for when, side in falls if when < t)
        yield "lead.ahead" if lead > 0 else "lead.behind" if lead < 0 else "lead.even"
        yield "time.overtime" if t >= 180 else "time.double" if t >= 120 else "time.single"

    blocks = defaultdict(lambda: {"seconds": 0.0, "lost": 0.0, "dealt": 0.0})
    for frame, gap in _seconds(frames):
        for name in labels(frame["elapsed_s"]):
            blocks[name]["seconds"] += gap
    for key, events in (("lost", own_drops), ("dealt", enemy_drops)):
        for event in events:
            for name in labels(event["t"]):
                blocks[name][key] += event["drop"]
    return {name: {k: round(v, 3) for k, v in block.items()} for name, block in blocks.items()}


def read_live(folder: Path, cards: dict) -> Match | None:
    """沒打完或沒有對戰畫面就回 None。"""
    metrics, decisions = folder / "metrics.jsonl", folder / "decision.jsonl"
    if not metrics.is_file() or not decisions.is_file():
        return None
    outcome, finished, missed, abilities, model, react = None, False, [], Counter(), None, None
    for row in _rows(metrics):
        kind = row.get("kind")
        if kind == "match":
            outcome, finished, react = row.get("outcome"), True, row.get("react_ms_p50")
        elif kind == "spawn_miss":
            missed.append((row.get("card"), row["t"] - MISS_AFTER_S))
        elif kind == "ability":
            abilities[row.get("card")] += 1
        elif kind == "model":
            model = row.get("sha256") or row.get("round")
    frames = [r for r in _rows(decisions) if r.get("screen") == "battle" and len(r.get("hand") or ()) == 4]
    if not finished or len(frames) < 2:
        return None

    deck = tuple(sorted(next((f["own_deck"] for f in reversed(frames) if f.get("own_deck")), ())))
    match = Match(str(folder), "live", {"victory": True, "defeat": False}.get(outcome), deck, None if model is None else str(model))
    seen, facts = match.seen, match.facts
    first, end = frames[0]["elapsed_s"], frames[-1]["elapsed_s"]
    plays, opponent = _plays(frames), _opponent_plays(frames)
    missed = [t for card, t in missed if _still_in_hand(frames, plays, card, t)]
    failed = [f["elapsed_s"] for f in frames if f.get("execution_error")]
    own_drops, enemy_drops = _drops(frames, OWN_TOWERS), _drops(frames, ENEMY_TOWERS)
    spells = [t for t, name in opponent if cards.get(name, {}).get("kind") == "spell"]
    for event in own_drops:
        event["near"] = sorted(_near(frames, event["i"], OWN_TOWERS[event["tower"]], "enemy", NEAR_TILES, LOOKBACK_S))
        event["cause"] = _cause(frames, event, plays, missed + failed, spells)

    # 「有沒有出現」只看第一座塔倒之前、而且在前 120 秒內。塔倒之後的打法常是輸贏的結果，不是原因。
    first_fall = min((e["t"] for e in own_drops + enemy_drops if e["left"] == 0), default=math.inf)
    until = min(EARLY_S, first_fall, end)
    early = [f for f in frames if f["elapsed_s"] <= until]
    early_s = sum(gap for _, gap in _seconds(early))
    enough = early_s >= MIN_EARLY_S

    # 對手牌組：前 120 秒看到的牌。塔血照塔邊的敵人平分，是估計。
    cost = defaultdict(float)
    for event in own_drops:
        for name in event["near"]:
            cost[_released_by(name, event["t"], opponent)] += event["drop"] / len(event["near"])
    shown = Counter(name for t, name in opponent if t <= EARLY_S)
    if opponent:
        seen.update(deck_items(cards, shown, cost, shown))
    facts["enemy_cost"] = {k: round(v, 3) for k, v in cost.items()}
    facts["enemy_plays"] = dict(Counter(name for _, name in opponent))

    # 程式的問題：看錯、按錯、太慢
    span = end - first
    looks = (len(frames) - 1) / span if span > 0 else None
    seen["sys.slow"] = Seen(None if looks is None else looks < MIN_LOOKS_PER_S)
    blank, unread = _hand_health(decisions)
    seen["sys.hand_blank"] = _exposed(blank, MAX_BLANK)
    seen["sys.hand_unread"] = Seen(None if unread is None else bool(unread), len(unread or ()))
    lost = sum(e["drop"] for e in own_drops)
    unseen = sum(e["drop"] for e in own_drops if e["cause"] == "unseen")
    seen["sys.unseen"] = _exposed(_share(unseen, lost) if lost >= .1 else None, .3,
                                  sum(e["cause"] == "unseen" for e in own_drops), unseen)
    allies = [u["name"] for f in early for u in f["units"] if u["side"] == "ally" and u.get("category") not in ("spell_projectile", "tower_troop")]
    strangers = sum(name not in deck for name in allies)
    seen["sys.wrong_ally"] = _exposed(_share(strangers, len(allies)) if deck else None, .2)
    bodies = [p for p in plays if cards.get(p["card"], {}).get("kind") != "spell"]
    seen["sys.tap_failed"] = _exposed(_share(len(missed) + len(failed), len(bodies)) if len(bodies) >= 5 else None, .2,
                                      len(missed) + len(failed), sum(e["drop"] for e in own_drops if e["cause"] == "tap_failed"))

    # 防守
    times, lane_cost = _two_lanes(frames, own_drops, until)
    seen["def.two_lanes"] = Seen(times > 0 if enough else None, times, lane_cost)

    # 聖水
    full_all = sum(gap for f, gap in _seconds(frames) if f["own_elixir"] >= FULL)
    full = sum(gap for f, gap in _seconds(early) if f["own_elixir"] >= FULL)
    seen["elx.full"] = _exposed(_share(full, early_s) if enough else None, .15, round(full, 1))
    punished, punished_cost, last_end = 0, 0.0, -math.inf
    for play in plays:
        if play["elixir"] - play["cost"] >= EMPTY or play["t"] < last_end:
            continue
        push = next((t for t, name in opponent if play["t"] < t <= play["t"] + 5 and cards.get(name, {}).get("cost", 0) >= BIG_PUSH), None)
        if push is None:
            continue
        last_end = play["t"] + AFTER_PLAY_S
        punished_cost += sum(e["drop"] for e in own_drops if push <= e["t"] <= last_end)
        punished += play["t"] <= until
    seen["elx.empty"] = Seen(punished > 0 if enough and opponent else None, punished, punished_cost)
    facts["full_seconds"] = round(full_all, 1)

    # 進攻：主攻手是自己牌組裡主要用來打塔的牌
    attackers = MAIN_ATTACK & set(deck)
    attacks = [dict(p, dealt=0.0, low=_opponent_high(frames[p["i"]]) <= EMPTY)
               for p in plays if p["card"] in attackers]
    for event in enemy_drops:
        near = _near(frames, event["i"], ENEMY_TOWERS[event["tower"]], "ally", HOG_TILES, LOOKBACK_S)
        owner = next((a for a in reversed(attacks) if a["card"] in near and 0 < event["t"] - a["t"] <= AFTER_PLAY_S), None)
        if owner is not None:
            owner["dealt"] += event["drop"]
    facts["attacks"] = [{"t": round(a["t"], 1), "card": a["card"], "dealt": round(a["dealt"], 3), "low": a["low"]} for a in attacks]
    chances, taken, open_until = 0, 0, -math.inf
    for frame in early:
        t, high = frame["elapsed_s"], (frame.get("opponent_elixir") or {}).get("high")
        ready = any(c["name"] in attackers and c["cost"] <= frame["own_elixir"] for c in frame["hand"])
        if high is None or high > EMPTY or not ready or t < open_until:
            continue
        if any(u["side"] == "enemy" and u["y"] < RIVER_Y for u in frame["units"]):
            continue  # 正在防守
        chances, open_until = chances + 1, t + 5
        taken += any(t <= a["t"] <= t + 3 for a in attacks)
    seen["atk.missed_low"] = _exposed(_share(chances - taken, chances) if attackers and chances >= 2 else None, .5, chances - taken)

    # 法術、技能、進化：有沒有放著不用，或用了沒效果
    effects = Counter(_spell_effect(frames, p) for p in plays if cards.get(p["card"], {}).get("kind") == "spell" and p["target"])
    seen["use.spell_nothing"] = _exposed(_share(effects["nothing"], sum(effects.values())), .3, effects["nothing"])
    facts["spells"] = dict(effects)
    used = Counter(p["card"] for p in plays)
    idle = Counter()
    for frame, gap in _seconds(frames):
        for card in frame["hand"]:
            if card["name"] and card["cost"] <= frame["own_elixir"]:
                idle[card["name"]] += gap
    for name in deck:
        if cards.get(name, {}).get("kind") == "spell":
            seen[f"use.idle.{name}"] = Seen(idle[name] >= 60 and not used[name] if span >= EARLY_S else None, used[name])
    facts["held_seconds"] = {name: round(s, 1) for name, s in idle.items()}
    facts["used"] = dict(used)
    if any("abilities" in f for f in frames):
        lit = Counter()
        for frame, gap in _seconds(frames):
            for name in frame.get("abilities") or ():
                lit[name] += gap
        if lit:
            ignored = [name for name, s in lit.items() if s >= 10 and not abilities[name]]
            seen["use.ability_idle"] = Seen(bool(ignored), len(ignored))
        facts["ability"] = {name: {"lit_s": round(s, 1), "pressed": abilities[name]} for name, s in lit.items()}
    evolution = sum(gap for f, gap in _seconds(frames)
                    if any(c.get("evolution_ready") and c["cost"] <= f["own_elixir"] for c in f.get("hand_details") or ()))
    evolved = sum(p["evolved"] for p in plays)
    if evolution or evolved:
        seen["use.evolution_idle"] = Seen(evolution >= 30 and not evolved, evolved)
    facts["evolution"] = {"ready_s": round(evolution, 1), "used": evolved}

    # 對手塔的等級。讀不到等級時 run_live 記成同級，所以「沒有比較高」包含沒讀到。
    gaps = []
    for frame in frames:
        scale = [next((tower["hp"] / tower["hp_ratio"] for name, tower in frame["towers"].items()
                       if name.startswith(side) and not name.endswith("king") and tower.get("hp") and tower.get("hp_ratio")), None)
                 for side in ("enemy", "ally")]
        if None not in scale:
            gaps.append(round(math.log(scale[0] / scale[1]) / math.log(1.1)))
    if gaps:
        seen["cond.level"] = _exposed(statistics.median(gaps), 2)

    causes = Counter()
    for event in own_drops:
        causes[event["cause"]] += event["drop"]
    ahead = [("enemy" if e in enemy_drops else "own") for e in sorted(own_drops + enemy_drops, key=lambda e: e["t"]) if e["left"] == 0]
    facts |= {"seconds": round(span, 1), "looks_per_s": looks and round(looks, 2), "react_ms": react, "unread_cards": unread,
              "own_lost": round(lost, 3), "enemy_lost": round(sum(e["drop"] for e in enemy_drops), 3),
              "own_drops": [{k: e[k] for k in ("t", "tower", "drop", "near", "cause")} for e in own_drops],
              "causes": {k: round(v, 3) for k, v in causes.items()}, "first_tower": ahead[0] if ahead else None,
              "overtime": end >= 180, "states": _state_blocks(frames, own_drops, enemy_drops)}
    return match


# ---- 模擬考試 ----

def sim_rows(report: dict) -> list[dict]:
    """arena.py 或 exam.py 報告裡，受測版本打的每一局。--account 的第一份成績是受測版本，後面是對照。"""
    if "rows" in report:
        return report["rows"]
    results = report.get("results") or []
    if results and "player" in results[0]:
        results = results[:1]
    return [row for result in results for row in result.get("per_game", ())]


def read_sim(row: dict, name: str, cards: dict, decision_ticks: int | None, model: str | None = None) -> Match | None:
    """模擬只留每局摘要，所以只有對手牌組、對手類型、等級差和滿聖水算得出來。平手算沒贏，和 arena 的勝率一樣。"""
    if row.get("result") not in ("win", "loss", "draw"):
        return None
    match = Match(name, "sim", row["result"] == "win", tuple(sorted(row["decks"]["a"])), model)
    match.seen.update(deck_items(cards, row["decks"]["b"]))
    for part in filter(None, (row.get("group") or row.get("opponent") or "").split("|")):
        match.seen[f"sim.{part}"] = Seen(True, 1)
    levels = row.get("seat_levels")
    if levels:
        own, other = levels[row["seat"]][0], levels[1 - row["seat"]][0]
        match.seen["cond.level"] = Seen(other - own >= 2, other - own)
    if decision_ticks and row.get("tick") and "full_waits" in row.get("a", {}):
        full = row["a"]["full_waits"] * decision_ticks
        match.seen["elx.full"] = Seen(full / row["tick"] >= .15, round(full / 20, 1))
    match.facts["seconds"] = row.get("tick", 0) / 20
    return match
