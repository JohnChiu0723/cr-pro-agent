"""自動找弱點：讀一批對局（贏的、輸的都算），列出「常出現又最傷勝率」的項目。不用 AI，也不碰遊戲。

    py -3.12 scripts/find_weaknesses.py --last 120                 # 實機最近 120 場
    py -3.12 scripts/find_weaknesses.py --sim runs/xxx/exam.json   # 模擬考試（arena.py 或 exam.py 的報告）

輸出 weaknesses.json 和 weaknesses.md。

「少贏多少」= 沒出現的場的勝率 - 全部的勝率，也就是「出現的比例 x 有出現和沒出現的勝率差」。
這是同時發生，不是證明它造成輸球：對手比較強時，兩件事會一起出現。要在模擬裡從同一個局面試不同打法才算數。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

if __package__:
    from . import weakness_events as events
    from .analyze_live_match import _rows
else:
    import weakness_events as events
    from analyze_live_match import _rows

ROOT = Path(__file__).resolve().parents[1]
MIN_GROUP = 10     # 有出現、沒出現都至少要這麼多場，才比勝率
SURE = .05         # 同時看很多項時，允許「確定有關」裡有這個比例是碰巧（Benjamini-Hochberg）

# 編號: (類別, 名稱, 怎麼補)
ITEMS = {
    "sys.slow": ("程式", "判斷太慢（每秒不到 3.95 次）", "程式"),
    "sys.hand_blank": ("程式", "手牌空格超過 12%", "程式"),
    "sys.hand_unread": ("程式", "有牌超過 16% 的時間讀不到", "程式"),
    "sys.unseen": ("程式", "塔血有三成以上看不到是誰打的", "程式"),
    "sys.wrong_ally": ("程式", "兩成以上的我方單位不在牌組裡（認錯敵我或卡名）", "程式"),
    "sys.tap_failed": ("程式", "兩成以上的出牌沒看到單位（沒按成或沒認出來）", "程式"),
    "cond.level": ("對手", "對手塔高 2 級以上", "不是打法問題"),
    "deck.any_air": ("對手牌組", "對手有空中部隊", "訓練"),
    "deck.any_swarm": ("對手牌組", "對手有成群小兵", "訓練"),
    "def.two_lanes": ("防守", "兩路同時被進攻", "訓練"),
    "elx.full": ("聖水", "聖水滿著的時間超過 15%", "訓練"),
    "elx.empty": ("聖水", "剛花光聖水就被大牌進攻", "訓練"),
    "atk.missed_low": ("進攻", "對手沒聖水時，一半以上沒出主攻手", "訓練"),
    "use.spell_nothing": ("法術技能進化", "三成以上的法術落點附近沒東西", "訓練"),
    "use.ability_idle": ("法術技能進化", "英雄技能亮了 10 秒以上，整場沒按", "訓練"),
    "use.evolution_idle": ("法術技能進化", "進化準備好 30 秒以上，整場沒用", "訓練"),
}
CAUSES = {
    "unseen": ("看錯", "塔邊看不到敵人"), "tap_failed": ("按錯", "前 6 秒有出牌沒成功"), "slow": ("太慢", "前 6 秒有超過 1 秒沒在看"),
    "no_elixir": ("打法", "前 6 秒聖水都不夠出任何一張"), "no_answer": ("打法", "出得起，但前 6 秒沒出牌"),
    "held_badly": ("打法", "有出牌，還是掉血"), "enemy_spell": ("對手法術", "對手剛出法術，塔邊沒有兵"),
}
STATES = {"lead.ahead": "領先", "lead.even": "平手", "lead.behind": "落後",
          "time.single": "一般（2 分鐘前）", "time.double": "雙倍聖水（2 到 3 分鐘）", "time.overtime": "加時"}
NOT_RECORDED = {
    "live": [
        ("平手和沒讀到結果分不開", "結算時把平手寫成 draw，並記雙方皇冠數"),
        ("對手和我方的獎盃、對手卡牌等級", "開打時讀雙方獎盃；卡牌等級量不到就寫量不到，不要寫成同級"),
        ("塔的等級沒讀到時會記成同級", "decision.jsonl 另外記等級有沒有讀到"),
        ("每次塔血是誰打的，現在是照塔邊的敵人平分", "記每個敵方單位的攻擊目標；做不到就維持估計"),
        ("法術實際造成多少傷害", "記出手前後 2 秒內，落點附近每個敵人的血量"),
        ("出牌沒看到單位時，是沒按成還是沒認出來", "出牌後 1 秒記聖水有沒有扣、手牌有沒有換"),
        ("國王塔第一次被打掉的血", "國王塔的血條出現前，記成滿血"),
    ],
    "sim": [
        ("防守各掉多少塔血、主攻手傷害、兩路同時進攻、花光聖水、法術技能進化、領先落後", "考試時抽一部分對局，照實機 decision.jsonl 的格式逐次存下雙方單位、塔血、聖水和出牌"),
    ],
}


def names_zh() -> dict[str, str]:
    path = ROOT / "configs" / "card_names_zh.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def describe(key: str, zh: dict[str, str]) -> tuple[str, str, str]:
    if key in ITEMS:
        return ITEMS[key]
    kind, _, name = key.partition(".")
    if kind == "deck":
        return "對手牌組", f"對手有{zh.get(name, name)}" + ("（主要進攻牌）" if name in events.MAIN_ATTACK else ""), "訓練"
    if kind == "use":
        name = name.removeprefix("idle.")
        return "法術技能進化", f"{zh.get(name, name)}出得起 60 秒以上，整場沒用", "訓練"
    return "模擬對手", f"對手類型 {name}", "訓練"


def wilson(wins: int, games: int) -> tuple[float, float]:
    z, rate = 1.96, wins / games
    middle = (rate + z * z / (2 * games)) / (1 + z * z / games)
    half = z / (1 + z * z / games) * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games))
    return middle - half, middle + half


def difference(wins_without: int, without: int, wins_with: int, with_: int) -> tuple[float, float, float]:
    """勝率差（沒出現 - 有出現）和 95% 範圍（Newcombe）。"""
    a, b = wins_without / without, wins_with / with_
    (a_low, a_high), (b_low, b_high) = wilson(wins_without, without), wilson(wins_with, with_)
    return a - b, a - b - math.hypot(a - a_low, b_high - b), a - b + math.hypot(a_high - a, b - b_low)


def fisher(wins_without: int, without: int, wins_with: int, with_: int) -> float:
    """兩組勝率一樣時，碰巧差這麼多的機率（雙尾）。"""
    total, wins = without + with_, wins_without + wins_with

    def log_choose(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    chances = [math.exp(log_choose(without, k) + log_choose(with_, wins - k) - log_choose(total, wins))
               for k in range(max(0, wins - with_), min(without, wins) + 1)]
    here = chances[wins_without - max(0, wins - with_)]
    return min(1.0, sum(p for p in chances if p <= here * (1 + 1e-9)))


def false_discovery(values: dict[str, float]) -> dict[str, float]:
    """一次檢查很多項，碰巧「有差」的也會變多；這裡把它算進去（Benjamini-Hochberg）。"""
    result, lowest = {}, 1.0
    for rank, (key, p) in reversed(list(enumerate(sorted(values.items(), key=lambda item: item[1]), 1))):
        lowest = min(lowest, p * len(values) / rank)
        result[key] = lowest
    return result


def rank(matches: list[events.Match], tried: dict, zh: dict[str, str]) -> list[dict]:
    known = [m for m in matches if m.won is not None]
    keys = {key for m in known for key in m.seen}
    has_deck = {id(m) for m in known if "deck.any_air" in m.seen}
    rows, chances = [], {}
    for key in sorted(keys):
        with_, without, times, cost = [], [], 0, []
        for m in known:
            found = m.seen.get(key)
            if found is None and (key.startswith("sim.") or key.startswith("deck.") and id(m) in has_deck):
                found = events.Seen(False)
            if found is None or found.exposed is None:
                continue
            (with_ if found.exposed else without).append(m.won)
            if found.exposed:
                times += found.times
                if found.cost is not None:
                    cost.append(found.cost)
        measured = len(with_) + len(without)
        if not with_:
            continue
        group, name, fix = describe(key, zh)
        history = tried.get(key, {})
        row = {"id": key, "group": group, "name": name, "fix": fix, "matches_with": len(with_), "matches_measured": measured,
               "matches_unmeasured": len(known) - measured, "win_rate_with": sum(with_) / len(with_),
               "win_rate_without": sum(without) / len(without) if without else None,
               "tower_lost_per_match": sum(cost) / len(cost) if cost else None, "times": round(times, 1),
               "status": history.get("status", "還沒補過"), "tried": history.get("tried", [])}
        if min(len(with_), len(without)) >= MIN_GROUP:
            numbers = sum(without), len(without), sum(with_), len(with_)
            gap, low, high = difference(*numbers)
            share = len(with_) / measured
            row |= {"loses": gap * share, "loses_95": [low * share, high * share]}
            chances[key] = row["p"] = fisher(*numbers)
        rows.append(row)
    adjusted = false_discovery(chances)
    for row in rows:
        if row["id"] not in adjusted:
            row["confidence"] = "場數太少，還不確定"
            continue
        row["q"] = adjusted[row["id"]]
        row["confidence"] = ("確定有關" if row["q"] <= SURE else
                             "可能有關" if row["loses_95"][0] > 0 or row["loses_95"][1] < 0 else "還不確定")
    # 夠多場的照少贏多少排；場數太少的放後面，照出現場數排。
    return sorted(rows, key=lambda r: (0, -r["loses"]) if "loses" in r else (1, -r["matches_with"]))


def _rate(matches) -> dict:
    known = [m.won for m in matches if m.won is not None]
    return {"matches": len(known), "wins": sum(known), "win_rate": sum(known) / len(known) if known else None,
            "win_rate_95": list(wilson(sum(known), len(known))) if known else None}


def details(matches: list[events.Match], tried: dict) -> dict:
    """不排名的描述：這些和輸贏綁在一起（輸的場塔血一定掉比較多），不能拿勝率差當證據。"""
    causes, by_result = Counter(), {True: Counter(), False: Counter()}
    plays, cost = Counter(), Counter()
    states = defaultdict(Counter)
    attacks, spells = defaultdict(lambda: {"low": [], "other": []}), Counter()
    ability, evolution = defaultdict(Counter), Counter()
    for m in matches:
        causes.update(m.facts["causes"])
        if m.won is not None:
            by_result[m.won].update(m.facts["causes"])
        plays.update(m.facts["enemy_plays"])
        cost.update(m.facts["enemy_cost"])
        spells.update(m.facts["spells"])
        evolution.update(m.facts["evolution"])
        for name, block in m.facts["states"].items():
            states[name].update(block)
        for attack in m.facts["attacks"]:
            attacks[attack["card"]]["low" if attack["low"] else "other"].append(attack["dealt"])
        for name, item in m.facts.get("ability", {}).items():
            ability[name].update(item)
    total = sum(causes.values())
    ahead = [m for m in matches if m.facts["first_tower"] == "enemy"]
    lost_ahead = sum(m.won is False for m in ahead)
    known = sum(m.won is not None for m in matches)
    return {
        "tower_lost_by_cause": {key: {"lost": round(value, 2), "share": value / total if total else None,
                                      "per_win": by_result[True][key] / max(1, sum(m.won is True for m in matches)),
                                      "per_loss": by_result[False][key] / max(1, sum(m.won is False for m in matches))}
                                for key, value in causes.most_common()},
        "tower_lost_by_enemy": {name: {"lost": round(value, 2), "plays": plays[name],
                                       "per_play": value / plays[name] if plays[name] else None}
                                for name, value in cost.most_common(15) if value > 0},
        "attacks": {card: {when: {"plays": len(dealt), "hits": sum(d > 0 for d in dealt),
                                  "dealt_per_play": sum(dealt) / len(dealt) if dealt else None,
                                  "dealt_per_hit": sum(dealt) / sum(d > 0 for d in dealt) if any(dealt) else None}
                           for when, dealt in kinds.items()} for card, kinds in attacks.items()},
        "spells": dict(spells), "ability": {k: dict(v) for k, v in ability.items()}, "evolution": dict(evolution),
        "full_seconds_per_match": sum(m.facts["full_seconds"] for m in matches) / len(matches),
        "states": {name: {"minutes": s["seconds"] / 60, "lost_per_minute": s["lost"] / s["seconds"] * 60 if s["seconds"] else None,
                          "dealt_per_minute": s["dealt"] / s["seconds"] * 60 if s["seconds"] else None}
                   for name, s in ((name, states[name]) for name in STATES if name in states)},
        "first_tower": {"先拿一塔": _rate(ahead), "先掉一塔": _rate([m for m in matches if m.facts["first_tower"] == "own"]),
                        "打到加時": _rate([m for m in matches if m.facts["overtime"]])},
        "lead_lost": {"matches": lost_ahead, "at_most_loses": lost_ahead / known if known else None, **tried.get("lead_lost", {})},
    }


def build(matches: list[events.Match], tried: dict, zh: dict[str, str]) -> dict:
    source = matches[0].source
    overall = _rate(matches)
    n = overall["matches"]
    return {
        "made_at": datetime.now().isoformat(timespec="seconds"), "source": source, **overall,
        "unknown_result": len(matches) - n, "deck": list(matches[0].deck),
        "models": dict(Counter(m.model or "沒記到" for m in matches)),
        # 一半場次有出現、勝率約五成時，八成機會看得出來的最小勝率差。
        "smallest_visible_gap": 2.8 * math.sqrt(.25 / (n / 2) * 2) if n else None,
        "weaknesses": rank(matches, tried, zh),
        "details": details(matches, tried) if source == "live" else None,
        "not_recorded": [{"what": what, "record": how} for what, how in NOT_RECORDED[source]],
    }


def _points(value: float | None, signed: bool = False) -> str:
    return "—" if value is None else f"{value * 100:{'+' if signed else ''}.1f}"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def markdown(report: dict, zh: dict[str, str]) -> str:
    live = report["source"] == "live"
    low, high = report["win_rate_95"] or (None, None)
    lines = [f"# 弱點表（{'實機' if live else '模擬考試'}，{report['made_at'][:16].replace('T', ' ')}）", "",
             f"{report['matches']} 場有結果，勝率 {_percent(report['win_rate'])}（95% 範圍 {_percent(low)} 到 {_percent(high)}）。"
             + (f"另外 {report['unknown_result']} 場平手或沒讀到，不算。" if report["unknown_result"] else ""),
             "牌組：" + "、".join(zh.get(name, name) for name in report["deck"])]
    if len(report["models"]) > 1:
        lines.append("注意：這批混了不同版本的模型：" + "、".join(f"{k[:12]}（{v} 場）" for k, v in report["models"].items()))
    if report["smallest_visible_gap"]:
        lines.append(f"這個場數，兩組各半時勝率要差 {report['smallest_visible_gap'] * 100:.0f} 個百分點左右才容易看出來；更小的差距多半會寫「還不確定」。")
    lines += ["", "**有關不等於造成。**這張表只說「出現的場贏得比較少」，也可能是對手比較強。動手補之前，要先在模擬裡重現，確定有更好的打法。",
              "", "## 照少贏多少排", "",
              "| 弱點 | 類別 | 出現場數 | 有出現的勝率 | 沒出現的勝率 | 少贏幾個百分點（95%） | 有多確定 | 每場掉塔血 | 先修 | 試過 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    shown = [row for row in report["weaknesses"] if row.get("loses", 0) > 0]
    for row in shown:
        history = "；".join(f"{item['date']} {item['what']}：{item['result']}" for item in row["tried"]) or "沒有"
        lines.append(f"| {row['name']} `{row['id']}` | {row['group']} | {row['matches_with']}／{row['matches_measured']} | {_percent(row['win_rate_with'])} | "
                     f"{_percent(row['win_rate_without'])} | {_points(row['loses'])}（{_points(row['loses_95'][0])} 到 {_points(row['loses_95'][1])}） | "
                     f"{row['confidence']} | {'—' if row['tower_lost_per_match'] is None else format(row['tower_lost_per_match'], '.2f')} | {row['fix']} | {history} |")
    if not shown:
        lines.append("| 沒有夠多場可以比的項目 | | | | | | | | | |")
    few = [row for row in report["weaknesses"] if "loses" not in row]
    if few:
        lines += ["", f"## 場數太少，先收集（有出現和沒出現都要滿 {MIN_GROUP} 場）", "",
                  "、".join(f"{row['name']}（{row['matches_with']}／{row['matches_measured']} 場）" for row in few[:40])
                  + (f"，還有 {len(few) - 40} 項在 weaknesses.json" if len(few) > 40 else "")]
    if live:
        lines += _live_sections(report["details"], zh)
    lines += ["", "## 量不到，要補記", ""] + [f"- {item['what']}。要補記：{item['record']}。" for item in report["not_recorded"]]
    return "\n".join(lines) + "\n"


def _live_sections(detail: dict, zh: dict[str, str]) -> list[str]:
    def number(value, form=".2f"):
        return "—" if value is None else format(value, form)

    lines = ["", "## 我方塔血怎麼掉的（1.0 是一座滿血的塔）", "",
             "粗分：每次掉血只歸到第一個符合的原因。輸的場本來就掉比較多，所以這裡不能當輸球的原因。", "",
             "| 誰的問題 | 情況 | 佔全部 | 贏的場平均 | 輸的場平均 |", "|---|---|---|---|---|"]
    for key, item in detail["tower_lost_by_cause"].items():
        lines.append(f"| {CAUSES[key][0]} | {CAUSES[key][1]} | {_percent(item['share'])} | {item['per_win']:.2f} | {item['per_loss']:.2f} |")
    lines += ["", "| 塔掉血時在旁邊的敵人（平分估計） | 掉的塔血 | 對手出了幾次 | 每次 |", "|---|---|---|---|"]
    for name, item in detail["tower_lost_by_enemy"].items():
        lines.append(f"| {zh.get(name, name)} | {item['lost']:.2f} | {item['plays']} | {number(item['per_play'])} |")
    lines += ["", "## 進攻", "", "| 主攻手 | 時機 | 出手 | 打到塔 | 每次出手的塔血 | 打到時的塔血 |", "|---|---|---|---|---|---|"]
    for card, kinds in detail["attacks"].items():
        for when, item in kinds.items():
            lines.append(f"| {zh.get(card, card)} | {'對手最多剩 3 滴' if when == 'low' else '其他'} | {item['plays']} | {item['hits']} | "
                         f"{number(item['dealt_per_play'])} | {number(item['dealt_per_hit'])} |")
    spells = detail["spells"]
    lines += ["", "## 聖水、法術、技能、進化", "",
              f"- 聖水滿著：平均每場 {detail['full_seconds_per_match']:.1f} 秒。",
              f"- 法術落點：附近有敵人 {spells.get('unit', 0)} 次、只有塔 {spells.get('tower', 0)} 次、沒東西 {spells.get('nothing', 0)} 次。"]
    lines += [f"- {zh.get(name, name)}技能：可以按的時間共 {item['lit_s']:.0f} 秒，按了 {item['pressed']} 次。" for name, item in detail["ability"].items()]
    evolution = detail["evolution"]
    lines += [f"- 進化：準備好而且出得起的時間共 {evolution.get('ready_s', 0):.0f} 秒，用了 {evolution.get('used', 0)} 次。", "",
              "## 局面", "", "| 局面 | 打了幾分鐘 | 每分鐘我方掉塔血 | 每分鐘對方掉塔血 |", "|---|---|---|---|"]
    for name, item in detail["states"].items():
        lines.append(f"| {STATES[name]} | {item['minutes']:.0f} | {number(item['lost_per_minute'])} | {number(item['dealt_per_minute'])} |")
    lines += ["", "| | 場數 | 勝率（95%） |", "|---|---|---|"]
    for name, item in detail["first_tower"].items():
        rate = "—" if not item["matches"] else f"{_percent(item['win_rate'])}（{_percent(item['win_rate_95'][0])} 到 {_percent(item['win_rate_95'][1])}）"
        lines.append(f"| {name} | {item['matches']} | {rate} |")
    lost = detail["lead_lost"]
    lines += ["", f"先拿一塔還輸：{lost['matches']} 場。全部救回來，勝率最多多 {_points(lost['at_most_loses'])} 個百分點 `lead_lost`。"]
    lines += [f"試過：{item['date']} {item['what']}：{item['result']}。" for item in lost.get("tried", ())]
    return lines


def live_folders(roots: list[Path], every_mode: bool) -> list[Path]:
    """照結束時間排的對局資料夾。有 matches.jsonl 的，只留一般對戰。"""
    records = {}
    for root in roots:
        for log in root.rglob("matches.jsonl"):
            for row in _rows(log):
                records[(log.parent / str(row.get("folder"))).resolve()] = row
    found = {path.parent.resolve() for root in roots for path in root.rglob("metrics.jsonl")}
    if not every_mode:
        found = {folder for folder in found if records.get(folder, {}).get("mode", "battle") == "battle"}

    def ended(folder):
        when = records.get(folder, {}).get("ended_at")
        return datetime.fromisoformat(when).timestamp() if when else (folder / "metrics.jsonl").stat().st_mtime

    return sorted(found, key=ended)


def same_deck(matches: list[events.Match]) -> list[events.Match]:
    """只留最新一場用的牌組：換牌組後要重新檢查，不能混著算。"""
    return [m for m in matches if m.deck == matches[-1].deck] if matches else []


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path, help="實機對局的資料夾；不給就找 runs/autoplay 和各工作區的 runs/autoplay。")
    parser.add_argument("--sim", nargs="+", type=Path, default=[], help="改讀模擬考試的報告。")
    parser.add_argument("--last", type=int, help="只看最近幾場打完的。")
    parser.add_argument("--every-mode", action="store_true", help="友誼賽和訓練營也算。")
    parser.add_argument("--tried", type=Path, default=ROOT / "configs" / "weakness_tried.json", help="每個弱點試過什麼。")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "weakness", help="輸出資料夾。")
    args = parser.parse_args(argv)
    cards, zh = events.load_cards(), names_zh()
    tried = json.loads(args.tried.read_text(encoding="utf-8"))["items"] if args.tried.is_file() else {}
    if args.sim:
        matches = []
        for path in args.sim:
            data = json.loads(path.read_text(encoding="utf-8"))
            # exam.py 的報告沒寫每次判斷隔多久，所以那邊的滿聖水量不到。
            found = [events.read_sim(row, f"{path.name}#{i}", cards, data.get("decision_ticks"), data.get("weights_sha256") or data.get("weights"))
                     for i, row in enumerate(events.sim_rows(data))]
            matches += [m for m in found if m]
    else:
        roots = args.roots or [ROOT / "runs" / "autoplay", *ROOT.glob(".claude/worktrees/*/runs/autoplay")]
        matches = []
        for folder in reversed(live_folders(roots, args.every_mode)):
            if args.last and len(matches) >= args.last:
                break
            if match := events.read_live(folder, cards):
                matches.insert(0, match)
    read = len(matches)
    matches = same_deck(matches)
    if not matches:
        print("沒有打完的對局可以算。")
        return 1
    report = build(matches, tried, zh) | {"other_deck_skipped": read - len(matches)}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "weaknesses" if report["source"] == "live" else "weaknesses-sim"
    (args.out / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out / f"{stem}.md").write_text(markdown(report, zh), encoding="utf-8")
    if read > len(matches):
        print(f"有 {read - len(matches)} 場是別副牌組，沒有算進來。")
    print(f"{report['matches']} 場，勝率 {_percent(report['win_rate'])}。最傷的幾項：")
    for row in [r for r in report["weaknesses"] if r.get("loses", 0) > 0][:5]:
        print(f"  {row['name']}：少贏 {_points(row['loses'])} 個百分點（{_points(row['loses_95'][0])} 到 {_points(row['loses_95'][1])}），{row['confidence']}")
    print(f"完整的表：{args.out / f'{stem}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
