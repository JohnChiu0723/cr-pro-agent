"""把實機弱點分成兩份：程式的問題（看錯、按錯、太慢）給實機這邊修，打不好的給訓練那邊。不碰遊戲、不用顯示卡。

    py -3.12 scripts/weakness_handoff.py <實機資料夾> --out runs/weakness/live --to <主資料夾>/runs/live_loop

只算現用版模型打的場次，換版後從頭累積。輸出：
- weaknesses.json／.md：完整的弱點表（和 find_weaknesses.py 一樣）
- training.json：打不好的項目，加上可以在模擬擺出來的局面
- program.json：程式的問題，alarm 列出比平常多、要去查的

「有關」不等於「造成」：訓練之前要先在模擬重現，確定有更好的打法。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__:
    from . import find_weaknesses as weak
    from . import weakness_events as events
    from .analyze_live_match import _rows
    from .live_trial import Trial, main_folder, write_json
else:
    import find_weaknesses as weak
    import weakness_events as events
    from analyze_live_match import _rows
    from live_trial import Trial, main_folder, write_json

PROGRAM_CAUSES = ("unseen", "tap_failed", "slow")
PLAY_CAUSES = ("held_badly", "no_answer", "no_elixir")
LOST_MIN = .15      # 掉不到這麼多塔血的不收，讀數誤差占比太大
LOOK_BACK_S = 10.0  # 從掉血往回找這一波敵人第一次被看到的時候
MIN_LEAD_S = 1.0    # 看到到掉血不到這麼久，模擬裡沒有時間做不同的事
SAME_WAVE_S = 6.0   # 同一座塔在這段時間內的連續掉血算同一波
MAX_SITUATIONS = 400
RECENT = 20         # 程式的問題看最近這麼多場
ALARM_MATCHES = 4   # 其中這麼多場出現同一種問題就要查


def battle_frames(folder: Path) -> list[dict]:
    return [r for r in _rows(folder / "decision.jsonl") if r.get("screen") == "battle" and len(r.get("hand") or ()) == 4]


def waves(drops: list[dict]) -> list[dict]:
    """同一座塔連續掉血合成一波，原因用第一次掉血的。"""
    found = []
    for drop in drops:
        last = next((w for w in reversed(found) if w["tower"] == drop["tower"]), None)
        if last is not None and drop["t"] - last["end"] <= SAME_WAVE_S:
            last["lost"], last["end"] = last["lost"] + drop["drop"], drop["t"]
        else:
            found.append({"t": drop["t"], "end": drop["t"], "tower": drop["tower"], "lost": drop["drop"],
                          "near": drop["near"], "cause": drop["cause"]})
    return found


def situations(match: events.Match) -> list[dict]:
    """打不好的局面：那一波敵人第一次被看到時的場面，和後來真的發生的事。"""
    picked = [w for w in waves(match.facts["own_drops"]) if w["cause"] in PLAY_CAUSES and w["lost"] >= LOST_MIN]
    if not picked:
        return []
    frames, found = battle_frames(Path(match.name)), []
    plays, opponent = events._plays(frames), events._opponent_plays(frames)
    for wave in picked:
        enemies = set(wave["near"])
        frame = next((f for f in frames if wave["t"] - LOOK_BACK_S <= f["elapsed_s"] <= wave["t"] - MIN_LEAD_S
                      and any(u["side"] == "enemy" and u["name"] in enemies for u in f["units"])), None)
        if frame is None:
            continue
        start, upcoming = frame["elapsed_s"], frame.get("next_card")
        defence = [p for p in plays if start <= p["t"] <= wave["t"]]
        found.append({
            "kind": wave["cause"], "match": Path(match.name).parent.name, "won": match.won, "t": start, "hit_at": wave["t"],
            "tower": wave["tower"], "lost": round(wave["lost"], 3), "own_elixir": frame["own_elixir"],
            "opponent_elixir": frame.get("opponent_elixir"), "hand": [c["name"] for c in frame["hand"]],
            "next": upcoming.get("name") if isinstance(upcoming, dict) else upcoming,
            "units": [{k: u.get(k) for k in ("name", "side", "x", "y", "hp_ratio", "evolved")} for u in frame["units"]],
            "towers": frame["towers"], "enemies": sorted(enemies),
            "opponent_cards": sorted({name for when, name in opponent if start - LOOK_BACK_S <= when <= wave["t"]}),
            "defence": [{"card": p["card"], "after_s": round(p["t"] - start, 2), "target": p["target"]} for p in defence],
        })
    return found


def program_report(matches: list[events.Match], zh: dict[str, str]) -> dict:
    """程式的問題。場次按時間排，最近 RECENT 場拿來決定要不要查。"""
    recent, items = matches[-RECENT:], []
    for key in (k for k, item in weak.ITEMS.items() if item[2] == "程式"):
        def count(group):
            measured = [m.seen[key].exposed for m in group if key in m.seen and m.seen[key].exposed is not None]
            return sum(measured), len(measured)

        (hit, measured), (hit_recent, measured_recent) = count(matches), count(recent)
        items.append({"id": key, "name": weak.describe(key, zh)[1], "matches_with": hit, "matches_measured": measured,
                      "recent_with": hit_recent, "recent_measured": measured_recent, "alarm": hit_recent >= ALARM_MATCHES,
                      "examples": [Path(m.name).parent.name for m in recent if key in m.seen and m.seen[key].exposed]})
    return {"items": items, "alarm": [i["id"] for i in items if i["alarm"]]}


def split(matches: list[events.Match], report: dict, zh: dict[str, str]) -> tuple[dict, dict]:
    head = {k: report[k] for k in ("made_at", "matches", "wins", "win_rate", "win_rate_95", "deck", "models", "smallest_visible_gap")}
    found = [s for m in matches for s in situations(m)][-MAX_SITUATIONS:]
    causes = {k: {"who": weak.CAUSES[k][0], "what": weak.CAUSES[k][1], "share": v["share"]}
              for k, v in report["details"]["tower_lost_by_cause"].items()}
    training = head | {"weaknesses": [r for r in report["weaknesses"] if r["fix"] == "訓練"], "causes": causes, "situations": found}
    program = head | program_report(matches, zh) | {"causes": {k: v for k, v in causes.items() if k in PROGRAM_CAUSES}}
    return training, program


def collect(roots: list[Path], last: int, model: str | None) -> list[events.Match]:
    """現用版最近打完的幾場，舊的在前。"""
    cards, matches = events.load_cards(), []
    for folder in reversed(weak.live_folders(roots, False)):
        if len(matches) >= last:
            break
        match = events.read_live(folder, cards)
        if match and (model is None or match.model == model):
            matches.insert(0, match)
    return weak.same_deck(matches)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--last", type=int, default=120)
    parser.add_argument("--out", type=Path, default=weak.ROOT / "runs" / "weakness" / "live")
    parser.add_argument("--to", type=Path, default=main_folder() / "runs" / "live_loop")
    parser.add_argument("--tried", type=Path, default=weak.ROOT / "configs" / "weakness_tried.json")
    args = parser.parse_args(argv)
    zh, model = weak.names_zh(), Trial(main_folder()).current()["sha256"]
    matches = collect(args.roots, args.last, model)
    if not matches:
        print(f"現用版 {model} 還沒有打完的對局。")
        return 1
    tried = json.loads(args.tried.read_text(encoding="utf-8"))["items"] if args.tried.is_file() else {}
    report = weak.build(matches, tried, zh) | {"other_deck_skipped": 0}
    write_json(args.out / "weaknesses.json", report)
    (args.out / "weaknesses.md").write_text(weak.markdown(report, zh), encoding="utf-8")
    training, program = split(matches, report, zh)
    write_json(args.to / "training.json", training)
    write_json(args.to / "program.json", program)
    print(f"{datetime.now():%m-%d %H:%M} {report['matches']} 場；打不好 {len(training['weaknesses'])} 項、局面 {len(training['situations'])} 個；"
          f"程式要查：{'、'.join(program['alarm']) or '沒有'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
