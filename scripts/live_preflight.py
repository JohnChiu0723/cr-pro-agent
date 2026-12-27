"""開打前核對：這次實機的設定，和這個模型練的時候一不一樣。

模型旁邊的 live-check.json 是它開練前留下的核對表。設定不一樣又沒寫理由就不開打，理由寫進紀錄資料夾。
只檢查設定，不管 AI 出什麼牌。遊戲裡實際帶的 8 張牌這裡看不到，要另外讀卡牌頁。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

MEASURED = Path(__file__).resolve().parents[1] / "training" / "crforge_rl" / "live_measured.json"
NAMES = {"spells and units in view": "看得到飛行法術和全部單位", "tower levels in view": "看得到塔的等級", "deck": "牌組"}


def rows(weights: Path, *, full_view: bool, deck: str | None, reasons=()) -> list[dict]:
    """每一項：模型練的時候、這次實機、理由。"""
    weights = Path(weights)
    path = weights.with_name("live-check.json")
    if not path.is_file():
        raise ValueError(f"{weights} 旁邊沒有 live-check.json，不知道它是怎麼練的")
    sheet = json.loads(path.read_text(encoding="utf-8"))
    trained = {row["item"]: row["this_run"] for row in sheet["items"]}
    measured = json.loads(MEASURED.read_text(encoding="utf-8"))["decks"].get(sheet["deck"], {})
    playing = None if deck is None else sorted(name.strip() for name in deck.split(","))
    pairs = {
        "spells and units in view": (trained["spells and units in view"], full_view),
        # 塔的等級只有旁邊放了 view.json 的模型才會看到。
        "tower levels in view": (trained["tower levels in view"], weights.with_name("view.json").is_file()),
        "deck": (sorted(measured["cards"]) if "cards" in measured else None, playing),
    }
    given = {}
    for text in reasons:
        item, _, reason = text.partition("=")
        if item not in pairs or not reason.strip():
            raise ValueError(f"--differs 要寫成 項目=理由，項目是：{'、'.join(pairs)}")
        given[item] = reason.strip()
    return [{"item": item, "trained": want, "live": now, "same": want == now, "reason": None if want == now else given.get(item)}
            for item, (want, now) in pairs.items()]


def problem(weights: Path, out: Path, **settings) -> str | None:
    """不能開打的原因；可以開打就把表存進 out，回 None。"""
    try:
        table = rows(weights, **settings)
    except (ValueError, KeyError) as exc:
        return str(exc)
    missing = [row for row in table if not row["same"] and not row["reason"]]
    if missing:
        return "；".join(f"{NAMES[row['item']]}：練的時候是 {row['trained']}，這次是 {row['live']}" for row in missing)
    out.mkdir(parents=True, exist_ok=True)
    (out / "live-check.json").write_text(json.dumps(
        {"kind": "live", "weights": str(weights), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "items": table},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return None
