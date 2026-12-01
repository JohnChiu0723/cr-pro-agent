"""從 RoyaleAPI 靜態資料更新 configs/cards.yaml。

網路失敗時用內建的 card_fallback.json。既有的對塔傷害、飛行時間、移速與攻擊距離會留著。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_PATH = ROOT / "src" / "cr_agent" / "state" / "card_fallback.json"
DEFAULT_URLS = (
    "https://royaleapi.github.io/cr-api-data/json/cards.json",
    "https://raw.githubusercontent.com/RoyaleAPI/cr-api-data/master/json/cards.json",
)

ALIASES = {
    "log": "the_log",
    "skellies": "skeletons",
    "ice_golem": "ice_golem",
    "hog": "hog_rider",
    "princess_tower": "tower_princess",
    "duchess": "dagger_duchess",
}

PRESERVE = (
    "crown_tower_damage",
    "instant",
    "travel_time_s",
    "move_speed",
    "attack_range",
    "hit_damage_l11",
    "hit_speed",
    "air",
    "evo_cycles",
    "counts_as_play",
    "area_damage_l11",
    "crown_tower_ratio",
)

SPAWN_COUNTS = {
    "skeletons": 3,
    "skeleton_army": 15,
    "goblin_gang": 6,
    "three_musketeers": 3,
    "minions": 3,
    "minion_horde": 6,
    "barbarians": 5,
    "bats": 5,
    "goblins": 4,
    "spear_goblins": 3,
    "archers": 2,
    "elite_barbarians": 2,
    "royal_recruits": 6,
    "royal_hogs": 4,
    "guards": 3,
    "wall_breakers": 2,
    "skeleton_dragons": 2,
    "zappies": 3,
    "rascals": 3,
}

ON_DEATH_ELIXIR = {
    "elixir_golem": 4.0,
    "elixir_golemite": 2.0,
    "elixir_blob": 1.0,
}

AIR = {
    "minions",
    "minion_horde",
    "balloon",
    "baby_dragon",
    "lava_hound",
    "inferno_dragon",
    "mega_minion",
    "flying_machine",
    "electro_dragon",
    "bats",
    "skeleton_dragons",
    "phoenix",
    "skeleton_barrel",
    "super_lava_hound",
}

# API 沒標進化、但遊戲裡有的卡。費用 >= 5 用 1 週期，其餘 2。既有 YAML 的數字優先。
EXTRA_EVO = {
    "ice_spirit",
    "archers",
    "mega_knight",
    "bomber",
    "wall_breakers",
    "tesla",
    "valkyrie",
    "wizard",
    "musketeer",
    "cannon",
    "zap",
    "battle_ram",
    "goblin_barrel",
    "goblin_cage",
    "goblin_drill",
    "goblin_giant",
    "hunter",
    "skeleton_barrel",
    "dart_goblin",
    "pekka",
    "electro_dragon",
    "witch",
    "baby_dragon",
    "furnace",
}

DOT_SPELLS = {"poison", "earthquake", "tornado", "graveyard"}

TOWER_TROOPS = {
    "tower_princess": "公主塔",
    "cannoneer": "砲手",
    "dagger_duchess": "女爵",
}

FIELD_ORDER = (
    "cost",
    "kind",
    "is_champion",
    "air",
    "evo_cycles",
    "spawn_count",
    "on_death_elixir",
    "counts_as_play",
    "crown_tower_damage",
    "instant",
    "travel_time_s",
    "hit_damage_l11",
    "hit_speed",
    "move_speed",
    "attack_range",
    "area_damage_l11",
    "crown_tower_ratio",
)


def fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=20) as handle:
        return json.loads(handle.read().decode("utf-8"))


def load_source(local_json: str | None) -> tuple[list, str]:
    if local_json:
        path = Path(local_json)
        return json.loads(path.read_text(encoding="utf-8")), str(path)
    errors: list[str] = []
    for url in DEFAULT_URLS:
        try:
            return fetch_json(url), url
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} ({exc})")
    if not FALLBACK_PATH.is_file():
        joined = "; ".join(errors)
        raise RuntimeError(f"抓不到卡表，也沒有離線備援。{joined}")
    payload = json.loads(FALLBACK_PATH.read_text(encoding="utf-8"))
    print("網路卡表抓取失敗，改用內建離線備援：")
    for line in errors:
        print(f"  {line}")
    return payload, str(FALLBACK_PATH)


def snake(key: str) -> str:
    return str(key).strip().lower().replace("-", "_").replace(" ", "_")


def normalize_record(raw: dict) -> dict:
    key = raw.get("key") or raw.get("name") or ""
    elixir = raw.get("elixir", raw.get("cost", 0))
    kind = str(raw.get("type") or raw.get("kind") or "Troop")
    rarity = str(raw.get("rarity") or "")
    evolved = raw.get("evolved")
    if evolved is None:
        evolved = bool(raw.get("evolved_spells_sc_key"))
    return {
        "key": snake(key),
        "elixir": int(elixir or 0),
        "type": kind,
        "rarity": rarity,
        "evolved": bool(evolved),
    }


def kind_of(type_name: str) -> str:
    lowered = type_name.strip().lower()
    if lowered in {"spell"}:
        return "spell"
    if lowered in {"building"}:
        return "building"
    if lowered in {"tower", "tower_troop"}:
        return "tower_troop"
    return "troop"


def load_existing(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("讀取既有卡表需要 PyYAML：py -3.12 -m pip install pyyaml") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    indexed: dict[str, dict] = {}
    for name, raw in (data.get("cards") or {}).items():
        canon = ALIASES.get(snake(name), snake(name))
        indexed[canon] = dict(raw)
    return indexed


def build_cards(records: list, existing: dict[str, dict]) -> dict[str, dict]:
    cards: dict[str, dict] = {}
    for raw in records:
        record = normalize_record(raw)
        name = record["key"]
        if not name:
            continue
        kind = kind_of(record["type"])
        stats: dict = {"cost": record["elixir"], "kind": kind}
        previous = existing.get(name) or {}
        for field in PRESERVE:
            if field in previous and previous[field] is not None:
                stats[field] = previous[field]
        if record["rarity"].lower() == "champion":
            stats["is_champion"] = True
        if name in AIR and "air" not in stats:
            stats["air"] = True
        if not stats.get("evo_cycles") and (record["evolved"] or name in EXTRA_EVO):
            stats["evo_cycles"] = 1 if int(stats["cost"]) >= 5 else 2
        if kind == "spell" and name in DOT_SPELLS and "instant" not in stats:
            stats["instant"] = False
        stats["spawn_count"] = int(SPAWN_COUNTS.get(name, stats.get("spawn_count", 1) or 1))
        if name in ON_DEATH_ELIXIR:
            stats["on_death_elixir"] = float(ON_DEATH_ELIXIR[name])
        else:
            stats["on_death_elixir"] = float(stats.get("on_death_elixir", 0.0) or 0.0)
        cards[name] = stats
    for name, label in TOWER_TROOPS.items():
        cards.setdefault(
            name,
            {
                "cost": 0,
                "kind": "tower_troop",
                "counts_as_play": False,
                "spawn_count": 1,
                "on_death_elixir": 0.0,
            },
        )
        cards[name]["_label"] = label
    cards.setdefault(
        "elixir_golemite",
        {
            "cost": 0,
            "kind": "troop",
            "counts_as_play": False,
            "spawn_count": 1,
            "on_death_elixir": 2.0,
        },
    )
    cards.setdefault(
        "elixir_blob",
        {
            "cost": 0,
            "kind": "troop",
            "counts_as_play": False,
            "spawn_count": 1,
            "on_death_elixir": 1.0,
        },
    )
    if "elixir_golem" in cards:
        cards["elixir_golem"]["on_death_elixir"] = 4.0
    return cards


def _format(key: str, value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if key == "on_death_elixir":
            return f"{value:.1f}"
        if value.is_integer():
            return str(int(value))
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _emit_card(name: str, stats: dict) -> list[str]:
    lines = [f"  {name}:"]
    for key in FIELD_ORDER:
        if key not in stats or stats[key] is None:
            continue
        if key == "is_champion" and not stats[key]:
            continue
        if key == "air" and not stats[key]:
            continue
        if key == "counts_as_play" and stats[key]:
            continue
        if key == "instant" and stats[key]:
            continue
        lines.append(f"    {key}: {_format(key, stats[key])}")
    return lines


def render_yaml(cards: dict[str, dict]) -> str:
    lines = [
        "# 費用、進化週期、對塔傷害。由 scripts/import_all_cards.py 產生，手調過的欄位會被保留。",
        "# crown_tower_damage 是 11 等打在公主塔／國王塔上的傷害。其他等級：round(值 * 1.1^(等級-11))。",
        "# instant: false 的毒傷不是瞬間傷害。travel_time_s 是法術飛行秒數。",
        "# move_speed 是格/秒，attack_range 是格。spawn_count 用來避免群體卡重複扣費。",
        "# on_death_elixir 是這張單位死掉後給對手的聖水。aliases 把簡稱收成正式卡名。",
        "aliases:",
    ]
    for key, value in ALIASES.items():
        lines.append(f"  {key}: {value}")
    lines.append("cards:")
    for name in sorted(cards):
        stats = {key: value for key, value in cards[name].items() if not key.startswith("_")}
        lines.extend(_emit_card(name, stats))
    lines.append("")
    return "\n".join(lines)


def import_cards(local_json: str | None, out_path: Path) -> dict:
    records, source = load_source(local_json)
    if isinstance(records, dict):
        records = records.get("cards") or records.get("items") or []
    existing = load_existing(out_path)
    cards = build_cards(records, existing)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_yaml(cards), encoding="utf-8")
    champions = [name for name, stats in cards.items() if stats.get("is_champion")]
    evos = [name for name, stats in cards.items() if stats.get("evo_cycles")]
    print(f"來源：{source}")
    print(f"卡牌數：{len(cards)}")
    print(f"英雄：{len(champions)}")
    print(f"進化：{len(evos)}")
    print(f"已寫入 {out_path}")
    return cards


def main() -> int:
    parser = argparse.ArgumentParser(description="匯入全卡庫並保留既有戰鬥欄位")
    parser.add_argument("--local-json", default=None, help="改讀本地 JSON，不打網路")
    parser.add_argument("--out", default="configs/cards.yaml")
    args = parser.parse_args()
    import_cards(args.local_json, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
