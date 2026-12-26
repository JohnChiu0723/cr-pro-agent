"""Append cards released after the catalog was generated, with stats from the locally built game tables.

Usage: py -3.12 scripts/add_new_cards.py [tables folder]. Existing entries are never changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "configs" / "cards.yaml"
TABLES = ROOT / "external" / "crforge-cache" / "tables" / "17.456.261213"
# our card name -> (game table row, is champion)
NEW = {
    "berserker": ("Berserker", False),
    "boss_bandit": ("BossBandit", True),
    "goblin_curse": ("GoblinCurse", False),
    "goblin_demolisher": ("GoblinDemolisher", False),
    "goblin_machine": ("GoblinMachine", False),
    "goblinstein": ("Goblinstein", True),
    "little_prince": ("LittlePrince", True),
    "ronin": ("Ronin", False),
    "rune_giant": ("GiantBuffer", False),
    "spirit_empress": ("MergeMaiden", False),
    "suspicious_bush": ("SuspiciousBush", False),
    "vines": ("Vines", False),
    "void": ("DarkMagic", False),
}


def rows(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data.get("rows", data)
    return {name: row.get("columns", row) for name, row in data.items() if isinstance(row, dict)}


def main() -> None:
    tables = Path(sys.argv[1]) if len(sys.argv) > 1 else TABLES
    spells = {}
    for path in tables.glob("spells_*.json"):
        spells.update({name: (path.stem, row) for name, row in rows(path).items()})
    characters = rows(tables / "characters.json")
    text = CARDS.read_text(encoding="utf-8")
    added = []
    for card, (row_name, champion) in NEW.items():
        if f"\n  {card}:\n" in text:
            continue
        kind, spell = spells[row_name]
        unit = characters.get(spell.get("SummonCharacter") or "", {})
        spirit = card == "spirit_empress"  # cast as a spell row, plays as a troop
        entry = [f"  {card}:", f"    cost: {int(spell['ManaCost'])}",
                 f"    kind: {'troop' if spirit or kind == 'spells_characters' else 'spell'}"]
        if unit.get("FlyingHeight"):
            entry.append("    air: true")
        if champion:
            entry.append("    is_champion: true")
        entry += [f"    spawn_count: {int(spell.get('SummonNumber') or 1)}", "    on_death_elixir: 0.0"]
        if unit.get("HitSpeed"):
            entry.append(f"    hit_speed: {unit['HitSpeed'] / 1000:g}")
        if unit.get("Speed"):
            entry.append(f"    move_speed: {unit['Speed'] / 60:g}")
        if unit.get("Range"):
            entry.append(f"    attack_range: {unit['Range'] / 1000:g}")
        added.append("\n".join(entry))
    if added:
        newline = "" if text.endswith("\n") else "\n"
        CARDS.write_text(text + newline + "\n".join(added) + "\n", encoding="utf-8")
    print("\n".join(added) or "nothing to add")


if __name__ == "__main__":
    main()
