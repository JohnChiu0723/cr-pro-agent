"""Before training or an exam starts: does the simulation match what was measured in live matches?

``live_measured.json`` keeps the live numbers with their date and source, and the simulator settings that stand for them.
Every item that differs needs a written reason (``--differs "ITEM=REASON"``), or nothing starts. The table is
kept next to the run's results. It never says which card to play.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from . import duel
from .decks import FOCUS_DECKS, LIVE_CARDS_DATE
from .vision_noise import NoiseConfig

MEASURED = Path(__file__).with_name("live_measured.json")


def add_argument(parser) -> None:
    parser.add_argument("--differs", action="append", default=[], metavar="ITEM=REASON",
                        help="why this run may differ from the live matches in one item of live_measured.json")


def settings_of(*, noise, conditions, full_view, see_levels, focus, at_our_levels, guest=None) -> dict:
    """This run's value for each item.

    ``noise`` is False, True or "measured", as in --live-noise, or "default" for training with only --vision-noise.
    ``at_our_levels`` is the share of the battles played at the account's levels.
    """
    config = {"measured": NoiseConfig.measured, "default": NoiseConfig, True: NoiseConfig.live, False: NoiseConfig.disabled}[noise]()
    config = vars(config)
    names = {"missed units": ("unit_miss_prob", "burst_start_prob", "burst_max_frames", "unit_lost_prob"),
             "wrong names": ("unit_mistaken_prob", "unit_label_error_prob"),
             "units that are not there": ("unit_invented_prob",),
             "position error": ("position_std_tiles", "position_offset_std_tiles"),
             "own cards unread": ("hand_slot_missing_prob",)}
    deck = FOCUS_DECKS[focus]
    return {"recognition errors on": bool(noise)} | {
        item: {field: config[field] for field in fields} for item, fields in names.items()} | {
        "play delay": list(conditions.delay_mix) if conditions.live_delay else None,
        "level lead of the opponent": {"live_levels": conditions.live_levels,
                                       "gaps": deck.gaps and {str(gap): weight for gap, weight in deck.gaps.items()}},
        "battles at our levels": at_our_levels * conditions.live_levels,
        "opponents' cards": {"counted": LIVE_CARDS_DATE, "share": conditions.live_decks},
        "spells and units in view": bool(full_view),
        "tower levels in view": bool(see_levels),
        "cells a cannon needs": _cannon_cells(),
        "looks per second": 20 / duel.DECISION_TICKS,
        "card levels": {"levels": list(deck.levels), "tower": deck.tower, "king": deck.king},
        "evolutions and hero": {"evolutions": list(deck.evolutions), "hero": deck.hero},
    } | ({"guest opponent": {"policy": guest[0], "share": guest[1]}} if guest else {})


def _cannon_cells() -> int:
    """9 when a cannon may only stand where all of its 3 by 3 cells are free."""
    from cr_agent.policy.firstlight_adapter import _physical_mask_for

    cells = _physical_mask_for(card_name="cannon", card_kind="building", ready=True, state=None, destroyed=frozenset())
    # The outermost columns are open to a building that needs one cell and closed to one that needs three.
    return 1 if cells[8][0] or cells[8][17] else 9


def compare(run: dict, focus: str, reasons=()) -> list[dict] | None:
    """One row per item, or None for a deck without live measurements."""
    measured = json.loads(MEASURED.read_text(encoding="utf-8"))
    deck = measured["decks"].get(focus)
    if deck is None:
        return None
    items = measured["items"] | {"card levels": {
        "want": {key: deck[key] for key in ("levels", "tower", "king")}, "live": deck["source"], "date": deck["date"]},
        "evolutions and hero": {"want": {"evolutions": deck.get("evolutions", []), "hero": deck.get("hero")},
                                "live": deck["source"], "date": deck["date"]}}
    if guest := run.get("guest opponent"):
        items["guest opponent"] = {"want": None, "live": "no fixed guest policy", "date": None,
                                   "standing": [{"value": guest, "reason": "training: practise against a fixed policy on its own deck"}]}
    given = {}
    for text in reasons:
        item, _, reason = text.partition("=")
        if item not in items or not reason.strip():
            raise ValueError(f"--differs needs ITEM=REASON with one of: {', '.join(items)}")
        given[item] = reason.strip()
    rows = []
    for item, entry in items.items():
        same = run[item] == entry["want"]
        standing = next((one["reason"] for one in entry.get("standing", ()) if one["value"] == run[item]), None)
        reason = None if same else given.get(item) or standing
        rows.append({"item": item, "live": entry["live"], "date": entry["date"], "wanted": entry["want"], "this_run": run[item],
                     "same": same, "reason": reason})
    return rows


def require(kind: str, focus: str, run: dict, reasons, out: Path) -> None:
    """Write the table to ``out`` and stop the program when a difference has no reason."""
    rows = compare(run, focus, reasons)
    if rows is None:
        print(f"[check] no live measurements for the deck {focus!r}; nothing compared", flush=True)
        return
    missing = [row for row in rows if not row["same"] and not row["reason"]]
    for row in rows:
        if not row["same"]:
            print(f"[check] {row['item']}: live {row['wanted']} | this {kind} {row['this_run']} | "
                  f"{row['reason'] or 'NO REASON GIVEN'}", flush=True)
    if missing:
        raise SystemExit(f"[check] {kind} not started: {len(missing)} item(s) differ from the live matches without a reason. "
                         "Fix the setting or give --differs \"ITEM=REASON\".")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"kind": kind, "deck": focus, "time": time.strftime("%F %T"), "items": rows}, indent=1), encoding="utf-8")
    print(f"[check] {sum(row['same'] for row in rows)} of {len(rows)} items as in live matches, the others have a reason: {out}",
          flush=True)
