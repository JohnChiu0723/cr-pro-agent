"""手牌讀不到的檢查：真的有毛病的那場要抓到，正常場和 AI 自己不出牌都不能誤報。"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_hand_reading as check  # noqa: E402


def match(name):
    data = json.loads((ROOT / "tests" / "data" / "hand_reading_20261226.json").read_text(encoding="utf-8"))[name]
    deck, looks = data["deck"], []
    for item in data["looks"].split():
        at, state = item.split(":")
        names = [None if c == "." else "other" if c == "?" else deck[int(c)] for c in state[:5]]
        looks.append(check.Look(int(at) / 100, tuple(names[:4]), names[4], float(state[6:]), None if state[5] == "-" else int(state[5])))
    return looks, deck


@pytest.fixture(autouse=True)
def costs():
    check.COST.update(check._costs())


def test_the_match_of_december_26_is_caught():
    """野豬在手上約 200 秒，幾乎都沒讀到，但仍出過一次。"""
    report = check.analyse(*match("hog_lost"))
    assert report.agreement > .99 and report.seconds > check.MIN_MATCH_S
    assert set(check.unread_cards(report)) == {"hog_rider"}
    assert report.cards["hog_rider"].unread_s / report.cards["hog_rider"].held_s > .9


def test_the_worst_normal_match_passes():
    report = check.analyse(*match("normal"))
    assert report.agreement > .99 and not check.unread_cards(report)


def test_a_card_that_is_held_but_never_played_is_fine():
    deck = match("normal")[1]
    looks = [check.Look(i / 4, tuple(deck[:4]), deck[4], 5., None) for i in range(800)]
    report = check.analyse(looks, deck)
    assert not check.unread_cards(report) and report.cards[deck[0]].plays == 0


def test_a_rejected_play_does_not_shift_the_order():
    looks, deck = match("normal")
    at = next(i for i, look in enumerate(looks) if look.t > 60 and look.played is None and None not in look.names
              and all(other.played is None and None not in other.names for other in looks[i:i + 25]))
    looks[at] = replace(looks[at], played=0)
    assert check.analyse(looks, deck).agreement > .99


@pytest.mark.parametrize("seconds, stops", [(5, False), (90, True)])
def test_a_short_empty_screen_at_the_end_does_not_count_but_a_long_one_does(seconds, stops):
    looks, deck = match("normal")
    before = check.analyse(looks, deck)
    end = [check.Look(looks[-1].t + i / 4, (None,) * 4, None, 0., None) for i in range(1, 4 * seconds)]
    after = check.analyse(looks + end, deck)
    assert bool(check.unread_cards(after)) is stops
    if not stops:
        assert after.cards == before.cards
