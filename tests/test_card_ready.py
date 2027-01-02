from pathlib import Path

import cv2

from cr_agent.perception.hud_reader import is_ready


def test_pale_card_art_is_ready_until_the_game_greys_it_out():
    # 骷髏兵的卡面本來就灰白，曾被當成聖水不足，永遠不會出。
    lit = cv2.cvtColor(cv2.imread(str(Path(__file__).parent / "fixtures" / "skeletons_lit.png")), cv2.COLOR_BGR2RGB)
    greyed = cv2.cvtColor(cv2.cvtColor(lit, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    assert is_ready(lit)
    assert not is_ready(greyed)
