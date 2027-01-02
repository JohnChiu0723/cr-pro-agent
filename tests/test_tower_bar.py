import numpy as np
import pytest


def test_tower_bar_api_is_available():
    from cr_agent.perception import tower_bar

    assert callable(tower_bar.tower_bar_ratio)
    assert callable(tower_bar.TowerBarTracker)


_BARS = {
    "ally_left": (146, 223, 793, 796),
    "ally_right": (523, 600, 793, 796),
    "ally_king": (322, 428, 965, 968),
    "enemy_left": (145, 222, 195, 198),
    "enemy_right": (523, 600, 195, 198),
    "enemy_king": (322, 428, 46, 49),
}


@pytest.fixture
def reader():
    from cr_agent.perception.tower_bar import tower_bar_ratio

    return tower_bar_ratio


@pytest.fixture
def tracker():
    from cr_agent.perception.tower_bar import TowerBarTracker

    return TowerBarTracker()


def _blank():
    return np.full((1280, 720, 3), 30, dtype=np.uint8)


def _bar(image, name, filled, *, dx=0, dy=0, flash=False):
    x0, x1, y0, y1 = _BARS[name]
    ally = name.startswith("ally")
    fill = (245, 204, 230) if flash else (45, 101, 230) if ally else (231, 48, 88)
    slot = (95, 72, 58) if name.endswith("king") else (58, 62, 113) if ally else (100, 47, 55)
    if name.endswith("king"):
        # A gold frame of 21 rows. The reader looks at the half away from the health number.
        top = y0 + dy - (4 if ally else 10)
        image[top:top + 21, x0 + dx - 4:x1 + dx + 4] = (240, 200, 75)
        image[top + 3:top + 18, x0 + dx:x1 + dx] = slot
        image[top + 3:top + 18, x0 + dx:x0 + dx + filled] = fill
        return
    band = image[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    band[:] = slot
    band[:, :filled] = fill


@pytest.mark.parametrize("name", _BARS)
@pytest.mark.parametrize("state", ["full", "half", "low", "hidden_fill"])
def test_tower_ratios(reader, name, state):
    x0, x1, _, _ = _BARS[name]
    n = x1 - x0
    k = {"full": n, "half": n // 2, "low": 2, "hidden_fill": 0}[state]
    image = _blank()
    _bar(image, name, k)
    expected = 0.02 if k == 0 else (k + 3) / (n + 3)
    assert reader(image, name) == pytest.approx(expected)


@pytest.mark.parametrize("name", _BARS)
def test_white_flash_counts_as_fill(reader, name):
    image = _blank()
    _bar(image, name, 8, flash=True)
    x0, x1, _, _ = _BARS[name]
    assert reader(image, name) == pytest.approx(11 / (x1 - x0 + 3))


@pytest.mark.parametrize("dx,dy", [(0, -2), (0, 10), (0, -7), (6, 0), (-6, 6)])
def test_reads_shifted_band(reader, dx, dy):
    image = _blank()
    _bar(image, "ally_left", 77, dx=dx, dy=dy)
    if dx:
        # The seven-column occlusion is tolerable only at the correct
        # horizontal offset, where no out-of-slot columns are included.
        image[794 + dy:797 + dy, 179 + dx:186 + dx] = 30
    assert reader(image, "ally_left") == 1.0


def test_nominal_band_wins_before_any_shift(reader):
    image = _blank()
    _bar(image, "ally_left", 38)
    _bar(image, "ally_left", 77, dy=4)
    assert reader(image, "ally_left") == pytest.approx(41 / 80)


@pytest.mark.parametrize("dy", [-2, 2])
def test_outline_that_matches_empty_slot_does_not_hide_full_bar(reader, dy):
    image = _blank()
    x0, x1, y0, y1 = _BARS["ally_left"]
    image[y0:y1, x0:x1] = (58, 62, 113)
    _bar(image, "ally_left", 77, dy=dy)
    assert reader(image, "ally_left") == 1.0


def test_outline_and_unclassified_row_do_not_look_like_a_low_bar(reader):
    image = _blank()
    x0, x1, y0, _ = _BARS["ally_left"]
    image[y0 + 1:y0 + 3, x0:x1] = (58, 62, 113)
    _bar(image, "ally_left", 77, dy=3)
    assert reader(image, "ally_left") == 1.0


def test_inconsistent_rows_without_valid_shift_are_rejected(reader):
    image = _blank()
    _bar(image, "enemy_left", 38)
    x0, x1, y0, _ = _BARS["enemy_left"]
    image[y0, x0:x1] = (100, 47, 55)
    assert reader(image, "enemy_left") is None


@pytest.mark.parametrize("pattern", ["missing_columns", "alternating"])
def test_rejects_low_coverage_or_high_boundary_error(reader, pattern):
    image = _blank()
    x0, x1, y0, y1 = _BARS["ally_left"]
    _bar(image, "ally_left", 0)
    image[y0:y1, x0:x1:2] = (30, 30, 30) if pattern == "missing_columns" else (45, 101, 230)
    assert reader(image, "ally_left") is None


def test_unknown_image_returns_none_for_all_towers(reader, tracker):
    image = _blank()
    assert all(reader(image, name) is None for name in _BARS)
    assert tracker.update(0, image) == dict.fromkeys(_BARS)


def _track(tracker, samples, name="ally_left"):
    width = _BARS[name][1] - _BARS[name][0]
    for elapsed, filled in samples:
        image = _blank()
        if filled is not None:
            _bar(image, name, filled)
        value = tracker.update(elapsed, image)[name]
        expected = None if filled is None else (filled + 3) / (width + 3)
        yield value, expected


def test_large_increase_requires_three_consecutive_increases(tracker):
    frames = list(_track(tracker, enumerate([38, 60, 60, 38, 60, 60, 61])))
    low, high = frames[0][1], frames[-1][1]
    assert [value for value, _ in frames] == [low, low, low, low, low, low, high]


def test_small_increase_and_drop_are_accepted_immediately(tracker):
    frames = list(_track(tracker, enumerate([38, 40, 20])))
    assert all(value == expected for value, expected in frames)


def test_large_drop_requires_two_consecutive_drops(tracker):
    frames = list(_track(tracker, enumerate([77, 10, 77, 11, 10])))
    assert [value for value, _ in frames] == [1.0] * 4 + [frames[-1][1]]


def test_exact_half_drop_is_accepted_immediately(tracker):
    frames = list(_track(tracker, [(0, 41), (0.1, 1)]))
    assert [value for value, _ in frames] == [0.55, 0.05]


def test_missing_frame_breaks_confirmation_streaks(tracker):
    frames = list(_track(tracker, [(0, 20), (0.1, 75), (0.2, 75), (0.3, None),
                                   (0.4, 75), (0.5, 75), (0.6, 75), (0.7, 20),
                                   (0.8, None), (0.9, 20), (1.0, 20)]))
    low, high = frames[0][1], frames[6][1]
    assert [value for value, _ in frames] == [low] * 6 + [high] * 4 + [low]


def test_princess_holds_then_falls_and_requires_five_reads_to_revive(tracker):
    frames = list(_track(tracker, [(0, 50), (1.49, None), (2.99, None), (3, None),
                                   (3.1, 38), (4, 38), (5, None), (6, 38), (7, 38),
                                   (8, 38), (9, 38), (10, 38), (10.5, None)]))
    saved, recovered = frames[0][1], frames[-2][1]
    assert [value for value, _ in frames] == [saved] * 3 + [0.0] * 8 + [recovered] * 2


def test_valid_read_restarts_princess_absence_timer(tracker):
    frames = list(_track(tracker, [(0, 40), (2.9, None), (2.95, 39), (4, None),
                                   (5.9, None), (5.95, None)]))
    before, after = frames[0][1], frames[2][1]
    assert [value for value, _ in frames] == [before, before, after, after, after, 0.0]


@pytest.mark.parametrize("name", ["ally_king", "enemy_king"])
def test_king_retains_last_value_indefinitely(tracker, name):
    frames = list(_track(tracker, [(0, None), (1, 50), (3, None), (100, None)], name))
    saved = frames[1][1]
    assert [value for value, _ in frames] == [None, saved, saved, saved]


def test_wall_behind_a_waking_king_is_not_an_empty_bar(reader):
    # Match r3d 1: a brown wall gave our king 2% health until his bar appeared.
    image = _blank()
    image[950:990] = (104, 70, 57)
    assert reader(image, "ally_king") is None
    _bar(image, "ally_king", 0)
    assert reader(image, "ally_king") == 0.02


@pytest.mark.parametrize("dy", [-27, -13, 0, 4])
def test_enemy_king_bar_is_found_wherever_his_tower_puts_it(reader, dy):
    image = _blank()
    _bar(image, "enemy_king", 40, dy=dy)
    # The health number hides a part of the upper gold line.
    image[max(0, 25 + dy):42 + dy, 343:393] = (250, 205, 235)
    assert reader(image, "enemy_king") == pytest.approx(43 / 109)


def test_enemy_king_bar_is_read_while_a_card_is_held():
    """實機裁片：對手國王塔 1986、2295（拿著牌時整片變紅）、884、72 滴血，造型各不相同。"""
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import tower_bar_ratio

    strip = cv2.imread(str(Path(__file__).parent / "fixtures" / "enemy_king_bars.png"))[..., ::-1]
    seen = []
    for crop in np.split(strip, 4):
        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        image[:90, 315:435] = crop
        seen.append(tower_bar_ratio(image, "enemy_king"))
    assert seen == [pytest.approx(1986 / 3312, abs=0.02), pytest.approx(2295 / 3312, abs=0.02), pytest.approx(884 / 3528, abs=0.02), 0.02]


def test_time_reversal_and_explicit_reset_clear_state(tracker):
    frames = list(_track(tracker, [(10, 60), (11, None), (12, None), (13, None), (1, None), (1, 30)]))
    assert [value for value, _ in frames] == [frames[0][1]] * 3 + [0.0, None, frames[-1][1]]
    tracker.reset()
    assert tracker.update(2, _blank()) == dict.fromkeys(_BARS)


def test_towers_are_tracked_independently(tracker):
    image = _blank()
    _bar(image, "ally_left", 77)
    _bar(image, "enemy_right", 38)
    assert tracker.update(0, image)["ally_left"] == 1.0
    image = _blank()
    _bar(image, "enemy_right", 38)
    for elapsed in (1, 2, 3):
        values = tracker.update(elapsed, image)
    assert values == dict.fromkeys(_BARS) | {"ally_left": 0.0, "enemy_right": 41 / 80}


def test_digit_strokes_on_one_row_do_not_hide_the_bar(reader):
    # Match 5: the top of "564" covered three fill pixels on the lowest row.
    image = _blank()
    _bar(image, "ally_left", 26)
    x0, _, _, y1 = _BARS["ally_left"]
    image[y1 - 1, x0 + 18:x0 + 21] = (150, 190, 210)
    assert reader(image, "ally_left") == pytest.approx(29 / 80)


def test_pale_pink_hit_frame_counts_as_fill(reader):
    image = _blank()
    _bar(image, "enemy_left", 17)
    x0, _, y0, y1 = _BARS["enemy_left"]
    image[y0:y1, x0:x0 + 17] = (250, 180, 205)
    assert reader(image, "enemy_left") == pytest.approx(20 / 80)


def test_orange_placement_tint_on_bare_ground_is_not_a_bar(reader):
    # Match 14: a fallen tower "revived" to full health whenever a card was held.
    image = _blank()
    image[:, :] = (220, 122, 73)
    assert reader(image, "enemy_left") is None


def test_card_label_over_a_healthy_tower_does_not_fell_it(tracker):
    # Match 17: "Giant, level 3" covered the bar for almost two seconds.
    samples = [(0, 32), *((t / 10, None) for t in range(1, 20)), (2.0, 26)]
    assert all(value > 0 for value, _ in _track(tracker, samples))


def test_nearly_dead_tower_falls_sooner_but_not_on_one_slow_frame(tracker):
    frames = list(_track(tracker, [(0, 5), (2, None), (2.1, None), (2.2, None)]))
    assert [value for value, _ in frames] == [frames[0][1]] * 3 + [0.0]


def test_seasonal_tower_bar_sits_higher_and_its_outline_is_not_an_empty_bar():
    # 實機裁片：冰雪外觀、滿血 1750 的對手左塔，血條比一般高約 7 像素。
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import tower_bar_ratio

    crop = cv2.imread(str(Path(__file__).parent / "fixtures" / "snow_tower_bar.png"))
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[180:215, 130:240] = crop[..., ::-1]
    assert tower_bar_ratio(image, "enemy_left") == 1.0


def test_tall_enemy_tower_skin_is_read_once_three_frames_agree():
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import TowerBarTracker

    crop = cv2.imread(str(Path(__file__).parent / "fixtures" / "enemy_tall_tower_bars.png"))[..., ::-1]
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[140:215, 120:620] = crop
    tracker = TowerBarTracker()
    seen = [tracker.update(i * 0.3, image) for i in range(4)]
    assert [frame["enemy_left"] for frame in seen[:2]] == [None, None]
    for name in ("enemy_left", "enemy_right"):
        assert seen[2][name] == seen[3][name] and seen[3][name] > 0.95
    # The bar goes away with the tower, not up or down to another place.
    gone = [tracker.update(1.2 + i * 0.3, np.zeros_like(image)) for i in range(12)]
    assert gone[-1]["enemy_left"] == 0.0


def test_shadow_under_a_taller_bar_is_not_an_empty_tower():
    # 實機裁片：血條高約 14 像素，原本的位置只剩陰影。以前整場停在 2%。
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import TowerBarTracker, tower_bar_ratio

    crop = cv2.imread(str(Path(__file__).parent / "fixtures" / "enemy_mid_tower_bars.png"))[..., ::-1]
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[140:215, 120:620] = crop
    assert tower_bar_ratio(image, "enemy_left") == tower_bar_ratio(image, "enemy_right") == 0.02
    tracker = TowerBarTracker()
    seen = [tracker.update(i * 0.25, image) for i in range(4)]
    assert seen[0]["enemy_left"] is None
    assert seen[-1]["enemy_left"] > 0.95 and seen[-1]["enemy_right"] > 0.95


def test_helmet_tower_bar_is_found_and_a_speech_bubble_is_not_a_bar():
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import TowerBarTracker

    crops = cv2.imread(str(Path(__file__).parent / "fixtures" / "helmet_tower_bars.png"))[..., ::-1]
    plain, bubble = np.zeros((2, 1280, 720, 3), dtype=np.uint8)
    plain[125:215, 120:620], bubble[125:215, 120:620] = crops[:90], crops[90:]
    tracker = TowerBarTracker()
    seen = [tracker.update(i * 0.3, bubble) for i in range(6)]
    assert seen[-1]["enemy_left"] is None and seen[-1]["enemy_right"] == 1.0
    seen = [tracker.update(1.8 + i * 0.3, plain) for i in range(6)]
    assert 0.8 < seen[-1]["enemy_left"] < 0.95 and 0.75 < seen[-1]["enemy_right"] < 0.85


def test_health_number_of_a_nearly_dead_tower_is_not_a_short_bar():
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import _BARS, tower_bar_ratio

    # Two towers with about 30 health left, then two short bars that are white from a hit.
    crops = cv2.imread(str(Path(__file__).parent / "fixtures" / "nearly_dead_tower_bars.png"))[..., ::-1]
    seen = []
    for name, crop in zip(("ally_left", "enemy_left", "enemy_left", "enemy_left"), np.split(crops, 4)):
        x0, x1, y0, y1 = _BARS[name]
        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        image[y0 - 15:y1 + 15, x0 - 15:x1 + 15] = crop
        seen.append(tower_bar_ratio(image, name))
    assert seen[:2] == [0.02, 0.02]
    assert all(0.15 < ratio < 0.5 for ratio in seen[2:])


@pytest.mark.parametrize("pair", [0, 1], ids=["picture", "text"])
def test_emote_over_a_healthy_tower_is_not_an_empty_bar(pair):
    # 實機裁片：對手的表情泡泡蓋住血條，黑邊以前讀成 2%。上兩張是圖案，下兩張是文字。
    from pathlib import Path

    import cv2

    from cr_agent.perception.tower_bar import TowerBarTracker

    crops = cv2.imread(str(Path(__file__).parent / "fixtures" / "emote_over_tower_bar.png"))[..., ::-1]
    plain, bubble = np.zeros((2, 1280, 720, 3), dtype=np.uint8)
    plain[130:215, 120:245], bubble[130:215, 120:245] = np.split(crops, 4)[2 * pair:2 * pair + 2]
    tracker = TowerBarTracker()
    images = [plain] * 6 + [bubble] * 10 + [plain] * 6
    seen = [tracker.update(i * 0.25, image)["enemy_left"] for i, image in enumerate(images)][4:]
    assert min(seen) == max(seen) > 0.6


def test_tower_that_stays_empty_is_believed_and_one_that_goes_down_is_not_late(tracker):
    steps = [i * 0.25 for i in range(40)]
    full = 43 / 80
    seen = [value for value, _ in _track(tracker, [(t, 40 if t < 1 else 0) for t in steps])]
    assert seen[steps.index(3.75)] == full and seen[steps.index(4.0)] == 0.02
    tracker.reset()
    seen = [value for value, _ in _track(tracker, [(t, 40 if t < 1 else 0 if t < 2 else None) for t in steps])]
    assert seen[steps.index(3.5)] == full and seen[steps.index(3.75)] == 0.0


def test_bubble_that_fades_out_does_not_fell_the_tower(tracker):
    samples = [(0, 40)] + [(i * 0.25, 0) for i in range(1, 12)] + [(2.75 + i * 0.25, None) for i in range(1, 4)] + [(3.75, 40)]
    values = [value for value, _ in _track(tracker, samples)]
    assert values == [43 / 80] * len(values)


def test_two_short_bubbles_over_a_king_do_not_add_up(tracker):
    state = type(tracker._towers["ally_king"])(value=0.9, last_seen=0.0)
    readings = [(1, 0.02), (1.25, None), (1.5, None), (1.75, None), (5, 0.02), (5.25, 0.9)]
    assert [state.update(t, value, king=True) for t, value in readings] == [0.9] * 6
