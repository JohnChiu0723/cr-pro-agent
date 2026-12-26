import numpy as np
import pytest

from cr_agent.perception.live_warnings import LiveWarnings


NON_BATTLE_MESSAGE = "目前沒有偵測到對戰畫面，請進入訓練營或好友對戰"


@pytest.fixture
def almost_uniform():
    image = np.empty((8, 8, 3), dtype=np.uint8)
    image[:] = (20, 100, 200)
    image[::2] += 2  # standard deviation 1 in each channel
    return image


def test_blank_warning_combines_nearly_uniform_and_rejected_black(capsys, almost_uniform):
    warnings = LiveWarnings()

    warnings.observe_capture(0, almost_uniform)
    warnings.observe_capture(1, rejected_black=True)
    warnings.observe_capture(2.99, almost_uniform)
    assert capsys.readouterr().out == ""

    warnings.observe_capture(3, rejected_black=True)
    warnings.observe_capture(4, almost_uniform)
    warnings.observe_capture(5, rejected_black=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert "擷取" in lines[0]


@pytest.mark.parametrize("recovery", ["no_image", "one_channel_has_detail"])
def test_blank_warning_rearms_on_recovery(capsys, almost_uniform, recovery):
    warnings = LiveWarnings()
    warnings.observe_capture(0, rejected_black=True)
    warnings.observe_capture(3, rejected_black=True)
    original_warning = capsys.readouterr().out
    assert original_warning

    if recovery == "no_image":
        warnings.observe_capture(4)
    else:
        image = almost_uniform.copy()
        image[::2, :, 0] += 2  # standard deviation exactly 2 in one channel
        warnings.observe_capture(4, image)
    warnings.observe_capture(8, almost_uniform)
    warnings.observe_capture(10.99, almost_uniform)
    assert capsys.readouterr().out == ""

    warnings.observe_capture(11, almost_uniform)
    assert capsys.readouterr().out == original_warning


@pytest.mark.parametrize("recovery", [None, "battle"])
def test_non_battle_warning_requires_continuous_streak_and_rearms(capsys, recovery):
    warnings = LiveWarnings()
    warnings.observe_screen(0, "non_battle")
    warnings.observe_screen(19.99, "non_battle")
    assert capsys.readouterr().out == ""

    warnings.observe_screen(20, "non_battle")
    warnings.observe_screen(21, "non_battle")
    assert capsys.readouterr().out.splitlines() == [NON_BATTLE_MESSAGE]

    warnings.observe_screen(22, recovery)
    warnings.observe_screen(50, "non_battle")
    warnings.observe_screen(69.99, "non_battle")
    assert capsys.readouterr().out == ""

    warnings.observe_screen(70, "non_battle")
    assert capsys.readouterr().out.splitlines() == [NON_BATTLE_MESSAGE]
