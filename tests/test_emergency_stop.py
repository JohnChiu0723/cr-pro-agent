from cr_agent.exec import input_driver
from cr_agent.exec.input_driver import EmergencyStop


def _stop(samples):
    now = [0.0]
    signals = iter(samples)
    stop = EmergencyStop(lambda: next(signals), clock=lambda: now[0])
    results = []
    for _ in samples:
        results.append(stop())
        now[0] += 0.5
    return results


def test_a_brief_touch_is_ignored_but_holding_stops():
    assert _stop(["F12", None, "F12", None]) == [False] * 4
    assert _stop([None, "F12", "F12", "F12"]) == [False, False, False, True]


def test_real_signal_can_be_read():
    assert input_driver._stop_signal() in (None, "F12", "游標停在主螢幕左上角")
