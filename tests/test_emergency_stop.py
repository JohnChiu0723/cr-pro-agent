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


def _watch(points):
    log = []
    watch = input_driver.CornerWatch(log.append)
    for now, point in points:
        watch.feed(point, now)
    return watch.held, log


def test_cursor_jumping_to_the_corner_is_not_a_stop_but_is_logged():
    held, log = _watch([(0.0, (900, 600)), (30.0, (0, 0)), (31.0, (0, 0))])
    assert not held
    assert len(log) == 1 and "(900, 600)" in log[0]


def test_moving_the_mouse_into_the_corner_stops_until_it_leaves():
    path = [(0.0, (900, 600)), (30.0, (600, 400)), (30.01, (200, 90)), (30.02, (0, 0))]
    assert _watch(path)[0]
    assert not _watch([*path, (31.0, (40, 40))])[0]


def test_a_jump_does_not_block_a_later_real_stop():
    held, _ = _watch([(0.0, (900, 600)), (5.0, (0, 0)), (9.0, (60, 50)), (9.01, (30, 20)), (9.02, (0, 0))])
    assert held


def test_emergency_stop_is_off_unless_asked_for(monkeypatch):
    monkeypatch.setattr(input_driver, "_emergency_stop", lambda: True)
    monkeypatch.delenv("CR_EMERGENCY_STOP", raising=False)
    assert input_driver.emergency_stop_requested() is False
    monkeypatch.setenv("CR_EMERGENCY_STOP", "1")
    assert input_driver.emergency_stop_requested() is True
