"""弱點分成程式問題和打不好兩份，打不好的附上模擬擺得出來的局面。"""
import json

from scripts import weakness_events as events
from scripts import weakness_handoff as handoff


def _drop(t, cause="held_badly", drop=.1, tower="ally_left"):
    return {"t": t, "tower": tower, "drop": drop, "near": ["prince"], "cause": cause}


def _match(tmp_path, drops, seen=None, first_seen=12.0):
    folder = tmp_path / "g7" / "match001"
    folder.mkdir(parents=True, exist_ok=True)
    hand = [{"name": n, "cost": 3} for n in ("cannon", "zap", "fireball", "skeletons")]
    rows = []
    for i in range(160):
        t = i / 4
        units = [{"name": "prince", "side": "enemy", "x": 4, "y": 20 - (t - first_seen), "hp_ratio": 1.0}] if t >= first_seen else []
        rows.append({"screen": "battle", "elapsed_s": t, "hand": hand, "units": units, "towers": {}, "own_elixir": 5,
                     "next_card": {"name": "musketeer"}, "driver_called": t == 14, "engine": {"action": "play", "slot": 0, "target": [9, 9]} if t == 14 else {}})
    (folder / "decision.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return events.Match(str(folder), "live", False, ("cannon",), "m", seen or {}, {"own_drops": drops})


def test_hits_on_one_tower_close_together_are_one_wave():
    found = handoff.waves([_drop(18), _drop(20), _drop(21, tower="ally_right"), _drop(24), _drop(35)])
    assert [(w["tower"], w["t"], round(w["lost"], 2)) for w in found] == [
        ("ally_left", 18, .3), ("ally_right", 21, .1), ("ally_left", 35, .1)]


def test_a_situation_starts_when_the_wave_is_first_seen_and_keeps_what_was_done(tmp_path):
    (found,) = handoff.situations(_match(tmp_path, [_drop(18), _drop(20)]))
    assert (found["match"], found["t"], found["hit_at"], found["lost"], found["next"]) == ("g7", 12, 18, .2, "musketeer")
    assert found["hand"] == ["cannon", "zap", "fireball", "skeletons"] and found["enemies"] == ["prince"]
    assert found["defence"] == [{"card": "cannon", "after_s": 2.0, "target": [9, 9]}]


def test_program_faults_small_hits_and_late_sightings_are_not_sent_to_training(tmp_path):
    assert handoff.situations(_match(tmp_path, [_drop(18, "unseen", .5)])) == []
    assert handoff.situations(_match(tmp_path, [_drop(18, drop=.1)])) == []
    assert handoff.situations(_match(tmp_path, [_drop(18, drop=.5)], first_seen=17.5)) == []


def test_a_program_fault_seen_in_four_of_the_last_twenty_matches_raises_the_alarm(tmp_path):
    def matches(bad):
        return [_match(tmp_path, [], {"sys.unseen": events.Seen(i >= 30 - bad), "sys.slow": events.Seen(i < 10)}) for i in range(30)]

    assert handoff.program_report(matches(3), {})["alarm"] == []
    assert handoff.program_report(matches(4), {})["alarm"] == ["sys.unseen"]  # 太慢只在很久以前發生，不算
