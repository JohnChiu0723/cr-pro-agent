"""實戰選用訓練版：只認驗收後採用的輪次、不碰 best.pt、局間換新版、記錄出牌延遲。"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_agent.perception.auto_deck import RELEARN_VOTES, VOTES, AutoDeckClassifier  # noqa: E402
from cr_agent.perception.hud_reader import CardClassifier  # noqa: E402
from cr_agent.policy.trained_model import (  # noqa: E402
    ModelFollower,
    TrainedModel,
    read_adopted,
    read_last_deck,
    training_for,
)

DECK = ("archers", "arrows", "fireball", "giant", "knight", "mini_pekka", "minions", "musketeer")


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_trained", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _adopt(out: Path, number, *, win_rate=None, weights=True):
    out.mkdir(parents=True, exist_ok=True)
    if weights:
        (out / f"round-{number}").mkdir(exist_ok=True)
        (out / f"round-{number}" / "policy.pt").write_bytes(b"w")
    if win_rate is not None:
        (out / f"eval-best-{number}.json").write_text(json.dumps({"results": [{"win_rate": win_rate}]}))
    state = out / "state.json"
    state.write_text(json.dumps({"best_round": number}))
    os.utime(state, ns=(time.time_ns(), time.time_ns() + number + 1))


def test_only_the_adopted_round_is_used(tmp_path):
    assert read_adopted(tmp_path) is None
    _adopt(tmp_path, 2, win_rate=0.5225)
    (tmp_path / "round-3").mkdir()
    (tmp_path / "round-3" / "policy.pt").write_bytes(b"not accepted yet")
    assert read_adopted(tmp_path) == TrainedModel(2, tmp_path / "round-2" / "policy.pt", 0.5225)
    _adopt(tmp_path, 4, weights=False)
    assert read_adopted(tmp_path) is None
    (tmp_path / "state.json").write_text("{half")
    assert read_adopted(tmp_path) is None


def test_a_version_says_whether_it_sees_tower_levels(tmp_path):
    _adopt(tmp_path, 2)
    assert read_adopted(tmp_path).card_level is None
    view = tmp_path / "round-2" / "view.json"
    view.write_text(json.dumps({"card_levels": [3, 6, 5, 5, 5, 6, 5, 6]}))
    assert read_adopted(tmp_path).card_level == pytest.approx(5.125)
    view.write_text("{half")
    assert read_adopted(tmp_path) is None


def _wait(follower, now):
    for _ in range(200):
        found = follower.poll(now)
        if found is not None:
            return found
        time.sleep(0.01)
    return None


def test_follower_loads_each_new_round_once_and_survives_a_bad_file(tmp_path):
    _adopt(tmp_path, 2)
    loads = []

    def load(path):
        loads.append(path.parent.name)
        if path.parent.name == "round-3":
            raise ValueError("壞檔")
        return f"policy {path.parent.name}"

    follower = ModelFollower(tmp_path, load, read_adopted(tmp_path))
    try:
        assert follower.poll(0.0) is None and loads == []
        _adopt(tmp_path, 3)
        assert follower.poll(1.0) is None and loads == []  # 還沒到下次檢查
        follower.poll(10.0)
        time.sleep(0.1)
        assert follower.poll(11.0) is None
        assert follower.current.round == 2
        follower.poll(20.0)
        assert loads == ["round-3"]  # state.json 沒變就不重試
        _adopt(tmp_path, 4)
        follower.poll(30.0)
        trained, policy = _wait(follower, 31.0)
        assert (trained.round, policy, follower.current.round) == (4, "policy round-4", 4)
    finally:
        follower.close()


def test_the_deck_decides_which_training_is_used(tmp_path):
    general, special = tmp_path / "general", tmp_path / "account"
    _adopt(general, 2)
    assert training_for(DECK, general, special) == general  # 專練目錄還不存在
    _adopt(special, 2)
    assert training_for(DECK, general, special) == general  # 沒寫是哪副牌
    (special / "state.json").write_text(json.dumps({"best_round": 2, "deck": sorted(DECK, reverse=True)}))
    assert training_for(DECK, general, special) == special
    assert training_for(DECK[:7] + ("zap",), general, special) == training_for((), general, special) == general
    assert training_for(DECK, general, None) == general

    last = tmp_path / "last_deck.json"
    assert read_last_deck(last) == ()
    last.write_text(json.dumps(DECK))
    assert read_last_deck(last) == DECK

    follower = ModelFollower(general, lambda path: path.parent.parent.name, read_adopted(general))
    try:
        assert follower.poll(0.0) is None
        follower.follow(general)
        assert follower.poll(1.0) is None
        follower.follow(special)  # 輪次同樣是 2，也要換
        assert _wait(follower, 2.0)[1] == "account" and follower.current.path.parts[-3] == "account"
        follower.follow(general)
        assert _wait(follower, 3.0)[1] == "general"
    finally:
        follower.close()


def test_best_command_points_at_the_immutable_round_and_follows(tmp_path):
    start = _script("start")
    out = tmp_path / start.TRAIN_OUT
    _adopt(out, 2)
    (out / "best.pt").write_bytes(b"alias")
    config = {"policy_weights": "best", "temperature": 1.0, "deck": None}
    command = start.build_run_live_command(config, "live", root=tmp_path)
    assert command[command.index("--firstlight-weights") + 1] == "runs/crforge/lookahead_v1/round-2/policy.pt"
    assert command[command.index("--follow-training") + 1] == "runs/crforge/lookahead_v1"
    assert command[command.index("--deck-training") + 1] == "runs/crforge/account"
    assert not any("best.pt" in part for part in command)
    pinned = start.build_run_live_command(config | {"policy_weights": "runs/x.pt"}, "live", root=tmp_path)
    assert "--follow-training" not in pinned


def test_meter_reports_reaction_time_and_decision_rate(tmp_path):
    run_live = _script("run_live")
    from cr_agent.state.schemas import play_action, wait_action

    log = tmp_path / "metrics.jsonl"
    meter = run_live.LiveMeter(log, None, max_matches=1)
    meter.note_model({"kind": "model", "round": 2})
    slot = SimpleNamespace(name="knight", ready=True, cost=3)
    for index in range(9):
        state = SimpleNamespace(
            screen="battle", hand=(slot,) * 4, next_card=None, units=(), elapsed_s=index * 0.25, own_elixir=5.0,
            opponent_cycle=SimpleNamespace(play_log=(), hand=()),
        )
        action = play_action(0, 9.0, 10.0) if index in (3, 6) else wait_action()
        meter.observe(state, action, timing={"react_ms": 80.0 + index, "touch_ms": 40.0, "policy_steps": index})
        assert meter.in_match
    meter.observe(SimpleNamespace(screen="victory"), wait_action())
    assert meter.finished and not meter.in_match
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {"kind": "model", "round": 2}
    match = rows[-1]
    assert (match["react_ms_p50"], match["react_ms_p95"], match["touch_ms_p50"]) == (86.0, 86.0, 40.0)
    assert match["policy_hz"] == 4.0 and match["outcome"] == "victory"


def test_swapping_keeps_the_guard_when_there_is_one():
    run_live = _script("run_live")
    old, new = type("FirstLightPolicy", (), {})(), type("FirstLightPolicy", (), {})()
    engine = SimpleNamespace(policy=old)
    assert run_live.replace_firstlight(engine, new) is new and engine.policy is new
    guard = SimpleNamespace(inner=old)
    engine = SimpleNamespace(policy=guard)
    assert run_live.replace_firstlight(engine, new) is guard and guard.inner is new


class _Reader(CardClassifier):
    """亮著時照實回答，灰階時亂猜。"""

    def __init__(self, cards):
        self.cards = cards

    def identify(self, image):
        for name, view in self.cards.items():
            if view.shape == image.shape and np.array_equal(view, image):
                return name
        return "giant_snowball"


def _card(name):
    return cv2.cvtColor(cv2.imread(str(ROOT / "assets" / "live_cards" / f"{name}.png")), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("known", [True, False])
def test_auto_deck_locks_eight_cards_and_then_reads_grey_ones(tmp_path, known):
    cards = {name: _card(name) for name in DECK}
    reader = AutoDeckClassifier(_Reader(cards), *([] if known else [tmp_path]))
    for name in DECK:
        assert reader.deck == ()
        for _ in range(VOTES):
            assert reader.identify(cards[name]) == name
    assert reader.deck == DECK
    for name, image in cards.items():
        grey = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2) // 2 + 100
        assert reader.identify(grey.astype(np.uint8)) == name


def test_auto_deck_starts_over_when_the_deck_changed(tmp_path):
    cards = {name: _card(name) for name in DECK}
    other = cv2.flip(_card("giant"), -1)
    reader = AutoDeckClassifier(_Reader(cards | {"hog_rider": other}), tmp_path)
    for name in DECK:
        for _ in range(VOTES):
            reader.identify(cards[name])
    for index in range(RELEARN_VOTES):
        assert reader.deck == DECK
        assert reader.identify(other) == "hog_rider"
    assert reader.deck == ()


HOG = ("hog_rider", "skeletons", "cannon", "zap", "fireball", "electro_spirit", "musketeer", "valkyrie")


def _in_use(main, **changes):
    from cr_agent.policy.trained_model import LIVE_MODELS, file_id

    folder = main / "runs/crforge/deck_hog/live"
    _adopt(folder, 1)
    (folder / "state.json").write_text(json.dumps({"best_round": 1, "deck": HOG}), encoding="utf-8")
    entry = {"folder": "runs/crforge/deck_hog/live", "sha256": file_id(folder / "round-1/policy.pt"),
             "full_view": True, "lead_tower_up": True, **changes}
    (main / LIVE_MODELS).write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    return folder / "round-1/policy.pt"


def _loaded(run_live, monkeypatch, root, command, deck):
    """照 run_live.main 的順序決定載入哪個檔、開哪些選項。"""
    from cr_agent.policy.trained_model import live_models

    args = run_live.build_parser().parse_args(command[command.index("scripts/run_live.py") + 1:])
    args.live_models = live_models(root)
    out = training_for(deck, root / args.follow_training, args.deck_training and root / args.deck_training,
                       args.live_models if args.deck_training else ())
    path = read_adopted(out).path
    seen = {}
    monkeypatch.setattr(run_live.FirstLightPolicy, "load", lambda path, **kw: seen.update(kw))
    run_live.load_firstlight(path, args, None)
    return path, run_live.sees_all(path, args), seen["lead_tower_up"], args.temperature


def test_launcher_and_auto_battle_play_the_same_version_with_the_same_options(tmp_path, monkeypatch):
    start, run_live, auto = _script("start"), _script("run_live"), _script("auto_battle")
    main, tree = tmp_path, tmp_path / ".claude/worktrees/work"
    for root in (main, tree):
        _adopt(root / start.TRAIN_OUT, 2)
        (root / start.TRAIN_OUT / "round-2/policy.pt").write_bytes(b"general")
    weights = _in_use(main)
    config = {"policy_weights": "best", "temperature": 1.0, "deck": None}
    launcher = start.build_run_live_command(config, "live", root=main)
    battle = auto.child_command(start.build_run_live_command(config, "live", root=tree), tmp_path / "out")
    for deck, expected in ((HOG, (True, True)), (DECK, (False, False))):
        one, two = _loaded(run_live, monkeypatch, main, launcher, deck), _loaded(run_live, monkeypatch, tree, battle, deck)
        assert one[1:] == two[1:] == (*expected, 1.0)
        assert one[0].read_bytes() == two[0].read_bytes()
        assert (one[0] == two[0] == weights) is (deck == HOG)
    # 關掉：改一個值，兩邊都關。
    _in_use(main, lead_tower_up=False)
    assert not _loaded(run_live, monkeypatch, main, launcher, HOG)[2] and not _loaded(run_live, monkeypatch, tree, battle, HOG)[2]
    # 明確指定別的訓練目錄時，不換成現用版本。
    pinned = auto.child_command(start.build_run_live_command(config, "live", root=tree), tmp_path / "out", tree / start.TRAIN_OUT)
    assert _loaded(run_live, monkeypatch, tree, pinned, HOG)[0] != weights


def test_a_missing_or_changed_version_in_use_is_an_error(tmp_path):
    from cr_agent.policy.trained_model import live_models

    assert live_models(tmp_path) == []
    weights = _in_use(tmp_path)
    assert len(live_models(tmp_path)) == 1
    weights.write_bytes(b"other")
    with pytest.raises(ValueError):
        live_models(tmp_path)
    weights.unlink()
    with pytest.raises(FileNotFoundError):
        live_models(tmp_path)
