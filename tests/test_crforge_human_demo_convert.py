import hashlib
import json
from collections import Counter, deque
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cr_agent.policy.firstlight_v4.config import ModelConfigV4
from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState
from training.crforge_rl import human_demo_convert as demo
from training.crforge_rl.rollout import trim_padding
from training.crforge_rl.sim_policy import CachedFirstLightAdapter


def _payload(bucket, salt=0):
    while True:
        events = [{"kind": "play_card", "replay_tick_20hz": 4, "test_nonce": salt}]
        digest = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()
        if int(digest, 16) % 10 == bucket:
            break
        salt += 1
    deck = [{"card_key": card, "level": 16} for card in
            ("hog-rider", "skeletons-ev1", "cannon", "zap", "fireball", "knight", "tombstone", "bats")]
    player = {"tower_card": {"card_key": "tower-princess", "level": 16}, "deck": deck}
    return {"events": events, "battle": {"game_mode": "Ranked",
            "team": {"players": [player], "crowns": 2}, "opponent": {"players": [player], "crowns": 1}}}


@pytest.mark.parametrize("bucket,split,want", [(0, "held", (0, 1)), (3, "train", ()), (2, "valid", ()),
                                              (4, "train", (0,)), (8, "train", (0,)), (9, "valid", (0,)),
                                              (9, "held", ())])
def test_hashed_match_split_never_leaks_held_and_winners_only(bucket, split, want):
    assert demo._classify(_payload(bucket), split)[1] == want


def test_seeded_limit_samples_across_files_independent_of_source_order(tmp_path):
    paths = [tmp_path / f"part-{i}.parquet" for i in range(4)]
    for i, path in enumerate(paths):
        pq.write_table(pa.table({"payload_json": [json.dumps(_payload(9, 100 * i + j * 10))
                                                  for j in range(8)]}), path)
    selected, eligible, _, _ = demo._scan(paths, "valid", 12)
    assert demo._scan(paths[::-1], "valid", 12)[0] == selected
    assert eligible == {"train": 0, "valid": 32, "held": 0}
    assert sum(len(rows) for rows in selected.values()) == 12
    assert len(selected) > 1


def test_native_coordinates_are_rotated_and_snap_to_nearest_permitted_cell():
    point = {"native_world_units": {"x": 2300, "y": 4100}}
    assert demo._target_cell(0, point) == 4 * 18 + 15
    assert demo._target_cell(1, point) == 27 * 18 + 2
    assert demo._target_cell(0, {"native_world_units": {"x": 0, "y": 32000}}) == 575
    mask = np.zeros(576, dtype=bool)
    mask[[4 * 18 + 16, 8 * 18 + 15]] = True
    assert demo._nearest_cell(mask, 4 * 18 + 15) == 4 * 18 + 16
    mask[4 * 18 + 16] = False
    assert demo._nearest_cell(mask, 4 * 18 + 15) is None


class _Schema:
    first_ability = 2305

    def field(self, row, name):
        return {"tick": int(row[0]), "hand_card": row[1:5], "play_open_in_ticks": int(row[5]),
                "last_refusal": int(row[6]), "last_run_refusal": int(row[7]), "enemy_play_count": int(row[8])}[name]


class _SilentBattle:
    schema = _Schema()

    def __init__(self):
        self.observations = np.zeros((1, 2, 9), dtype=np.int32)
        self.masks = np.zeros((1, 2, 2310), dtype=bool)
        self.actions = np.zeros((1, 2), dtype=np.int32)
        self.dones = np.zeros(1, dtype=bool)

    def step(self):
        self.observations[:, :, 0] += 1
        for side in (0, 1):
            if 0 < self.actions[0, side] < self.schema.first_ability:
                self.observations[0, 1 - side, 8] += 1


def test_opponent_lost_play_stops_all_recorded_rows_before_expiration():
    vector = _SilentBattle()
    pending = (deque(), deque([demo.ReplayEvent(due=36, card="hog_rider", card_id=7, cell=12)]))
    frames, plays, truncated = demo._trace(vector, pending, (0,))
    assert truncated
    # Nothing from the longest reaction delay before the play that never ran.
    assert [frame.tick for frame in frames[0]] == list(range(0, 21, 5))
    assert set(frames) == {0}
    assert plays == {0: []}


def test_play_still_blocked_at_replay_end_leaves_no_wait_labels_after_it():
    vector = _SilentBattle()
    pending = (deque([demo.ReplayEvent(due=36, card="hog_rider", card_id=7, cell=12)]), deque())
    misses = Counter()
    frames, plays, truncated = demo._trace(vector, pending, (0,), last=50, missed=misses)
    assert truncated and misses["play still blocked at replay end"] == 1
    assert [frame.tick for frame in frames[0]] == list(range(0, 21, 5))
    assert not plays[0]


def test_timed_out_opponent_ability_does_not_truncate_a_recorded_short_match():
    vector = _SilentBattle()
    pending = (deque(), deque([demo.ReplayEvent(due=1, card=None)]))
    misses = Counter()
    frames, plays, truncated = demo._trace(vector, pending, (0,), last=51, missed=misses)
    assert not truncated
    assert misses == {"lost ability": 1}
    assert [frame.tick for frame in frames[0]] == list(range(0, 51, 5))
    assert plays == {0: []}


@pytest.mark.parametrize("failure", ["giving", "run"])
def test_mask_permitted_but_refused_opponent_card_rolls_back_to_its_giving_tick(failure):
    class RefusingBattle(_SilentBattle):
        def __init__(self):
            super().__init__()
            self.observations[0, 1, 1] = 7
            self.masks[0, 1, 181] = True

        def step(self):
            self.observations[:, :, 0] += 1
            now = int(self.observations[0, 0, 0])
            self.observations[0, :, 6:8] = 0
            if now == (1 if failure == "giving" else 21):
                self.observations[0, 0, 8] += 1
            if failure == "giving" and now == 6 and self.actions[0, 1] == 181:
                self.observations[0, 1, 6] = 2
            if failure == "run" and now == 26:
                self.observations[0, 1, 7] = 1000

    vector = RefusingBattle()
    pending = (deque(), deque(demo.ReplayEvent(due=t, card="hog_rider", card_id=7, cell=180)
                              for t in (0, 5, 10)))
    misses = Counter()
    frames, plays, truncated = demo._trace(vector, pending, (0, 1), last=30, missed=misses)
    assert truncated
    assert [frame.tick for frame in frames[0]] == [0]
    assert [frame.tick for frame in frames[1]] == [0]
    assert plays == {0: [], 1: [demo.Executed(0, 181, "hog_rider", 7)]}
    assert misses == {f"play {failure} refusal": 1}


def test_unavailable_ability_marks_its_aligned_decision_invalid_without_blocking_the_next_card():
    vector = _SilentBattle()
    vector.observations[0, 0, 1] = 7
    vector.masks[0, 0, 181] = True
    pending = (deque([demo.ReplayEvent(due=1, card=None),
                      demo.ReplayEvent(due=10, card="hog_rider", card_id=7, cell=180)]), deque())
    missed = Counter()
    frames, events, truncated = demo._trace(vector, pending, (0,), last=20, missed=missed)
    rows = list(demo._label_rows(_FixtureMatch(), None, 0, frames[0], events[0], iter([1])))
    assert not truncated
    assert missed == {"lost ability": 1}
    assert vector.observations[0, 1, 8] == 1
    assert [(row.tick, row.valid, row.card) for row in rows if row.tick in (5, 10)] == [
        (5, False, None), (10, True, "hog_rider"),
    ]


def _adapter():
    return CachedFirstLightAdapter(ModelConfigV4(), {"hog_rider": 1, "knight": 2}, (0, 26000024, 26000000))


class _FixtureMatch:
    def __init__(self):
        self.vector = _SilentBattle()
        self.memory = [SimpleNamespace(adapter=_adapter())]

    def encode(self, side, names):
        row = self.vector.observations[0, side]
        cost = 4.999 if row[1] != 7 else 8.
        adapter = self.memory[side].adapter
        state = GameState(elapsed_s=float(row[0]) / 20, phase=1, own_elixir=cost,
                          opponent_elixir=ElixirInterval(4., 4.),
                          opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                          hand=(CardSlot(0, "hog_rider" if row[1] == 7 else None, 4, bool(row[1] == 7)),
                                CardSlot(1, "knight", 3, True),
                                CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)))
        adapter.note_time(state)
        return trim_padding(adapter.encode(state)[0])


def _frames(available_from=0):
    result = []
    for tick in range(0, 35, 5):
        hand = 7 if tick >= available_from else 0
        row = np.array([tick, hand, 88, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        mask = np.zeros(2310, dtype=bool)
        mask[181] = bool(hand)  # tile x=0, y=10, slot=0
        result.append(demo.Frame(tick, row, mask))
    return result


@pytest.mark.parametrize("available_from,label_tick", [(0, 10), (15, 15)])
def test_delayed_label_moves_forward_only_until_legal_and_omits_engine_fire_tick(available_from, label_tick):
    match = _FixtureMatch()
    rows = list(demo._label_rows(match, None, 0, _frames(available_from),
                                 [demo.Executed(20, 181, "hog_rider", 7)], iter([2])))
    assert [row.tick for row in rows] == [*range(0, label_tick + 1, 5), 25, 30]
    play = next(row for row in rows if row.card)
    assert play.tick == label_tick
    assert play.action == (1, 0, 180)
    assert play.valid
    assert rows[-2].obs.previous_action.gate.item() == 1


def test_shard_round_trip_keeps_order_types_and_exact_legality_budget(tmp_path):
    match = _FixtureMatch()
    frames = _frames(15)
    rows = list(demo._label_rows(match, None, 0, frames, [], iter(())))
    game = {"match_id": "fixture", "split": "valid", "segments": demo._segments(rows)}
    demo._save_shard(tmp_path / "fixture.pt", [game])
    actual, = demo.iter_games(tmp_path / "fixture.pt")
    seg, = actual["segments"]
    assert actual["match_id"] == "fixture"
    assert seg["start"].tolist() == [True, False, False, False, False, False, False]
    assert seg["valid"].dtype == torch.bool
    assert seg["action"].dtype == torch.int64 and seg["action"].shape == (7, 3)
    assert seg["cards"] == [None] * 7
    assert seg["obs"].match_scalars.dtype == torch.float32
    assert seg["obs"].match_scalars.device.type == "cpu"
    assert seg["obs"].candidates.elixir[0].item() == torch.tensor(4.999).item()


def test_a_native_play_missing_from_the_observed_hand_is_not_a_valid_wait():
    match = _FixtureMatch()
    rows = list(demo._label_rows(match, None, 0, _frames(25),
                                 [demo.Executed(20, 181, "hog_rider", 7)], iter([2])))
    failed = rows[4]
    assert (failed.tick, failed.action, failed.valid) == (20, (0, 0, 0), False)
    assert demo._segments(rows)[0]["cards"][4] == "hog_rider"


def test_convert_rejects_models_output_before_creating_it(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    args = SimpleNamespace(data=tmp_path, out=tmp_path / "models" / "demonstrations",
                           split="valid", limit=None, workers=1)
    with pytest.raises(ValueError, match="must not be under models"):
        demo.convert(args)
    assert not args.out.exists()


def test_convert_does_not_replay_a_committed_batch_and_refuses_split_change(tmp_path, monkeypatch):
    data, out = tmp_path / "in", tmp_path / "out"
    data.mkdir()
    pq.write_table(pa.table({"payload_json": [json.dumps(_payload(9))]}), data / "part-00.parquet")
    rows = list(demo._label_rows(_FixtureMatch(), None, 0, _frames(), [], iter(())))
    segments = demo._segments(rows * 6)

    class FixtureReplay:
        def replay(self, payload, digest, sides, split, counts):
            assert sides == [0]
            yield {"match_id": digest, "split": split, "segments": segments, "plays": 0,
                   "invalid_plays": 0, "truncated": False}

    monkeypatch.setattr(demo, "_replayer", FixtureReplay)
    args = SimpleNamespace(data=data, out=out, split="valid", limit=None, workers=1)
    assert demo.convert(args) == 0
    manifest = json.loads((out / "summary.json").read_text())
    file, = manifest["shards"]
    mtime = (out / file).stat().st_mtime_ns
    game, = demo.iter_games(out)
    assert manifest["split"] == game["split"] == "valid"
    assert manifest["eligible"] == {"train": 0, "valid": 1, "held": 0}
    assert manifest["steps"] == 42
    assert [len(seg["start"]) for seg in game["segments"]] == [32, 10]
    assert sum(int(seg["start"].sum()) for seg in game["segments"]) == 1

    def would_replay_again():
        pytest.fail("completed source was replayed")

    monkeypatch.setattr(demo, "_replayer", would_replay_again)
    assert demo.convert(args) == 0
    assert (out / file).stat().st_mtime_ns == mtime
    args.split = "held"
    with pytest.raises(ValueError, match="different dataset selection"):
        demo.convert(args)
