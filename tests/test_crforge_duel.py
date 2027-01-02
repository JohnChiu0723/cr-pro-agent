import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from training.crforge_rl import duel


def _args(**kwargs):
    return argparse.Namespace(b="everlight", temperature=0.0, **kwargs)


def _fake_loader(monkeypatch):
    class Policy:
        loads = []

        def __init__(self, net, bundle, catalog, **kwargs):
            self.net, self.bundle, self.catalog = net, bundle, catalog
            self.settings = kwargs
            self.memory = {}

        @classmethod
        def load(cls, path, *, bundle_path, catalog, **kwargs):
            cls.loads.append((path, bundle_path))
            return cls(object(), {"raw_card_ids": []}, catalog, **kwargs)

    monkeypatch.setitem(
        sys.modules, "training.crforge_rl.sim_policy", SimpleNamespace(BatchedFirstLight=Policy)
    )
    return Policy


def test_side_settings_share_identical_checkpoint_without_sharing_policy(monkeypatch, tmp_path):
    fake = _fake_loader(monkeypatch)
    monkeypatch.setattr(duel, "ROOT", tmp_path)
    weights = tmp_path / "models" / "firstlight"
    weights.mkdir(parents=True)
    default = weights / "everlight.pt"
    default.write_bytes(b"everlight")
    copy = tmp_path / "copy.pt"
    copy.write_bytes(default.read_bytes())
    args = _args(a_weights="everlight", b_weights=str(copy), a_temperature=0.1,
                 b_temperature=0.2, b_legacy_names=True)
    (a, b), settings = duel._load_policies(args, "catalog")

    assert fake.loads == [(str(default.resolve()), str(weights / "catalog_bundle.pt"))]
    assert a is not b and a.memory is not b.memory
    assert a.net is b.net and a.bundle is b.bundle
    assert a.settings == {"temperature": 0.1, "legacy_names": False, "decision_ticks": 5}
    assert b.settings == {"temperature": 0.2, "legacy_names": True, "decision_ticks": 5}
    digest = hashlib.sha256(b"everlight").hexdigest()
    assert settings == {
        "a_weights": str(default.resolve()), "b_weights": str(copy.resolve()),
        "a_weights_sha256": digest, "b_weights_sha256": digest,
        "a_temperature": 0.1, "b_temperature": 0.2,
        "a_legacy_names": False, "b_legacy_names": True, "shared_network": True,
    }


def test_distinct_checkpoints_are_loaded_separately(monkeypatch, tmp_path):
    fake = _fake_loader(monkeypatch)
    a_file, b_file = tmp_path / "a.pt", tmp_path / "b.pt"
    a_file.write_bytes(b"A")
    b_file.write_bytes(b"B")
    args = _args(a_weights=str(a_file), b_weights=str(b_file), b_temperature=0.0)
    args.temperature = 0.3
    (a, b), settings = duel._load_policies(args, None)

    assert len(fake.loads) == 2 and a.net is not b.net
    assert settings["a_weights_sha256"] != settings["b_weights_sha256"]
    assert not settings["shared_network"]
    assert a.settings["temperature"] == 0.3 and b.settings["temperature"] == 0.0


def test_scripted_side_has_no_checkpoint_settings(monkeypatch, tmp_path):
    fake = _fake_loader(monkeypatch)
    monkeypatch.setattr(duel, "ROOT", tmp_path)
    a_file = tmp_path / "models" / "firstlight" / "everlight.pt"
    a_file.parent.mkdir(parents=True)
    a_file.write_bytes(b"A")
    args = _args(a_weights=None)
    args.b = "scripted"
    (a, b), settings = duel._load_policies(args, None)

    assert a is not None and b is None and len(fake.loads) == 1
    assert settings["a_weights"] == str(a_file.resolve())
    assert settings["a_temperature"] == 0.0 and settings["a_legacy_names"] is False
    assert all(settings[f"b_{key}"] is None for key in (
        "weights", "weights_sha256", "temperature", "legacy_names",
    ))


def test_paired_bootstrap_resamples_whole_seeds_and_counts_draws():
    def row(pair, result):
        return {"pair": pair, "result": result}

    # Every complete pair contains one win. A game-level resample would not
    # yield a point interval, and calling the draw a half-win would distort it.
    rows = [row(1, "win"), row(1, "loss"), row(2, "win"), row(2, "draw")]
    assert duel.paired_bootstrap95(rows, seed=8) == [0.5, 0.5]
    rows += [row(3, "win"), row(3, "fault"), row(4, "fault"), row(4, "truncated")]
    assert duel.paired_bootstrap95(rows, seed=8) == duel.paired_bootstrap95(rows[::-1], seed=8)
    assert duel.paired_bootstrap95(rows[-4:-2], seed=8) == [1.0, 1.0]
    assert duel.paired_bootstrap95(rows[-2:], seed=8) is None


def test_batched_duel_routes_policies_by_swapped_side_and_reports_executed_plays(monkeypatch):
    monkeypatch.setitem(sys.modules, "training.crforge_rl.sim_state", SimpleNamespace(
        SeatState=lambda: SimpleNamespace(reset=lambda: None),
        convert_observation=lambda obs, schema, names, state: obs,
    ))

    def obs(tick=0, enemy_plays=0):
        return dict(
            tick=tick, elixir=5, last_refusal=0, last_run_refusal=0,
            enemy_play_count=enemy_plays, enemy_play_ticks=[0], enemy_play_card=[0],
            pending_count=0, pending_card=[], pending_ticks=[],
        )

    class Vector:
        schema = SimpleNamespace(
            field=dict.__getitem__, winner_draw=2, wait=0, actions=2, first_ability=2,
            info={"fault": "fault", "tick": "tick"}, enemy_play_rows=1,
            scales={"ms_per_tick": 50, "elixir_scale": 1}, refusals={},
        )
        vocabulary = ["giant"]
        vocabulary_size = 1
        max_elixir = 10
        observations = np.empty((2, 2), dtype=object)
        masks = np.ones((2, 2, 2), dtype=bool)
        actions = np.zeros((2, 2), dtype=int)
        dones = [False, False]

        def reset(self, seeds, deck0, deck1):
            assert seeds[0] == seeds[1]
            assert (deck0, deck1) == ([("giant",), ("knight",)], [("knight",), ("giant",)])
            self.observations.fill(obs())

        def step(self):
            assert self.actions.tolist() == [[1, 0], [0, 1]]
            self.infos = [self.info(i) for i in range(2)]
            for env, seat in np.ndindex(2, 2):
                self.observations[env, seat] = obs(5, int(self.actions[env, 1 - seat]))
            self.dones = [True, True]

        def info(self, env):
            return dict(tick=5, fault=0, truncated=False, winner=0, crowns_0=1, crowns_1=0)

        def fault(self, env):
            return None

    @dataclass
    class Stats:
        exact: int = 0
        projected: int = 0
        closed_slot: int = 0
        displacement_sum: float = 0.0

        @property
        def plays(self):
            return self.exact + self.projected

    class Policy:
        def __init__(self, action, keys, projected, displacement_sum):
            self.action = action
            self.keys = keys
            self.resets = set()
            self.stats = Stats(projected=projected, displacement_sum=displacement_sum)
            self.inference_s = self.encoding_s = 0.0
            self.policy_steps = self.batch_calls = 0

        def reset(self, key):
            self.resets.add(key)

        def act(self, requests, *, ticks):
            assert set(requests) == self.resets == self.keys
            assert ticks == dict.fromkeys(self.keys, 0)
            self.policy_steps += len(requests)
            self.batch_calls += 1
            return dict.fromkeys(self.keys, self.action)

    decks = (("giant",), ("knight",))
    policies = (Policy(1, {0, 3}, 2, 6.0), Policy(0, {1, 2}, 0, 0.0))
    timings = {"sim": 0.0, "encode": 0.0}
    args = _args(a="everlight", seed=8, envs=2, level=11, tower_level=11)
    rows = duel._play_batch(Vector(), policies, None, None, duel._schedule(2, 8),
                            decks, timings, 2, perf_counter())
    report = duel._summary(rows, decks, args, timings, 1.0, policies, {})

    assert [(row["a"]["plays"], row["b"]["plays"]) for row in report["per_game"]] == [(1, 0), (1, 0)]
    assert report["win_rate_paired_bootstrap_95"] == [0.5, 0.5]
    assert report["win_rate"] == 0.5 and report["win_rate_wilson_95"] == duel.wilson95(1, 2)
    assert report["mask_corrections"]["everlight"]["mean_displacement"] == 3.0
    assert report["everlight_policy_steps"] == 4 and report["everlight_batch_calls"] == 2


def test_cli_parses_side_options_and_keeps_legacy_temperature(monkeypatch, tmp_path):
    out = tmp_path / "duel.json"
    monkeypatch.setattr(duel, "engine_unavailable_reason", lambda: None)

    def run(args):
        assert args.temperature == 0.4
        assert args.a_weights == "everlight" and args.b_weights == "checkpoint.pt"
        assert args.a_temperature == 0.1 and args.b_temperature == 0.0
        assert args.a_legacy_names and not args.b_legacy_names
        return dict(wins=0, losses=0, draws=0, faults=0, truncated=0, temperature=args.temperature)

    monkeypatch.setattr(duel, "run_duel", run)
    assert duel.main([
        "--b", "everlight", "--games", "2", "--out", str(out),
        "--temperature", "0.4", "--a-weights", "everlight", "--b-weights", "checkpoint.pt",
        "--a-temperature", "0.1", "--b-temperature", "0", "--a-legacy-names",
    ]) == 0
    assert json.loads(out.read_text())["temperature"] == 0.4


@pytest.mark.parametrize(("games", "extra", "message"), [
    ("3", [], "--games must be a positive even number"),
    ("2", ["--b-temperature", "nan"], "--b-temperature must be finite and nonnegative"),
    ("2", ["--b-legacy-names"], "B-side settings require --b everlight"),
])
def test_cli_rejects_invalid_settings(tmp_path, capsys, games, extra, message):
    with pytest.raises(SystemExit) as exc:
        duel.main(["--b", "random", "--games", games, "--out", str(tmp_path / "duel.json"), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_deck_row_cache_builds_engine_table_once_and_memoizes():
    from training.crforge_rl.decks import USER_DECK

    raw_names = ["Giant", "Minions", "Musketeer", "Knight", "MiniPekka", "Archer", "Arrows", "Fireball"]
    calls = 0

    class Vector:
        metadata = {"vocabulary": {"names": raw_names}}
        vocabulary = raw_names

        def card_types(self):
            nonlocal calls
            calls += 1
            return list(range(len(raw_names)))

    cache = duel.DeckRowCache(Vector())
    assert calls == 1
    first = cache(USER_DECK)
    assert first == tuple(raw_names)
    assert calls == 1
    assert cache(USER_DECK) is first
    assert cache.rows(USER_DECK) is first


def test_evaluation_random_pairs_keep_physical_seat_decks_across_legs():
    from training.crforge_rl import evaluate

    random_pairs = [(("giant",), ("hog_rider",))]
    pair_decks = [("giant",)]
    specs = duel._schedule(2, 3)
    assert [spec.a_seat for spec in specs] == [0, 1]
    seat0 = evaluate._seat_decks_for("random", specs[0], pair_decks, random_pairs)
    seat1 = evaluate._seat_decks_for("random", specs[1], pair_decks, random_pairs)
    assert seat0 == seat1 == random_pairs[0]
    # The learner's physical seat and deck swap between the pair's legs.
    assert seat0[specs[0].a_seat] == ("giant",)
    assert seat0[specs[1].a_seat] == ("hog_rider",)


def test_evaluation_duel_vector_passes_physical_seat_decks_to_vector():
    from training.crforge_rl.evaluate import _DuelVector

    class FakeVector:
        dones = [False, False]

        def reset(self, seeds, deck0, deck1):
            self.calls = (list(seeds), list(deck0), list(deck1))

    fake = FakeVector()
    specs = duel._schedule(2, 3)
    seat_decks = [(("s0a",), ("s1a",)), (("s0b",), ("s1b",))]
    vector = _DuelVector(fake, specs, seat_decks)
    vector.reset([10, 11], None, None)
    assert fake.calls == ([10, 11], [("s0a",), ("s0b",)], [("s1a",), ("s1b",)])
    assert vector.full == [[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]]
