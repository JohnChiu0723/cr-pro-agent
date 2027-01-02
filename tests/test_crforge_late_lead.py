"""Battles taken up again from a kept moment: the copy, both memories and the replay for learning."""

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_server_sets_memories_aside_and_brings_them_back():
    from training.crforge_rl.inference_server import PolicyServer

    server = object.__new__(PolicyServer)
    server.envs, server.device, server.kept = 2, "cpu", None
    server.hidden = torch.arange(12.).reshape(12, 1).repeat(1, 3)
    server.cell = -server.hidden
    ask = lambda keep=(), take_up=(): SimpleNamespace(keep=np.array(keep, dtype=np.int64), take_up=np.array(take_up, dtype=np.int64))
    server._set_aside([(0, ask()), (1, ask())])
    assert server.kept is None
    # The second actor's first battle holds rows 6 to 8: both seats and the reference.
    server._set_aside([(0, ask()), (1, ask(keep=[0]))])
    server.hidden += 100
    server.cell += 100
    server._set_aside([(1, ask(take_up=[0]))])
    assert server.hidden[:, 0].tolist() == [100, 101, 102, 103, 104, 105, 6, 7, 8, 109, 110, 111]
    assert server.cell[6:9, 0].tolist() == [-6, -7, -8]


@pytest.mark.parametrize("opponent", ["current", "guest"])
def test_replay_matches_collection_across_a_taken_up_battle(monkeypatch, opponent):
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
    from cr_agent.state.tables import load_catalog
    from training.crforge_rl import duel, rollout, train_ppo
    from training.crforge_rl.decks import ACCOUNT_DECK, low_arena_pool
    from training.crforge_rl.live_conditions import Conditions, LevelSampler
    from training.crforge_rl.sim_policy import BatchedFirstLight
    from training.crforge_rl.sim_state import NameMap

    if reason := duel.engine_unavailable_reason():
        pytest.skip(reason)
    engine = duel._engine_module()
    settings = train_ppo._build_settings(train_ppo._parser().parse_args(
        "--account-deck --focus-deck hog --live-delay --live-levels 1 --vision-noise --live-noise measured --full-view "
        "--late-lead 0.5 0 --league 1 0 0 0 --kl-initial 0 --kl-min 0 --critic units --sequence-length 32".split()))
    settings |= {"actors": 1, "envs": 1, "decisions_per_actor": 64, "bf16": False}
    if opponent == "guest":
        settings["guest"] = (settings["base"], .9)  # Both fixed seeds start with a guest.
    torch.set_num_threads(2)
    torch.manual_seed(5)
    bundle = load_catalog_bundle()
    net = load_firstlight_model(ROOT / "models/firstlight/everlight.pt", bundle=bundle, device="cpu")
    wrapper = BatchedFirstLight(net, bundle, load_catalog(str(ROOT / "configs/cards.yaml")))
    config = engine.LadderConfig(decision_ticks=duel.DECISION_TICKS, level=11, tower_level=11)
    battle = lambda: engine.VectorBattle(1, 1, install=duel.INSTALL, tables=duel.TABLES, config=config, fields=True)
    tick = lambda m: int(m.vector.schema.field(m.vector.observations[0, 0], "tick"))
    with battle() as vector, battle() as store, torch.no_grad():
        settings["late_lead"] = (1., 0.)
        match = rollout.Match(vector, None, wrapper)
        match.store = store
        seen = {}
        monkeypatch.setattr(rollout.Match, "leads_late", lambda m: tick(m) >= 200)
        keep, take_up, info = rollout.Match.keep, rollout.Match.take_up, vector.info

        def kept(m):
            keep(m)
            seen["kept"] = tick(m), m.vector.observations.copy(), m.memory[m.seat].recurrent.hidden.clone()

        def taken(m, seed):
            take_up(m, seed)
            seen["taken"] = tick(m), m.vector.observations.copy(), m.memory[m.seat].recurrent.hidden.clone()
            assert m.late and not m.start and m.kept and m.memory[m.seat] is not m.kept["memory"][m.seat]
            assert m.kind == opponent
            if opponent == "guest":
                assert m.other_deck == ACCOUNT_DECK and not m.full_view[1 - m.seat]

        def cut(index):  # The first battle breaks off after the kept moment.
            result = info(index)
            return result if "taken" in seen or tick(match) < 270 else dict(result) | {"truncated": True}

        monkeypatch.setattr(rollout.Match, "keep", kept)
        monkeypatch.setattr(rollout.Match, "take_up", taken)
        vector.info = cut
        sampler = LevelSampler(duel.TABLES)
        extras = {"conditions": Conditions(True, 1.), "levels": sampler,
                  "low_pool": low_arena_pool(sampler.lowest, match.deck_cache.resolve)}
        models = {"current": net, opponent: net}
        result, _ = rollout.collect([match], NameMap(vector.metadata), [], settings, models, (None, []), random.Random(3),
                                    0, 0, SimpleNamespace(poll=lambda: False), True, extras=extras)
        assert result["full_counts"]["kept"] == 1 and "kept_refused" not in result["full_counts"]

        def refuse(*_args, **_kwargs):
            raise RuntimeError("this board cannot be copied")

        monkeypatch.setattr(rollout.Match, "keep", refuse)
        match.done, match.kept = True, None
        again, _ = rollout.collect([match], NameMap(vector.metadata), [], settings, models, (None, []), random.Random(4),
                                   0, 1, SimpleNamespace(poll=lambda: False), False, extras=extras)
        assert again["full_counts"]["kept_refused"] == 1 and again["decisions"] == 64
    assert seen["kept"][0] == seen["taken"][0] >= 200
    np.testing.assert_array_equal(seen["kept"][1], seen["taken"][1])
    torch.testing.assert_close(seen["kept"][2], seen["taken"][2])
    segments = result["streams"][0]["segments"]
    marks = [(i, t) for i, seg in enumerate(segments) for t in seg.get("taken_up", ())]
    assert len(marks) == 1 and marks[0][1] > 0  # in the middle of a sequence
    i, t = marks[0]
    assert segments[i]["done"][t - 1] and not segments[i]["start"][t]
    for seg in segments:
        out = train_ppo._replay_minibatch(net, [dict(seg, adv=torch.zeros(len(seg["logp"])))], settings, torch.device("cpu"))
        torch.testing.assert_close(out["logp"].detach(), seg["logp"].float(), atol=2e-3, rtol=0)
    # Without the kept memory the replay would not match.
    blank = {k: v for k, v in segments[i].items() if k != "taken_up"}
    out = train_ppo._replay_minibatch(net, [dict(blank, adv=torch.zeros(len(blank["logp"])))], settings, torch.device("cpu"))
    assert (out["logp"].detach() - blank["logp"]).abs()[t:].max() > 2e-3
