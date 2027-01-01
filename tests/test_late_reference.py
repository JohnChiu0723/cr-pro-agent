"""Asking the KL reference after collection must give what asking it at every tick gives."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch

from tests.v4_random import random_batch, random_net

ACTORS, ENVS, LENGTHS = 2, 2, (4, 4, 3)
ROUNDS = 2


def _server(anchor, explore, *, bf16=False):
    from training.crforge_rl.inference_server import PolicyServer

    def autocast(device, on):
        return torch.autocast("cpu", torch.bfloat16) if on else nullcontext()

    nets = [random_net(seed) for seed in ((1, 2, 3) if anchor else (1, 2))]
    return PolicyServer(nets[0], nets[1], {"actors": ACTORS, "envs": ENVS, "bf16": bf16, "explore": explore},
                        torch.device("cpu"), autocast, None, anchor=nets[2] if anchor else None)


def _play(server, *, late, number):
    """One iteration of every battle; the learner is alone or meets the fixed opponent."""
    from cr_agent.policy.firstlight_v4.tensors import _map_tensors, concatenate_padded_tensor_records
    from training.crforge_rl.inference_server import EVERLIGHT, LEARNER, Request
    from training.crforge_rl.styles import SELF

    server.start_iteration(number, [])
    steps = sum(LENGTHS)
    seen = {}
    for t in range(steps):
        requests = []
        for actor in range(ACTORS):
            # Boards of different widths, so that padding is part of the comparison.
            rows = [random_batch(1, groups=2 + env, children=3 + t % 3, seed=1000 * number + 100 * t + 10 * actor + env + side)
                    for env in range(ENVS) for side in (0, 5)]
            fresh = np.array([(number == 0 and t == 0) or (env == 1 and t == 5) for env in range(ENVS) for _ in range(2)])
            requests.append((actor, Request(
                _map_tensors(concatenate_padded_tensor_records(tuple(rows)), lambda x: x.numpy()),
                np.repeat(np.arange(ENVS), 2), np.tile([0, 1], ENVS), np.tile([LEARNER, EVERLIGHT], ENVS),
                fresh, np.zeros(2 * ENVS, dtype=bool), [SELF] * (2 * ENVS), not late,
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))))
            for env in range(ENVS):
                seen.setdefault((actor, env), []).append([rows[2 * env], bool(fresh[2 * env])])
        for actor, reply in enumerate(server.answer(requests)):
            for env in range(ENVS):
                seen[actor, env][t] += [torch.from_numpy(reply.packed[2 * env, :3].copy()),
                                        None if late else torch.from_numpy(reply.reference[env].copy())]
    streams = []
    for key in sorted(seen):
        segments, at = [], 0
        for n in LENGTHS:
            obs, start, action, reference = zip(*seen[key][at:at + n])
            segments.append({"obs": concatenate_padded_tensor_records(obs), "start": torch.tensor(start),
                             "action": torch.stack(action)} | ({} if late else {"reference": torch.stack(reference)}))
            at += n
        streams.append({"segments": segments})
    return streams


@pytest.mark.parametrize("anchor,explore", [(True, None), (True, (1.5, 2.)), (False, None)])
@pytest.mark.parametrize("block", [1, 16, 1024])
def test_reference_after_collection_matches_every_tick(anchor, explore, block):
    server = _server(anchor, explore)
    for number in range(ROUNDS):  # The second round goes on from the memories of the first.
        streams = _play(server, late=False, number=number)
        after = server.hidden[server.references].clone(), server.cell[server.references].clone()
        expected = [seg.pop("reference") for stream in streams for seg in stream["segments"]]
        server.add_reference(streams, block=block)
        actual = [seg["reference"] for stream in streams for seg in stream["segments"]]
        for one, other in zip(actual, expected, strict=True):
            assert torch.equal(one > -1e30, other > -1e30)
            torch.testing.assert_close(one, other, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(server.hidden[server.references], after[0], rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(server.cell[server.references], after[1], rtol=1e-3, atol=1e-4)


def test_no_pass_is_larger_than_a_block(monkeypatch):
    # 960 battles used to go into one pass of 30,720 rows, which does not fit on the graphics card.
    server, sizes = _server(True, None), []
    streams = _play(server, late=True, number=0)
    encode = server.anchor.encode_observation
    monkeypatch.setattr(server.anchor, "encode_observation",
                        lambda obs, **kw: sizes.append(obs.batch_size) or encode(obs, **kw))
    server.add_reference(streams, block=8)
    assert max(sizes) <= 8 and sum(sizes) == ACTORS * ENVS * sum(LENGTHS)


def test_late_reference_plays_the_same_battle_with_fewer_network_calls():
    from training.crforge_rl import inference_server

    calls = []
    run = inference_server.PolicyServer._run

    def counted(self, net, *args, **kwargs):
        calls.append(net)
        return run(self, net, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inference_server.PolicyServer, "_run", counted)
        for late in (False, True):
            server, calls[:] = _server(True, None), []
            _play(server, late=late, number=0)
            assert len(calls) == sum(LENGTHS) * (2 if late else 3)
            assert late == (server.anchor not in calls)


def test_late_reference_refuses_battles_taken_up_again():
    server = _server(False, None)
    streams = _play(server, late=True, number=0)
    streams[0]["segments"][0]["taken_up"] = {1: None}
    with pytest.raises(ValueError, match="taken up"):
        server.add_reference(streams)
    with pytest.raises(ValueError, match="every battle"):
        server.add_reference(streams[1:])


@pytest.mark.parametrize("extra", [[], ["--actor-device", "server", "--late-lead", ".2", "0"]])
def test_late_reference_command_line(extra, tmp_path, capsys):
    from training.crforge_rl.train_ppo import main

    base = tmp_path / "base.pt"
    base.touch()
    with pytest.raises(SystemExit):
        main(["--base", str(base), "--late-reference", *extra])
    assert "--late-reference needs" in capsys.readouterr().err
