from types import SimpleNamespace

import pytest
import torch

from cr_agent.policy.firstlight_v4 import advice as ad
from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter
from training.crforge_rl import advise
from training.crforge_rl.pool import NEVER, Recorder, pack_features, round_record, unpack_features
from training.crforge_rl.ppo_core import MAX_TOKENS, TOKEN_DIM, gae
from training.crforge_rl.versions import VersionRouter

DECK = [5, 7, 12]


def test_tilt_keeps_the_mass_and_what_the_policy_rules_out():
    logp = torch.tensor([[.6, .3, .0995, .0005], [.97, .01, .01, .01]]).log()
    score = torch.tensor([[0., 1., 2., 50.], [0., 90., 0., 0.]])
    out = ad.tilt(logp, score, 3.)
    torch.testing.assert_close(out.exp().sum(1), torch.ones(2))
    assert out[0, 3] == logp[0, 3]
    torch.testing.assert_close(out[0, 1] - out[0, 0], logp[0, 1] - logp[0, 0] + 1.)
    # The favourite's own share pulls the average along, so a step of the odds stays within twice the limit.
    assert 0. < float(out[1, 1] - out[1, 0] - logp[1, 1] + logp[1, 0]) <= 6.
    assert torch.equal(ad.tilt(logp, torch.zeros_like(score), 3.)[0, 3:], logp[0, 3:])
    torch.testing.assert_close(ad.tilt(logp, torch.zeros_like(score), 3.), logp)
    rows = torch.tensor([True, False])
    assert torch.equal(ad.tilt(logp, score, 3., rows)[1], logp[1])


def _batch(rows, cells=(4, 3)):
    generator = torch.Generator().manual_seed(rows)
    units, cards, scalars = 5, 4, len(ad.MATCH_SCALAR_NAMES)
    rand = lambda *shape: torch.rand(shape, generator=generator)
    batch = SimpleNamespace(
        match_scalars=rand(rows, scalars), explicit_spatial_planes=torch.zeros(rows, 1, *cells),
        towers=SimpleNamespace(features=rand(rows, 6, len(ad.TOWER_FEATURE_NAMES))),
        groups=SimpleNamespace(owner_type=(rand(rows, units) > .5).long(), mask=rand(rows, units) > .3,
                               position=rand(rows, units, 2) * torch.tensor([cells[1], cells[0]]),
                               child_type=torch.zeros(rows, units, dtype=torch.long)),
        candidates=SimpleNamespace(visible_card_vocab_id=torch.tensor([[5, 7, 12, 99]]).expand(rows, -1),
                                   mask=torch.ones(rows, cards, dtype=torch.bool)))
    encoded = SimpleNamespace(
        candidate_memory=rand(rows, cards, 6), spatial_memory=rand(rows, 7, *cells),
        **{name: rand(rows, 2) for name in ("scene_state", "spatial_summary", "scalar_summary", "event_summary",
                                            "previous_action_summary", "candidate_summary")})
    return batch, encoded


def _advice(seed, strength=1.):
    torch.manual_seed(seed)
    made = ad.Advice(DECK, 12, 6, 7, (2., 8., 8.))
    for part in (made.when, made.which, made.where):
        torch.nn.init.normal_(part.weight, std=.3)
        part.strength.fill_(strength)
    return made


@torch.no_grad()
def test_corrections_add_up_and_a_router_gives_each_row_its_own():
    batch, encoded = _batch(6)
    assert ad.facts(ad.moment(batch, torch.zeros(6)), torch.tensor(DECK)).shape == (6, ad.width(3))
    gate = torch.tensor([[0., -1.]] * 5 + [[0., -20.]]).log_softmax(1)
    cards, tiles = torch.randn(6, 4).log_softmax(1), torch.randn(6, 12).log_softmax(1)
    plain, once = PlayAdapter(2), PlayAdapter(2)
    once.add_advice(_advice(1))
    twice = PlayAdapter(**once.settings)
    twice.load_state_dict(once.state_dict())
    twice.add_advice(_advice(2))
    copy = PlayAdapter(**twice.settings)
    copy.load_state_dict(twice.state_dict())
    everyone = torch.ones(6, dtype=torch.bool)

    def results(adapter):
        return (adapter.advise_gate(batch, encoded, gate), adapter.advise_card(cards, encoded.candidate_memory),
                adapter.advise_tile(tiles, encoded.spatial_memory, everyone))

    before, first, second = results(plain), results(once), results(twice)
    assert before[0] is gate and before[1] is cards and before[2] is tiles
    for a, b, c, d in zip(before, first, second, results(copy)):
        assert not torch.allclose(a[:5], b[:5]) and not torch.allclose(b[:5], c[:5])
        assert torch.equal(c, d)
    assert torch.equal(second[0][5], gate[5])  # Playing now is all but ruled out.
    router = VersionRouter([plain, once, twice])
    order = [2, 0, 1, 1, 0, 2]
    router.route(order)
    for part, routed in enumerate(results(router)):
        expected = torch.stack([(before, first, second)[version][part][row] for row, version in enumerate(order)])
        torch.testing.assert_close(routed, expected)


def test_critic_input_and_advantages_survive_the_record():
    torch.manual_seed(0)
    lengths, size = (7, 4), 24 + MAX_TOKENS * TOKEN_DIM
    streams = []
    for length in lengths:
        features = torch.zeros(length, size)
        features[:, :24] = torch.randn(length, 24)
        features[:, 24:24 + 3 * TOKEN_DIM] = 1.5
        streams.append({"bootstrap": None if length == 4 else torch.ones(size), "segments": [{
            "features": features, "action": torch.zeros(length, 3, dtype=torch.long), "logp": torch.zeros(length),
            "gate": torch.full((length,), .5), "candidate_logp": torch.zeros(length), "reward": torch.randn(length),
            "done": torch.arange(length) == 3, "valid": torch.ones(length, dtype=torch.bool)}]})
    whole = torch.cat([s["segments"][0]["features"] for s in streams])
    assert torch.equal(unpack_features(pack_features(whole)), whole)
    views = {"stream": torch.tensor([0, 1]).short(), "number": torch.tensor([6, 0]).short(),
             "action": torch.zeros(2, 3).short()}
    record = round_record(streams, views)
    assert record["views"]["row"].tolist() == [6, 7]

    class Value(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x[:, :24]).squeeze(-1)

    critic = Value(24, 1)
    found = advise.advantages(record, critic, .999, (.95, 1.))
    at = 0
    for stream, length in zip(streams, lengths):
        segment = stream["segments"][0]
        with torch.no_grad():
            values = critic(segment["features"])
            after = 0. if stream["bootstrap"] is None else float(critic(stream["bootstrap"][None]))
        for row, lam in enumerate((.95, 1.)):
            expected, _ = gae(segment["reward"], values, segment["done"], after, gamma=.999, lam=lam)
            torch.testing.assert_close(found[row, at:at + length].float(), expected, atol=1e-5, rtol=1e-4)
        at += length
    with pytest.raises(RuntimeError, match="do not belong"):
        round_record(streams, views | {"action": torch.ones(2, 3).short()})


def test_recorder_keeps_plays_and_open_decisions_in_order():
    batch, encoded = _batch(4)
    batch.groups.owner_type = batch.groups.owner_type
    location = torch.randn(4, 576).log_softmax(1)
    encoded.spatial_memory = torch.rand(4, 7, 32, 18)
    worst = int(location[2].argmin())
    step = SimpleNamespace(
        action=torch.tensor([[0, 1, 5], [1, 2, 3], [1, 0, worst], [0, 0, 0]]),
        gate=torch.tensor([[.5, .5], [.5, .5], [.9999, .0001], [.99995, .00005]]).log(),
        candidate=torch.randn(4, 4).log_softmax(1), location=location)
    recorder = Recorder(9, reversed(DECK), "cpu")
    recorder.start()
    learns = torch.tensor([True, False, True, True])
    for _ in range(2):
        recorder.add(batch, encoded, step, learns, torch.tensor([4, 8, 2]))
    views = recorder.take()
    # Row 1 is an opponent's and row 3 a wait that was never in doubt.
    assert views["stream"].tolist() == [4, 8, 4, 8] and views["number"].tolist() == [0, 0, 1, 1]
    assert views["action"][:, 0].tolist() == [0, 1, 0, 1]
    assert views["card_logp"].shape == (2, 8) and (views["card_logp"][:, 4:] == NEVER).all()
    assert worst in views["tile"][0].tolist()
    torch.testing.assert_close(views["tile_logp"][0, -1], location[2, worst])
    x = encoded.spatial_memory[2].flatten(1)[:, worst]
    torch.testing.assert_close(views["tile_memory"][0, -1].float(), x, atol=1e-3, rtol=1e-3)


def _round(seed, rows=600):
    """Playing is good when fact 0 is high, card and tile are good when their first number is high."""
    g = torch.Generator().manual_seed(seed)
    moments, chance = torch.randn(rows, 9, generator=g), torch.full((rows,), .5).double()
    played = torch.rand(rows, generator=g) < .5
    n = int(played.sum())
    made = SimpleNamespace(played=played, chance=chance, moments=moments)
    worth = torch.where(played, 1., -1.) * moments[:, 0]
    for part, options, size in (("card", 4, 5), ("tile", 6, 3)):
        memory, logp = torch.randn(n, options, size, generator=g), torch.randn(n, options, generator=g).log_softmax(1)
        chosen = torch.multinomial(logp.exp(), 1, generator=g)[:, 0]
        setattr(made, part, chosen), setattr(made, f"{part}_logp", logp), setattr(made, f"{part}_memory", memory)
        setattr(made, f"{part}_taken", logp.gather(1, chosen[:, None])[:, 0].double())
        worth[played] += memory[torch.arange(n), chosen, 0]
    made.advantage = (.3 * worth + torch.randn(rows, generator=g)).double().expand(len(advise.LAMS), -1)
    return made


def test_fit_finds_what_paid_off_and_proves_it_on_rounds_left_out():
    fit = advise.Fit([_round(seed) for seed in range(6)], (1., 1.))
    assert (fit.solve("when")[1:].argmax(), fit.solve("which").argmax(), fit.solve("where").argmax()) == (0, 0, 0)
    for part in advise.PARTS:
        (_, gains, moved, _), = fit.judge(part, [(1., 4.)])
        assert all(mean > 3 * error for mean, error in gains) and moved > 0
    nothing = [_round(seed) for seed in range(6)]
    for r in nothing:
        r.advantage = r.advantage[:, torch.randperm(600)]
    fit = advise.Fit(nothing, (1., 1.))
    for part in advise.PARTS:
        (_, gains, _, _), = fit.judge(part, [(1., 4.)])
        assert all(mean < 3 * error for mean, error in gains)
