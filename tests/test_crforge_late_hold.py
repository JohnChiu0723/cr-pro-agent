"""The learner kept from playing at late leads, and the pull that still works where it has given up a choice."""

import random
from types import SimpleNamespace

import pytest
import torch

from training.crforge_rl import rollout
from training.crforge_rl.ppo_core import reference_kl
from training.crforge_rl.rollout import Match
from training.crforge_rl.sim_policy import WAIT
from training.crforge_rl.train_ppo import _build_settings, _parser, main

TINY = torch.finfo(torch.float32).min


def _match(tick, lead=True):
    m = object.__new__(Match)
    m.seat, m.hold_until, m.held = 0, None, False
    m.vector = SimpleNamespace(schema=SimpleNamespace(field=lambda own, name: m.tick), observations={(0, 0): None})
    m.tick, m.leads_late = tick, lambda: lead and m.tick < 3600
    return m


def test_the_hold_is_drawn_once_and_ends_by_itself():
    m, rng = _match(3000), random.Random(1)
    held = []
    for m.tick in range(3000, 3600, 5):
        m.hold(rng, 1., 5., 5.)
        held.append(m.held)
    assert held == [True] * 20 + [False] * 100


def test_no_hold_without_a_lead_or_outside_the_share():
    m = _match(3000, lead=False)
    m.hold(random.Random(1), 1., 5., 5.)
    assert not m.held and m.hold_until is None  # still to be drawn once it leads
    drawn = []
    rng = random.Random(1)
    for _ in range(1000):
        m = _match(3000)
        m.hold(rng, .3, 5., 20.)
        drawn.append(m.held)
    assert .25 < sum(drawn) / 1000 < .35


@pytest.mark.parametrize("held,seat,played", [(False, 0, True), (True, 0, False), (True, 1, True)])
def test_a_held_play_becomes_a_wait_outside_the_policy_loss(monkeypatch, held, seat, played):
    monkeypatch.setattr(rollout, "encode_play", lambda slot, x, y: 7)
    monkeypatch.setattr(rollout, "project_play", lambda proposed, mask, stats: proposed)
    told = []
    adapter = SimpleNamespace(remember_wait=lambda: told.append("wait"), remember_action=lambda *a: told.append("play"))
    vector = SimpleNamespace(schema=SimpleNamespace(field=lambda own, name: 0), observations={(0, 0): None}, masks={(0, 0): None}, actions={})
    zero = torch.zeros((1, 1), dtype=torch.long)
    batch = SimpleNamespace(candidates=SimpleNamespace(native_hand_slot=zero, ability_vocab_id=zero, visible_card_vocab_id=zero, effective_form=zero))
    m = SimpleNamespace(vector=vector, memory=[SimpleNamespace(adapter=adapter)], held=held, seat=seat)
    valid, legal = rollout._commands([(m, 0, batch)], [[1, 0, 5, 1, 1]], None)
    assert (vector.actions[0, 0] != WAIT, valid, legal, told) == (played, [played], [True], ["play" if played else "wait"])


def _step(gate_logit, card_logits):
    gate = torch.log_softmax(torch.stack((torch.zeros(()), gate_logit)), 0)[None]
    return SimpleNamespace(gate=gate, candidate=torch.log_softmax(card_logits, 0)[None], location=torch.log(torch.tensor([[.5, .5]])),
                           action=torch.tensor([[1, 0, 0]]), grid=torch.tensor([True]))


def _pull(student, forward, cards=(0., 0.)):
    logit, card = torch.tensor(student, requires_grad=True), torch.tensor(cards, requires_grad=True)
    step, teacher = _step(logit, card), _step(torch.tensor(3.), torch.tensor([0., 0.]))
    loss = reference_kl(step, teacher.gate, teacher.candidate, teacher.location, step.candidate[:, 0].detach(), forward=forward)
    loss.sum().backward()
    return loss.item(), logit.grad.item()


def test_the_forward_direction_still_pulls_where_the_learner_never_plays():
    assert abs(_pull(-7., False)[1]) < .02  # why the learner stayed at zero after a long wait
    assert _pull(-7., True)[1] < -.9
    for forward in (False, True):
        assert _pull(3., forward)[0] == pytest.approx(0, abs=1e-6) and _pull(3., forward)[1] == pytest.approx(0, abs=1e-6)


def test_masked_choices_stay_finite():
    step, teacher = _step(torch.tensor(0.), torch.tensor([0., TINY])), _step(torch.tensor(0.), torch.tensor([0., TINY]))
    for one in (step, teacher):
        one.candidate = torch.tensor([[0., TINY]])
    assert reference_kl(step, teacher.gate, teacher.candidate, teacher.location, step.candidate[:, 0], forward=True).item() == 0


def test_options_reach_the_settings_and_are_checked(capsys):
    assert _build_settings(_parser().parse_args([]))["late_hold"] is None
    assert not _build_settings(_parser().parse_args([]))["anchor_forward"]
    s = _build_settings(_parser().parse_args("--late-hold 0.5 3 20 --anchor-forward".split()))
    assert s["late_hold"] == [.5, 3., 20.] and s["anchor_forward"]
    for bad in ("0 3 20", "0.5 20 3", "0.5 3 40"):
        with pytest.raises(SystemExit):
            main(f"--late-hold {bad}".split())
        assert "--late-hold" in capsys.readouterr().err
