import importlib.util

import pytest
import torch

from test_crforge_ppo import _observations, everlight


def test_support_preserves_excluded_logp_and_only_redistributes_supported_mass():
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

    adapter = PlayAdapter(2, support=.125)
    base = torch.tensor([[.625, .25, .125, 0.], [.875, .0625, .0625, 0.]]).log()
    delta = torch.tensor([[0., 2., -1., 1e5], [0., 10., 50., 1e5]], requires_grad=True)
    corrected = adapter.redistribute(base, delta)
    assert corrected[0, -1].item() == base[0, -1].item()
    assert torch.equal(corrected[1], base[1])
    weights = base[0, :3].exp() * delta[0, :3].exp()
    torch.testing.assert_close(corrected[0, :3].exp(), weights / weights.sum())
    corrected.exp().square().sum().backward()
    assert delta.grad.isfinite().all()
    assert not delta.grad[1].any()
    assert delta.grad[0, -1] == 0


def test_support_power_judges_a_sharpened_play_by_the_original_policy():
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter, support_logp

    original = torch.tensor([[.6, .37, .03, 0.]])
    legal = original > 0
    sharp = (original.log() / .3).log_softmax(-1).masked_fill(~legal, torch.finfo(torch.float32).min)
    assert sharp.exp()[0, 2] < .001
    torch.testing.assert_close(support_logp(sharp, .3).exp(), original)
    assert torch.equal(support_logp(sharp, 1.), sharp)
    adapter = PlayAdapter(2, support=.01)
    delta = torch.tensor([[0., 0., 20., 1e5]])
    assert adapter.redistribute(sharp, delta)[0, 2] == sharp[0, 2]  # frozen without the power
    adapter.support_power.fill_(.3)
    out = adapter.redistribute(sharp, delta)
    assert out[0].argmax() == 2 and out[0, 3] == sharp[0, 3]
    torch.testing.assert_close(out.exp().sum(), torch.tensor(1.))
    state = adapter.state_dict()
    del state["support_power"]
    adapter.load_state_dict(state, strict=True)
    assert adapter.support_power == 1.


def test_support_checkpoint_defaults_only_when_key_is_missing():
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

    adapter = PlayAdapter(2, support=.125)
    state = adapter.state_dict()
    assert state["support"] == .125
    restored = PlayAdapter(2)
    restored.load_state_dict(state, strict=True)
    assert restored.support == .125
    del state["support"]
    restored.load_state_dict(state, strict=True)
    assert restored.support.item() == pytest.approx(.01)


def test_full_location_matches_single_cell_under_autocast():
    name = "cr_agent.policy.firstlight_v4.play_adapter"
    assert importlib.util.find_spec(name) is not None
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter, position_features

    with torch.random.fork_rng():
        torch.manual_seed(12)
        adapter = PlayAdapter(11, 7, 5, height=4, width=6).eval()
        for part in ("dec", "candidate", "spatial"):
            getattr(adapter, f"{part}_mean").normal_()
            getattr(adapter, f"{part}_scale").uniform_(.2, 2)
        adapter.scale.fill_(2)
        dec, candidate, spatial = torch.randn(2, 11), torch.randn(2, 7), torch.randn(2, 5, 4, 6)
        cell = torch.arange(24)
        coords = position_features(cell, torch.ones_like(cell, dtype=torch.bool), 4, 6)
        torch.testing.assert_close(coords[6], coords[11], rtol=0, atol=0)
        assert coords[0].argmax() == 0 and coords[6].argmax() == 1
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            actual = adapter.location(dec, candidate, spatial)
            card = adapter.card(dec, candidate[:, None])
        d = (dec - adapter.dec_mean) / adapter.dec_scale
        c = ((candidate - adapter.candidate_mean) / adapter.candidate_scale)[:, None].expand(-1, 24, -1)
        s = (spatial.flatten(2).transpose(1, 2) - adapter.spatial_mean) / adapter.spatial_scale
        features = torch.cat((c, s, coords.expand(2, -1, -1)), dim=-1)
        expected = torch.stack([m.location(features, d[:, None]) for m in adapter.members]).mean(0)
        torch.testing.assert_close(actual.flatten(1), expected * adapter.scale, atol=2e-6, rtol=2e-5)
        assert actual.dtype == card.dtype == torch.float32


@torch.no_grad()
def test_legacy_checkpoint_and_adapter_round_trip(tmp_path, everlight):
    from cr_agent.policy.firstlight_v4.build import load_firstlight_model, load_checkpoint
    from training.crforge_rl.ppo_core import export_policy, first_distribution

    net, bundle = everlight
    assert hasattr(net, "play_adapter")
    from cr_agent.policy.firstlight_v4.play_adapter import PlayAdapter

    assert net.play_adapter is None
    path = tmp_path / "policy.pt"
    export_policy(net, path)
    old = load_checkpoint(path)
    assert "play_adapter" not in old["contract"]
    assert not any(k.startswith("play_adapter.") for k in old["model_state_dict"])
    row = _observations(net, bundle)[0]
    ctx = net(row, net.initial_state(1), validate=False)
    dec = net._decoder_context(net.decoder_initial(ctx.policy_context), ctx.encoded)
    memory = ctx.encoded.candidate_memory
    q, k = net.candidate_query(dec.float()), net.candidate_key(memory.float())
    expected = torch.einsum("bd,bcd->bc", q, k) / net.config.candidate_dim**.5
    torch.testing.assert_close(net.candidate_logits(dec, memory), expected, rtol=0, atol=0)
    base = first_distribution(net, row, ctx, action=torch.tensor([[1, 0, 0]]))
    base.action[:, 1] = base.candidate.argmax(1)
    base = first_distribution(net, row, ctx, action=base.action)
    selected = net._selected_candidate_memory(memory, base.action[:, 1])
    old_loc, old_keys = net._location_logits(dec, selected, ctx.encoded.spatial_memory)
    try:
        net.play_adapter = PlayAdapter(dec.shape[-1], memory.shape[-1], ctx.encoded.spatial_memory.shape[1],
                                       members=2).eval()
        logits, keys = net._location_logits(dec, selected, ctx.encoded.spatial_memory)
        assert torch.equal(logits, old_loc)
        torch.testing.assert_close(keys, old_keys, rtol=0, atol=0)
        torch.testing.assert_close(net.candidate_logits(dec, memory), expected, rtol=0, atol=0)
        result = first_distribution(net, row, ctx, action=base.action)
        assert not torch.equal(result.candidate, base.candidate)
        for key in ("candidate", "location"):
            before, after = getattr(base, key), getattr(result, key)
            excluded = before.exp() < .01
            assert torch.equal(before[excluded], after[excluded])
            torch.testing.assert_close(after.exp().sum(1), torch.ones(1))
        calls = {"card": 0, "location": 0}

        def count(key):
            def hook(*_):
                calls[key] += 1
            return hook

        member = net.play_adapter.members[0]
        card_hook = member.card.register_forward_hook(count("card"))
        location_hook = member.location.c.register_forward_hook(count("location"))
        try:
            native = net.act_after_preselected_act(row, ctx, validate=False)
        finally:
            card_hook.remove()
            location_hook.remove()
        assert calls == dict.fromkeys(calls, net.config.max_micro_actions)
        command = torch.stack((native.actions.gate, native.actions.candidate_index[:, 0],
                               native.actions.target_cell[:, 0].clamp_min(0)), dim=1)
        first = first_distribution(net, row, ctx, action=command)
        index = torch.arange(len(command))
        torch.testing.assert_close(native.action_components.candidate_log_prob[:, 0],
                                   first.candidate[index, command[:, 1]], rtol=0, atol=0)
        torch.testing.assert_close(native.action_components.target_log_prob[:, 0],
                                   torch.where(first.grid, first.location[index, command[:, 2]], 0.),
                                   rtol=0, atol=0)
        greedy = net._decode(row, ctx, sample=False, forced_actions=None, gate_temperature=1.,
                             action_temperature=2., continue_temperature=1., validate=False,
                             preselected_gate=native.actions.gate)
        greedy_command = torch.stack((greedy.actions.gate, greedy.actions.candidate_index[:, 0],
                                      greedy.actions.target_cell[:, 0].clamp_min(0)), dim=1)
        greedy_first = first_distribution(net, row, ctx, action=greedy_command)
        for key, value, column in (("candidate", greedy.action_components.candidate_log_prob, 1),
                                   ("location", greedy.action_components.target_log_prob, 2)):
            if key == "location" and not greedy_first.grid.item():
                continue
            lp = getattr(greedy_first, key)
            assert greedy_command[0, column] == lp.argmax(1)
            torch.testing.assert_close(value[0, 0], (lp / 2).log_softmax(-1)[0, greedy_command[0, column]])
        net.set_ppo_action_temperature(.75)
        net.play_adapter.support.fill_(.0125)
        result = first_distribution(net, row, ctx, action=base.action)
        export_policy(net, path)
        restored = load_firstlight_model(path, bundle=bundle, device="cpu")
        assert restored.ppo_action_temperature == .75
        assert restored.play_adapter.support.item() == pytest.approx(.0125)
        step = first_distribution(restored, row, restored(row, restored.initial_state(1), validate=False),
                                  action=base.action)
        for key in ("gate", "candidate", "location"):
            torch.testing.assert_close(getattr(step, key), getattr(result, key), rtol=0, atol=0)
    finally:
        net.set_ppo_action_temperature(1.)
        net.play_adapter = None
