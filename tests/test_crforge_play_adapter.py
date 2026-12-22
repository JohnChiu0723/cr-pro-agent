import importlib.util

import torch

from test_crforge_ppo import _observations, everlight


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
    base = first_distribution(net, row, ctx)
    selected = net._selected_candidate_memory(memory, base.action[:, 1])
    old_loc, old_keys = net._location_logits(dec, selected, ctx.encoded.spatial_memory)
    try:
        net.play_adapter = PlayAdapter(dec.shape[-1], memory.shape[-1], ctx.encoded.spatial_memory.shape[1],
                                       members=2).eval()
        logits, keys = net._location_logits(dec, selected, ctx.encoded.spatial_memory)
        assert not torch.equal(logits, old_loc)
        torch.testing.assert_close(keys, old_keys, rtol=0, atol=0)
        result = first_distribution(net, row, ctx, action=base.action)
        assert not torch.equal(result.candidate, base.candidate)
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
                                   first.candidate[index, command[:, 1]])
        torch.testing.assert_close(native.action_components.target_log_prob[:, 0],
                                   torch.where(first.grid, first.location[index, command[:, 2]], 0.))
        net.set_ppo_action_temperature(.75)
        export_policy(net, path)
        restored = load_firstlight_model(path, bundle=bundle, device="cpu")
        assert restored.ppo_action_temperature == .75
        step = first_distribution(restored, row, restored(row, restored.initial_state(1), validate=False),
                                  action=base.action)
        for key in ("gate", "candidate", "location"):
            torch.testing.assert_close(getattr(step, key), getattr(result, key), rtol=0, atol=0)
    finally:
        net.set_ppo_action_temperature(1.)
        net.play_adapter = None
