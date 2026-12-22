from dataclasses import replace
from pathlib import Path

import torch

from training.crforge_rl.adapter import Features, _extract_chunk, cross_validate, game_folds


def test_game_folds_keep_whole_games_and_distinguish_directories():
    games = [(Path(run), i) for run in ("a", "b") for i in range(3)] * 3
    folds = game_folds(games, seed=17)
    assert folds.unique().tolist() == list(range(5))
    assert folds.tolist() == game_folds(games, seed=17).tolist()
    assert all(folds[i] == folds[i + 6] == folds[i + 12] for i in range(6))
    for fold in range(5):
        train = {game for game, f in zip(games, folds) if f != fold}
        held = {game for game, f in zip(games, folds) if f == fold}
        assert train and held and not train & held


def test_cross_validated_adapter_improves_synthetic_play_choices():
    games = [(Path("synthetic"), i) for i in range(10) for _ in range(2)]
    n = len(games)
    data = Features(
        games=games,
        counts=torch.full((n,), 4),
        pair=torch.arange(2 * n).repeat_interleave(2),
        dec=torch.zeros(n, 2, dtype=torch.float16),
        candidate=torch.tensor([[-1.], [1.]], dtype=torch.float16).repeat(n, 1),
        spatial=torch.tensor([[-1.], [1.]], dtype=torch.float16).repeat(2 * n, 1),
        cell=torch.tensor([0, 18]).repeat(2 * n),
        grid=torch.ones(4 * n, dtype=torch.bool),
        logp=torch.zeros(4 * n),
        q=torch.tensor([-1., -.5, .5, 1.]).repeat(n),
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        scale, rows, fallback = cross_validate(
            data, device=torch.device("cpu"), seed=3, members=1, epochs=15, scales=[1., 4.],
        )
    finally:
        torch.set_num_threads(threads)
    best = next(row for row in rows if row["scale"] == scale)
    assert best["states"] == n
    assert best["games"] == 10
    assert best["improvement_mean"] > .35
    assert 0. <= best["improvement_se"] < .1
    assert not fallback


@torch.no_grad()
def test_frozen_extraction_matches_first_distribution():
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
    from cr_agent.policy.firstlight_v4.tensors import TARGET_NONE
    from cr_agent.state.schemas import CardSlot, CycleState, ElixirInterval, GameState
    from training.crforge_rl.distill import Example
    from training.crforge_rl.ppo_core import first_distribution
    from training.crforge_rl.sim_policy import BatchedFirstLight

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        weights = Path(__file__).resolve().parents[1] / "models/firstlight/everlight.pt"
        bundle = load_catalog_bundle()
        net = load_firstlight_model(weights, bundle=bundle, device=device)
        encoder = BatchedFirstLight(net, bundle)._new_seat().adapter
        state = GameState(elapsed_s=15., phase=1, own_elixir=8., opponent_elixir=ElixirInterval(4., 4.),
                          opponent_cycle=CycleState((), (), None, (), 8, {}, (), ()),
                          hand=(CardSlot(0, "giant", 5, True), CardSlot(1, "knight", 3, True),
                                CardSlot(2, None, 0, False), CardSlot(3, None, 0, False)))
        encoder.note_time(state)
        obs = encoder.encode(state)[0]
        initial = net.initial_state(1)
        ctx = net(obs, initial, validate=False)
        draft = first_distribution(net, obs, ctx, action=torch.tensor([[1, 0, 0]]))
        c0, c1 = draft.candidate[0].topk(2).indices.tolist()
        chosen = first_distribution(net, obs, ctx, action=torch.tensor([[1, c0, 0]]))
        assert chosen.grid.item()
        a, b = chosen.location[0].topk(2).indices.tolist()

        # A legal no-grid candidate with an empty placement mask exercises the
        # native categorical's fallback while still gathering spatial at xy.
        mode = obs.candidates.target_mode.clone()
        placement = obs.candidates.placement.clone()
        mode[:, c1] = TARGET_NONE
        placement[:, c1] = False
        no_grid = replace(obs, candidates=replace(obs.candidates, target_mode=mode, placement=placement))
        actions = (torch.tensor([[1, c0, a], [1, c0, b]]), torch.tensor([[1, c1, b]]))
        examples = [Example((weights.parent, i), row, initial, cmd, torch.zeros(len(cmd)), 0.)
                    for i, (row, cmd) in enumerate(zip((obs, no_grid), actions))]
        cache = _extract_chunk(net, examples, device)
        assert cache["pair"].tolist() == [0, 0, 1]
        assert cache["grid"].tolist() == [True, True, False]

        lp, spatial = [], []
        for ex in examples:
            ctx = net(ex.obs, ex.initial, validate=False)
            for action in ex.actions:
                result = first_distribution(net, ex.obs, ctx, action=action[None])
                lp.append(result.log_prob[0] - result.gate[0, 1])
                if not result.grid.item():
                    assert result.location[0, 0] == 0 and result.location[0, 1:].exp().sum() == 0
                spatial.append(ctx.encoded.spatial_memory[0].flatten(1)[:, action[2]])
        torch.testing.assert_close(cache["logp"], torch.stack(lp), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache["spatial"].float(), torch.stack(spatial), atol=2e-3, rtol=1e-3)
    finally:
        torch.set_num_threads(threads)
