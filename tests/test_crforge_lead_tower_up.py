from types import SimpleNamespace

import pytest
import torch

from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_v4.config import ModelConfigV4, TOWER_FEATURE_NAMES
from cr_agent.policy.firstlight_v4.tensors import concatenate_padded_tensor_records
from cr_agent.state.schemas import TowerState
from test_decision_trace import _state
from training.crforge_rl import inference_server
from training.crforge_rl.inference_server import PolicyServer, lead_tower_up
from training.crforge_rl.train_ppo import _parser, main

COLUMNS = [TOWER_FEATURE_NAMES.index(n) for n in
           ("hitpoints_ratio", "active", "hitpoints_over_5000", "max_hitpoints_over_5000")]
DOWN, HURT = TowerState(0., 0.), TowerState(1800., .5)


def _obs(elapsed, *down):
    towers = {f"{side}_{lane}": HURT for side in ("ally", "enemy") for lane in ("left", "right")}
    adapter = FirstLightAdapter(ModelConfigV4(), {"knight": 4}, tuple(range(30)))
    return adapter.encode(_state(elapsed_s=elapsed, full_view=True, towers=towers | dict.fromkeys(down, DOWN)))[0]


@pytest.mark.parametrize("elapsed,down,row", [
    (145., ("enemy_left",), 4),
    (179.75, ("enemy_right",), 5),
    (160., ("enemy_left", "enemy_right", "ally_left"), 4),
    (144.75, ("enemy_left",), None),
    (180., ("enemy_left",), None),
    (160., (), None),
    (160., ("ally_left",), None),
    (160., ("enemy_left", "ally_right"), None),
    (160., ("enemy_left", "enemy_right"), None),
])
def test_only_the_fallen_tower_of_a_late_one_tower_lead_changes(elapsed, down, row):
    obs = _obs(elapsed, *down)
    before = obs.towers.features.clone()
    shown = lead_tower_up(obs).towers.features
    assert torch.equal(obs.towers.features, before)  # the learner still sees the truth
    if row is not None:
        full = 3052 / 5000 if len(down) == 3 else 3600 / 5000
        before[0, row, COLUMNS] = torch.tensor([1., 1., full, full])
    torch.testing.assert_close(shown, before)


def test_rows_of_one_batch_are_judged_alone():
    batch = concatenate_padded_tensor_records((_obs(100., "enemy_left"), _obs(160., "enemy_left"), _obs(160.)))
    changed = (lead_tower_up(batch).towers.features != batch.towers.features).flatten(1).any(1)
    assert changed.tolist() == [False, True, False]


@pytest.mark.parametrize("on", [False, True])
def test_only_the_anchor_is_shown_the_tower(on):
    net = SimpleNamespace(initial_state=lambda n, device: SimpleNamespace(hidden=torch.zeros(n, 1), cell=torch.zeros(n, 1)))
    settings = {"bf16": False, "envs": 1, "actors": 1, "anchor_lead_tower_up": on}
    server = PolicyServer(net, net, settings, torch.device("cpu"), None, None, anchor=net)
    obs = _obs(160., "enemy_left")
    assert (server.anchor_sees(obs) is obs) is not on


def test_the_switch_needs_an_anchor(capsys):
    assert _parser().parse_args([]).anchor_lead_tower_up is False
    with pytest.raises(SystemExit):
        main(["--anchor-lead-tower-up"])
    assert "needs --anchor" in capsys.readouterr().err
