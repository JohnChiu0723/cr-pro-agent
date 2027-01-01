"""FirstLight V4 決策。純模型輸出原樣交給 Humanizer。

V4 LSTM 每步代表 5 個原生 tick（250 ms，4 Hz）。感知仍逐幀更新；
未到下一個決策格點就回 wait，不組張量或推進 hidden state。
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path

from cr_agent.policy.firstlight_adapter import FirstLightAdapter
from cr_agent.policy.firstlight_v4.tensors import RecurrentPolicyStateV4
from cr_agent.state.schemas import ActionCommand, GameState, wait_action
from cr_agent.state.tables import Catalog


class FirstLightPolicy:
    """temperature <= 0 時，對合法遮罩後的動作 logits 做 argmax。"""

    policy_tick_hz = 4.0

    def __init__(self, net, bundle: dict, catalog: Catalog | None = None, *, temperature: float = 0.0) -> None:
        self.net = net
        self.bundle = bundle
        self.catalog = catalog
        self.temperature = float(temperature)
        self.device = next(net.parameters()).device
        self.adapter = FirstLightAdapter(
            net.config,
            dict(bundle.get("name_to_vocab") or {}),
            tuple(int(value) for value in bundle["raw_card_ids"]),
            catalog,
        )
        self._recurrent = net.initial_state(1, device=self.device)
        self._graphs: dict[tuple, object] = {}
        self._graphs_disabled = False
        self._hold: RecurrentPolicyStateV4 | None = None
        self.has_20_tick_delay = int(getattr(net.config, "card_runtime_feature_dim", 16)) >= 21
        self._next_policy_s: float | None = None
        self.policy_steps = 0
        self.last_decision: dict[str, float | int | str | None] = {}
        self.rollout_sink: list | None = None
        # 訓練時沒有進化卡的模型，看到自己手上標成進化的牌會一直留著不出。開了就當普通版給它看。
        self.plain_own_hand = False
        # 預設關閉的逐幀決策追蹤。只有 trace_enabled 時才填 last_trace。
        self.trace_enabled = False
        self.last_trace: dict = {}
        self._last_backend = ""

    @classmethod
    def load(
        cls,
        path: str,
        catalog: Catalog | None = None,
        device: str | None = None,
        *,
        bundle_path: str | None = None,
        temperature: float = 0.0,
        lead_tower_up: bool = False,
        plain_own_hand: bool = False,
    ):
        from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

        bundle = load_catalog_bundle(bundle_path)
        net = load_firstlight_model(path, bundle=bundle, device=device)
        policy = cls(net, bundle, catalog, temperature=temperature)
        policy.adapter.lead_tower_up = lead_tower_up
        policy.plain_own_hand = plain_own_hand
        policy._warmup()
        return policy

    def _warmup(self) -> None:
        from cr_agent.estimator.card_cycle import empty_cycle
        from cr_agent.state.schemas import CardSlot, ElixirInterval

        hand = tuple(CardSlot(index, None, 0, False) for index in range(4))
        blank = GameState(
            elapsed_s=0.0,
            phase=1,
            own_elixir=5.0,
            hand=hand,
            opponent_elixir=ElixirInterval(0.0, 10.0),
            opponent_cycle=empty_cycle(),
            screen="battle",
        )
        self.choose(blank)
        self._reset_memory()

    def _reset_memory(self) -> None:
        self.adapter.reset()
        self._recurrent = self.net.initial_state(1, device=self.device)
        self._next_policy_s = None

    def reset_match(self) -> None:
        """清除節拍和記憶；非戰鬥的呼叫者可重設而不用呼叫 choose。"""
        self._reset_memory()
        if self.trace_enabled:
            self.last_trace = {
                "inferred": False,
                "reason": "non_battle",
                "policy_steps": self.policy_steps,
            }

    def not_played(self) -> None:
        """剛選的動作沒有送出去。下一步不能告訴模型它已經出過。"""
        self.adapter.remember_wait()

    def hidden_abs_sum(self) -> float:
        state = self._recurrent
        return float(state.hidden.detach().abs().sum().item() + state.cell.detach().abs().sum().item())

    def choose(self, state: GameState):
        if state.screen != "battle":
            self.reset_match()
            return wait_action()
        # 重設優先於節拍；記住看到的最新戰鬥幀，而非僅記住推論幀。
        elapsed = float(state.elapsed_s)
        if elapsed < self.adapter.last_t or self.adapter.needs_reset(state):
            self._reset_memory()
        self.adapter.note_time(state)
        due = self._next_policy_s
        if due is not None and elapsed + 1e-9 < due:
            if self.trace_enabled:
                self.last_trace = {
                    "inferred": False,
                    "reason": "policy_clock",
                    "policy_steps": self.policy_steps,
                }
            return ActionCommand("wait", reason="policy_clock")
        import torch

        batch, plan = self.adapter.encode(_plain_hand(state) if self.plain_own_hand else state)
        prior = None
        if self.rollout_sink is not None:
            prior = RecurrentPolicyStateV4(
                hidden=self._recurrent.hidden.detach().float().cpu().clone(),
                cell=self._recurrent.cell.detach().float().cpu().clone(),
            )
        self.net.eval()
        try:
            with torch.inference_mode():
                output = self._act(batch)
                self._keep_state(output.next_state)
        except Exception as exc:
            if self.trace_enabled:
                self.last_trace = {
                    "inferred": False,
                    "reason": "exception",
                    "exception": f"{type(exc).__name__}: {exc}",
                    "policy_steps": self.policy_steps,
                }
            raise
        # 正常延遲保留原格點，避免 160 ms 幀距把週期推成 320 ms。
        # 已錯過整個格點就從當前幀重新定錨，不補跑。
        period = 1.0 / float(self.policy_tick_hz)
        self._next_policy_s = (elapsed if due is None or elapsed + 1e-9 >= due + period else due) + period
        self.policy_steps += 1
        self._remember_decision(output, plan)
        command = self.adapter.command_from(output, plan)
        if self.trace_enabled:
            self.last_trace = self._decision_trace(batch, output, command)
        if prior is not None:
            self._stash_rollout(batch, output, prior)
        return command

    def clear_execution_cache(self) -> None:
        """權重更新後，之前擷取的 CUDA Graph 還指著舊參數。"""

        self._graphs.clear()
        refresh = getattr(self.net, "refresh_rollout_static_memory", None)
        if refresh is not None:
            self.net.eval()
            refresh()

    def _stash_rollout(self, batch, output, prior) -> None:
        import torch

        sink = self.rollout_sink
        if sink is None:
            return
        sink.append(
            {
                "batch": batch.detach().to_storage("cpu", float_dtype=torch.float32),
                "action": output.actions.detach().to_storage("cpu", float_dtype=None),
                "old_log_prob": float(output.log_prob.detach().float().reshape(-1)[0].cpu()),
                "state": prior,
            }
        )

    def _keep_state(self, nxt) -> None:
        import torch

        if self._hold is None or tuple(self._hold.hidden.shape) != tuple(nxt.hidden.shape):
            with torch.inference_mode(False):
                self._hold = RecurrentPolicyStateV4(
                    hidden=nxt.hidden.detach().clone(),
                    cell=nxt.cell.detach().clone(),
                )
        else:
            self._hold.hidden.copy_(nxt.hidden)
            self._hold.cell.copy_(nxt.cell)
        self._recurrent = self._hold

    def _act(self, batch):
        sample = self.temperature > 0.0
        if self._graphs_disabled or self.device.type != "cuda":
            moved = batch.to(self.device) if batch.groups.mask.device != self.device else batch
            self._last_backend = "cpu" if self.device.type != "cuda" else "eager"
            return self._run_net(moved, sample=sample)
        key = _shape_key(batch)
        slot = self._graphs.get(key)
        if sample:
            seed = batch if batch.groups.mask.device.type == "cuda" else batch.to(self.device)
            self._last_backend = "eager_sample"
            return self._run_net(seed, sample=True)
        if slot is None:
            seed = batch if batch.groups.mask.device.type == "cuda" else batch.to(self.device)
            slot = self._capture(seed, key)
            if slot is None:
                self._last_backend = "eager"
                return self._run_net(seed, sample=False)
        try:
            _copy_into(slot["batch"], batch)
            slot["state"].hidden.copy_(self._recurrent.hidden)
            slot["state"].cell.copy_(self._recurrent.cell)
            # placement 隨這幀手牌與破塔狀況寫進靜態輸入，replay 內的 argmax 用的就是這張遮罩。
            slot["graph"].replay()
        except Exception:
            self._graphs_disabled = True
            self._graphs.clear()
            seed = batch if batch.groups.mask.device.type == "cuda" else batch.to(self.device)
            self._last_backend = "eager_fallback"
            return self._run_net(seed, sample=False)
        self._last_backend = "cuda_graph"
        return slot["output"]

    def _run_net(self, batch, *, sample: bool):
        if not sample:
            if self.trace_enabled:
                return self.net.act(batch, self._recurrent, validate=False, collect_gate_play_prob=True)
            return self.net.act(batch, self._recurrent, validate=False)
        gate = getattr(self.net, "ppo_gate_temperature", 1.0)
        action = getattr(self.net, "ppo_action_temperature", 1.0)
        setter_gate = getattr(self.net, "set_ppo_gate_temperature", None)
        setter_action = getattr(self.net, "set_ppo_action_temperature", None)
        try:
            if setter_gate is not None:
                setter_gate(max(self.temperature, 1e-6))
            if setter_action is not None:
                setter_action(max(self.temperature, 1e-6))
            if self.trace_enabled:
                return self.net.sample_for_ppo_rollout(
                    batch, self._recurrent, validate=False, collect_gate_play_prob=True,
                )
            return self.net.sample_for_ppo_rollout(batch, self._recurrent, validate=False)
        finally:
            if setter_gate is not None:
                setter_gate(float(gate))
            if setter_action is not None:
                setter_action(float(action))

    def _remember_decision(self, output, plan: list[dict]) -> None:
        import math

        actions = output.actions
        gate = int(actions.gate[0].item())
        count = int(actions.micro_action_count[0].item())
        if gate != 1 or count <= 0:
            probability = math.exp(float(output.log_prob[0].item())) if output.log_prob.numel() else 1.0
            self.last_decision = {
                "kind": "wait",
                "prob": max(0.0, min(1.0, probability)),
                "slot": None,
                "card": None,
                "legal_tiles": 0,
            }
            return
        index = int(actions.candidate_index[0, 0].item())
        legal = [item for item in plan if item.get("legal")]
        item = legal[index] if 0 <= index < len(legal) else {}
        probability = math.exp(float(output.log_prob[0].item())) if output.log_prob.numel() else 0.0
        button = self.adapter.offered_ability(index)
        if button is not None:
            item = {"name": button[0]}
        self.last_decision = {
            "kind": "play" if button is None else "ability",
            "prob": max(0.0, min(1.0, probability)),
            "slot": item.get("slot"),
            "card": item.get("name"),
            "legal_tiles": int(item.get("legal_tiles", 0)),
        }

    def _decision_trace(self, batch, output, command) -> dict:
        """推論成功那一幀的追蹤：gate、有效候選、解碼結果與後端。"""
        gate = int(output.actions.gate[0].item())
        count = int(output.actions.micro_action_count[0].item())
        legal_candidates, can_play = self._shadow_legal(batch)
        gate_play_prob = getattr(output, "gate_play_prob", None)
        unavailable = None
        if gate_play_prob is None:
            unavailable = "cuda_graph_not_captured" if self._last_backend == "cuda_graph" else "not_reported"
        decoded = None
        if command.kind == "play" and command.card_slot is not None:
            decoded = {
                "slot": int(command.card_slot),
                "x": round(float(command.target_x), 2),
                "y": round(float(command.target_y), 2),
            }
        return {
            "inferred": True,
            "policy_steps": self.policy_steps,
            "backend": self._last_backend,
            "gate": gate,
            "gate_play_prob": None if gate_play_prob is None else float(gate_play_prob[0].item()),
            "gate_play_prob_reason": unavailable,
            "micro_actions": count,
            "model_kind": ("ability" if command.kind == "ability" else "play") if gate == 1 and count > 0 else "wait",
            "legal_candidates": legal_candidates,
            "can_play": can_play,
            "decoded": decoded,
        }

    def _shadow_legal(self, batch):
        """用模型自己的 ShadowCandidateLegality 算有效候選數，不另寫近似規則。"""
        try:
            from cr_agent.policy.firstlight_v4.decoding import (
                ShadowCandidateLegality,
                elixir_multiplier_from_match_scalars,
            )

            net = self.net
            shadow = ShadowCandidateLegality(
                batch.candidates,
                net.config,
                elixir_multiplier=elixir_multiplier_from_match_scalars(batch.match_scalars),
                allowed_delay_bins=getattr(net, "_inference_delay_offset_mask", None),
            )
            mask = shadow.candidate_mask()
            count = int(mask.sum().item())
            return count, bool(count > 0)
        except Exception:
            # 拿不到就標未知，不憑 ready 槽數或初步 plan 冒充。
            return None, None

    def _capture(self, batch, key):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        static_batch = _clone_record(batch)
        static_state = RecurrentPolicyStateV4(
            hidden=self._recurrent.hidden.detach().clone(),
            cell=self._recurrent.cell.detach().clone(),
        )
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.autocast(device_type="cuda", dtype=torch.float16):
                self.net.refresh_rollout_static_memory()
                for _ in range(3):
                    self.net.act(static_batch, static_state, validate=False)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.autocast(device_type="cuda", dtype=torch.float16):
                output = self.net.act(static_batch, static_state, validate=False)
        except Exception:
            return None
        slot = {"graph": graph, "batch": static_batch, "state": static_state, "output": output}
        self._graphs[key] = slot
        return slot


def _plain_hand(state: GameState) -> GameState:
    """手上和下一張牌都當普通版；場上的單位不動。"""
    return replace(
        state, hand=tuple(replace(card, evolution_ready=False) for card in state.hand),
        next_card=None if state.next_card is None else replace(state.next_card, evolution_ready=False),
    )


def _shape_key(batch) -> tuple:
    return (
        tuple(batch.groups.mask.shape),
        tuple(batch.groups.child_mask.shape),
        tuple(batch.candidates.mask.shape),
        tuple(batch.own_cards.runtime_features.shape),
        tuple(batch.explicit_spatial_planes.shape),
        tuple(batch.previous_action.action_mask.shape),
    )


def _clone_record(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if is_dataclass(value):
        return type(value)(**{item.name: _clone_record(getattr(value, item.name)) for item in fields(value)})
    return value


def _copy_into(destination, source) -> None:
    import torch

    if isinstance(destination, torch.Tensor):
        destination.copy_(source)
        return
    if is_dataclass(destination):
        for item in fields(destination):
            _copy_into(getattr(destination, item.name), getattr(source, item.name))


def firstlight_weights(root: str | Path, name: str) -> Path:
    return Path(root) / "models" / "firstlight" / f"{name}.pt"


def available_firstlight(root: str | Path, name: str) -> bool:
    path = firstlight_weights(root, name)
    bundle = path.parent / "catalog_bundle.pt"
    return path.is_file() and bundle.is_file()
