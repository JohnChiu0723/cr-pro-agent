"""殘缺視覺 PPO。熱啟動用 everlight，對手是凍結基準加歷史快照。

Actor 只吃 VisionObservationDegrader 之後的批次。上帝視角價值頭
只在訓練時存在，匯出的 state_dict 與 V4 推論權重同一套鍵。
這個檔案可以 import cr_agent；src/cr_agent 不能反過來 import 這裡，
也不在 import 當下載入離線引擎。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def kl_coefficient(step: int, initial: float, anneal_steps: int) -> float:
    """線性退火到 0。步數走完之後不再把策略往錨點拉。"""

    if float(initial) <= 0.0 or int(anneal_steps) <= 0:
        return 0.0
    if int(step) >= int(anneal_steps):
        return 0.0
    return float(initial) * (1.0 - float(step) / float(anneal_steps))


def ppo_objective(
    new_logprob,
    old_logprob,
    advantage,
    value,
    returns,
    kl_to_anchor,
    kl_coef: float,
    *,
    clip: float = 0.2,
    value_coef: float = 0.5,
):
    import torch

    ratio = torch.exp(new_logprob - old_logprob)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - float(clip), 1.0 + float(clip)) * advantage
    policy = -torch.minimum(unclipped, clipped).mean()
    value_loss = (value - returns).pow(2).mean()
    anchor = kl_to_anchor.mean()
    loss = policy + float(value_coef) * value_loss + float(kl_coef) * anchor
    return {"loss": loss, "policy": policy, "value": value_loss, "kl": anchor}


def generalized_advantage(rewards, values, dones, *, gamma: float = 0.997, lam: float = 0.95):
    import torch

    advantage = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(int(rewards.shape[0]) - 1, -1, -1):
        nxt = torch.zeros((), dtype=rewards.dtype, device=rewards.device) if index + 1 == int(rewards.shape[0]) else values[index + 1]
        mask = 1.0 - dones[index]
        delta = rewards[index] + float(gamma) * nxt * mask - values[index]
        running = delta + float(gamma) * float(lam) * mask * running
        advantage[index] = running
    returns = advantage + values
    return advantage, returns


@dataclass(frozen=True)
class LeagueOpponent:
    name: str
    path: Path
    frozen: bool = True


class LeaguePool:
    """固定基準（everlight / hog26 / general）加上自己的歷史快照。"""

    def __init__(self, fixed: list[LeagueOpponent], history: list[LeagueOpponent] | None = None) -> None:
        self.fixed = list(fixed)
        self.history = list(history or [])

    @classmethod
    def from_checkpoint_dir(cls, folder: str | Path) -> LeaguePool:
        root = Path(folder)
        fixed = []
        for name in ("everlight", "hog26", "general"):
            path = root / f"{name}.pt"
            if path.is_file():
                fixed.append(LeagueOpponent(name, path, True))
        return cls(fixed)

    def remember(self, path: str | Path, step: int) -> LeagueOpponent:
        entry = LeagueOpponent(f"snapshot-{int(step)}", Path(path), True)
        self.history.append(entry)
        return entry

    def sample(self, rng: random.Random) -> LeagueOpponent:
        if self.history and rng.random() < 0.5:
            return rng.choice(self.history)
        pool = self.fixed or self.history
        if not pool:
            raise RuntimeError("聯盟池是空的")
        return rng.choice(pool)


@dataclass(frozen=True)
class TrainingDeck:
    """一副 8 張、不重複的訓練卡組。family 只分競技與新手。"""

    name: str
    family: str
    cards: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.family not in {"competitive", "beginner"}:
            raise ValueError(f"未知卡組族 {self.family}")
        if len(self.cards) != 8 or len(set(self.cards)) != 8:
            raise ValueError(f"{self.name} 必須是 8 張不重複的卡")


# 2.6 速轉豬是競技基準。新手組走巨人體系，殘缺視覺才不會只學會同一套循環。
HOG_CYCLE_26 = TrainingDeck(
    "hog-2.6",
    "competitive",
    ("hog_rider", "musketeer", "cannon", "ice_golem", "ice_spirit", "skeletons", "the_log", "fireball"),
)
BEGINNER_DECK = TrainingDeck(
    "beginner",
    "beginner",
    ("giant", "musketeer", "knight", "mini_pekka", "archers", "skeletons", "fireball", "arrows"),
)


class DeckSchedule:
    """每一步學習者與對手分屬兩族，下一步對調。短跑也不會只看到一副牌。"""

    def __init__(self, decks: tuple[TrainingDeck, ...] = (HOG_CYCLE_26, BEGINNER_DECK)) -> None:
        grouped: dict[str, list[TrainingDeck]] = {"competitive": [], "beginner": []}
        for deck in decks:
            grouped[deck.family].append(deck)
        if not grouped["competitive"] or not grouped["beginner"]:
            raise ValueError("訓練卡組必須同時包含競技與新手")
        self.decks = tuple(decks)
        self._competitive = tuple(grouped["competitive"])
        self._beginner = tuple(grouped["beginner"])

    def match_decks(self, step: int) -> tuple[TrainingDeck, TrainingDeck]:
        index = int(step) // 2
        competitive = self._competitive[index % len(self._competitive)]
        beginner = self._beginner[index % len(self._beginner)]
        if int(step) % 2 == 0:
            return competitive, beginner
        return beginner, competitive


class GodViewCritic:
    """訓練期的上帝視角價值頭。不放進匯出的 V4 state_dict。"""

    def __init__(self, scalar_dim: int = 18, entity_dim: int = 8) -> None:
        import torch
        from torch import nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                width = int(scalar_dim) + int(entity_dim)
                self.body = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 1))

            def forward(self, scalars, entity_pool):
                return self.body(torch.cat((scalars, entity_pool), dim=-1)).squeeze(-1)

        self.net = _Net()

    def __call__(self, scalars, entity_pool):
        return self.net(scalars, entity_pool)

    def parameters(self):
        return self.net.parameters()

    def to(self, device):
        self.net.to(device)
        return self

    def state_dict(self):
        return self.net.state_dict()


def pool_entities(batch):
    import torch

    features = batch.groups.features
    mask = batch.groups.mask.unsqueeze(-1).to(features.dtype)
    total = mask.sum(dim=1).clamp(min=1.0)
    mean = (features * mask).sum(dim=1) / total
    width = 8
    if int(mean.shape[-1]) >= width:
        return mean[..., :width]
    pad = torch.zeros(*mean.shape[:-1], width - int(mean.shape[-1]), dtype=mean.dtype, device=mean.device)
    return torch.cat((mean, pad), dim=-1)


def actor_observation(god_batch, degrader, enemy_elixir: tuple[float, float] | None = None):
    """上帝視角進 Actor 之前先退化。Critic 繼續看原本那份。"""

    return degrader.degrade(god_batch, enemy_elixir=enemy_elixir)


def export_inference_checkpoint(
    source: str | Path,
    model,
    dest: str | Path,
    manifest: str | Path,
    *,
    step: int,
) -> None:
    import torch

    source_path = Path(source)
    dest_path = Path(dest)
    try:
        payload = torch.load(source_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(source_path, map_location="cpu")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    reference = payload.get("model_state_dict")
    if not isinstance(reference, dict):
        raise RuntimeError(f"{source_path} 沒有 V4 model_state_dict")
    if set(state) != set(reference):
        raise RuntimeError("匯出的 state_dict 與 V4 檢查點鍵不一致")
    payload["model_state_dict"] = state
    payload["optimizer_state_dict"] = None
    payload["scheduler_state_dict"] = None
    payload["grad_scaler_state_dict"] = None
    payload["update_step"] = int(step)
    payload["training_stage"] = "vision-ppo"
    extra = dict(payload.get("extra") or {})
    extra["vision_ppo"] = True
    extra["asymmetric_critic_in_state_dict"] = False
    payload["extra"] = extra
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dest_path)
    _update_manifest(Path(manifest), dest_path, payload)


def _update_manifest(path: Path, weights: Path, payload: dict) -> None:
    document = {"models": {}}
    if path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
    models = document.setdefault("models", {})
    everlight = dict(models.get("everlight") or {})
    network = dict(everlight.get("network") or {})
    contract = payload.get("contract") or {}
    stored = contract.get("model_config") or {}
    for key in (
        "lstm_hidden_dim",
        "lstm_input_dim",
        "spatial_hidden_channels",
        "spatial_res_blocks",
        "card_runtime_feature_dim",
        "transformer_layers",
        "decoder_hidden_dim",
    ):
        if key in stored:
            network[key] = stored[key]
    if "delay_aware_legality" in stored:
        network["delay_aware_legality"] = stored["delay_aware_legality"]
    models["everlight_vision_ppo"] = {
        "file": weights.name,
        "source_branch": everlight.get("source_branch", "yes-delay"),
        "source_commit": everlight.get("source_commit", ""),
        "source_path": "training/vision_ppo",
        "has_20_tick_delay": True,
        "network": network,
        "vision_ppo": {"anchor": "everlight.pt", "degrader": "hidden-hand+elixir-interval+yolo-noise"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_warm_start(path: str | Path, *, device: str | None = None):
    from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model

    bundle = load_catalog_bundle(str(ROOT / "models" / "firstlight" / "catalog_bundle.pt"))
    model = load_firstlight_model(path, bundle=bundle, device=device)
    return model, bundle


class SandboxNotReady(RuntimeError):
    pass


def assert_engine_ready() -> None:
    from training.vision_ppo.check_sandbox_env import engine_ready, format_report, inspect_sandbox

    checks = inspect_sandbox(ROOT)
    print(format_report(checks), flush=True)
    if not engine_ready(checks):
        raise SandboxNotReady("離線引擎還沒就緒，權重保持在 everlight 熱啟動，不會從隨機策略開練")


def try_import_native() -> str | None:
    """真正開練時才把 yes-delay 放進路徑。失敗就帶回原因。"""

    from training.vision_ppo.check_sandbox_env import yes_delay_root

    delay = yes_delay_root(ROOT)
    if delay is None:
        return "找不到 yes-delay"
    entry = str(delay)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    try:
        import native_runner.training.v4.tensorizer  # noqa: F401
    except Exception as exc:
        return f"native_runner 載入失敗：{exc}"
    return None


def self_check(model_name: str = "everlight") -> int:
    import torch

    from cr_agent.estimator.card_cycle import empty_cycle
    from cr_agent.policy.firstlight_policy import FirstLightPolicy, firstlight_weights
    from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState
    from training.vision_ppo.vision_degrader import VisionObservationDegrader

    path = firstlight_weights(ROOT, model_name)
    if not path.is_file():
        print(f"找不到熱啟動權重 {path}")
        return 2
    policy = FirstLightPolicy.load(str(path))
    hand = tuple(CardSlot(index, "knight" if index == 0 else None, 3 if index == 0 else 0, index == 0) for index in range(4))
    state = GameState(
        elapsed_s=4.0,
        phase=1,
        own_elixir=5.0,
        hand=hand,
        opponent_elixir=ElixirInterval(2.0, 6.0),
        opponent_cycle=empty_cycle(),
        screen="battle",
    )
    batch, _plan = policy.adapter.encode(state)
    degrader = VisionObservationDegrader(p_drop=0.0, coord_sigma=0.0, hp_sigma=0.0, seed=0)
    actor = actor_observation(batch, degrader, enemy_elixir=(2.0, 6.0))
    recurrent = policy.net.initial_state(1, device=policy.device)
    with torch.inference_mode():
        output = policy.net.act(actor.to(policy.device), recurrent, validate=False)
    print(f"self-check act log_prob={float(output.log_prob[0].detach().float().cpu()):.4f}", flush=True)
    print(f"kl step0={kl_coefficient(0, 0.05, 100):.4f} step100={kl_coefficient(100, 0.05, 100):.4f}", flush=True)
    print("匯出時只留 V4 state_dict，上帝視角 Critic 不進 everlight_vision_ppo.pt", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="殘缺視覺 PPO 自我博弈")
    parser.add_argument("--warm-start", default="models/firstlight/everlight.pt")
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--kl-anneal-steps", type=int, default=1000)
    parser.add_argument("--export-every", type=int, default=10)
    parser.add_argument("--out", default="models/firstlight/everlight_vision_ppo.pt")
    parser.add_argument("--manifest", default="models/firstlight/manifest.json")
    parser.add_argument("--league-dir", default="runs/vision_ppo/league")
    parser.add_argument("--p-drop", type=float, default=0.05)
    parser.add_argument("--asymmetric-critic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--self-check", action="store_true", help="載入熱啟動，跑一次退化後的前向，不寫權重")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.self_check:
        return self_check()
    warm = ROOT / args.warm_start
    if not warm.is_file():
        print(f"找不到熱啟動權重 {warm}")
        return 2
    league = LeaguePool.from_checkpoint_dir(warm.parent)
    print("聯盟基準：" + ", ".join(item.name for item in league.fixed), flush=True)
    decks = DeckSchedule()
    learner, opponent = decks.match_decks(0)
    print(
        "訓練卡組：" + "；".join(f"{item.name}[{item.family}]=" + ",".join(item.cards) for item in decks.decks),
        flush=True,
    )
    print(
        f"第 0 步學習者用 {learner.name}，對手用 {opponent.name}；下一步對調，競技與新手都會進到殘缺視覺對局",
        flush=True,
    )
    print(
        f"KL 係數 {args.kl_coef}，{args.kl_anneal_steps} 步退火到 0；非對稱 Critic={args.asymmetric_critic}",
        flush=True,
    )
    if int(args.updates) <= 0:
        print("updates=0，只檢查熱啟動與聯盟，不更新權重", flush=True)
        return 0
    try:
        assert_engine_ready()
    except SandboxNotReady as exc:
        print(exc)
        return 2
    native_error = try_import_native()
    if native_error is not None:
        print(native_error)
        return 2
    print(
        "離線引擎模組已載入。把上帝視角批次送進 actor_observation() 之後再跑 PPO。"
        "目前這台機器的高速對戰循環要由 start_offline.ps1 提供軌跡，腳本不會在沒有軌跡時改寫 everlight。",
        flush=True,
    )
    print("尚未接到即時軌跡，停止在匯出前。", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
