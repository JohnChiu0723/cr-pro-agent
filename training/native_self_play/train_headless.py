# native 引擎因版本 EOL 封存，勿再執行。
# Null's Royale 15.535.13 已於 2026-11-02 被 nulls.gg 強制升到 16.635.1，
# 內容更新 15.535.86 無法取得，probe 無法建立。上游若更新到 16.635.1 可再啟用。
# external/FirstLight_CR-yes-delay 與 training/native_self_play 保留不刪。

"""Headless self-play on the yes-delay native engine.

熱啟動是 models/firstlight/everlight.pt（20 tick 出牌延遲）。對戰走
NativeClashEnv + BattleEnvV1，render_mode=headless。對手該用哪一份權重，
用 async_cluster_self_play 的 actor 列來決定，跟叢集自我博弈同一套分流。

這個腳本不啟動模擬器、不開畫面。控制埠沒有在聽的離線引擎時直接停，
權重保持原檔。src/cr_agent 不 import 這裡。

這一階段只打通收集和凍結評估。--lr 與 --kl-coef 會收下並寫進評估紀錄，
權重要等截斷 KL 更新接上之後才會改。評估勝率沒有比已記下的基準高，就不寫 --out。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
DELAY = ROOT / "external" / "FirstLight_CR" / "external" / "FirstLight_CR-yes-delay"
ANCHOR = ROOT / "models" / "firstlight" / "everlight.pt"
RUNS = ROOT / "runs" / "native_self_play"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.native_self_play.gate import (  # noqa: E402
    ELO_START,
    GameResult,
    assert_out_is_not_anchor,
    consider_publish,
    eval_record_name,
    format_eval,
    resolve_pool,
    snapshot_name,
    split_pool_argument,
    summarize,
)


# 跟 collect_async_cluster_wave_v4 同一組邊界。這一階段獎勵係數是 0，
# 終局回報就是勝 +1 / 平 0 / 負 -1，不把塔血塑形混進來。
REWARD_PARAMETERS = {
    "terminal_reward_scale": 1.0,
    "fireball_king_activation_penalty": 0.0,
    "mutual_elixir_overflow_penalty": 0.0,
    "mutual_elixir_overflow_grace": 0.0,
    "unilateral_elixir_overflow_penalty": 0.0,
    "elixir_overflow_step_penalty_cap": 1.0,
    "hog_deploy_reward": 0.0,
    "hog_deploy_reward_episode_cap": 0.1,
    "hog_deploy_opening_reward": None,
    "first_hog_timing_reward_max": 0.0,
    "first_hog_timing_start_seconds": 10.0,
    "first_hog_timing_deadline_seconds": 30.0,
    "first_hog_missed_deadline_penalty": 0.0,
    "first_hog_deferral_penalty": 0.0,
    "first_hog_deferral_penalty_episode_cap": 0.0,
}

DECISION_CAP = 1600


class EngineUnavailable(RuntimeError):
    pass


def ensure_delay_path() -> None:
    entry = str(DELAY)
    loaded = sys.modules.get("native_runner")
    if loaded is not None and loaded.__file__ is not None:
        origin = Path(loaded.__file__).resolve()
        if DELAY.resolve() not in origin.parents:
            raise RuntimeError(f"native_runner 已從別的樹載入：{origin}")
    if entry not in sys.path:
        sys.path.insert(0, entry)


def load_native() -> SimpleNamespace:
    ensure_delay_path()
    from native_runner.battle_env import BattleEnvV1
    from native_runner.cr_native_env import NativeClashEnv, RunnerError
    from native_runner.contracts import ActionV1
    from native_runner.match_factory import PRINCESS_TOWER_TROOP_ID, STANDARD_DECK
    from native_runner.training.v4.async_cluster_self_play import (
        AsyncResidentEngineSpecV4,
        _inference_model_key,
        _worker_actor_rows,
        validate_reward_parameters_v4,
    )
    from native_runner.training.v4.cluster_self_play import ClusterMatchAssignmentV4
    from native_runner.training.v4.deck_pool import DeckIdentityV4
    from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS
    from native_runner.training.v4.league import LeagueEntryV4
    from native_runner.training.v4.matchmaking import MATCH_FOCUS_FOCUS, POLICY_HISTORY, POLICY_IL, ScheduledMatchupV4
    from native_runner.training.v4.policy_session import build_policy_session_v4, load_policy_v4
    from native_runner.training.v4.ppo_runtime import (
        build_ppo_environment_v4,
        episode_for_matchup_v4,
        ppo_environment_config_v4,
    )

    return SimpleNamespace(
        BattleEnvV1=BattleEnvV1,
        NativeClashEnv=NativeClashEnv,
        RunnerError=RunnerError,
        ActionV1=ActionV1,
        PRINCESS_TOWER_TROOP_ID=PRINCESS_TOWER_TROOP_ID,
        STANDARD_DECK=STANDARD_DECK,
        AsyncResidentEngineSpecV4=AsyncResidentEngineSpecV4,
        inference_model_key=_inference_model_key,
        worker_actor_rows=_worker_actor_rows,
        validate_reward_parameters_v4=validate_reward_parameters_v4,
        ClusterMatchAssignmentV4=ClusterMatchAssignmentV4,
        DeckIdentityV4=DeckIdentityV4,
        FIRST_POLICY_DECISION_TICK=FIRST_POLICY_DECISION_TICK,
        POLICY_DECISION_TICKS=POLICY_DECISION_TICKS,
        LeagueEntryV4=LeagueEntryV4,
        MATCH_FOCUS_FOCUS=MATCH_FOCUS_FOCUS,
        POLICY_HISTORY=POLICY_HISTORY,
        POLICY_IL=POLICY_IL,
        ScheduledMatchupV4=ScheduledMatchupV4,
        build_policy_session_v4=build_policy_session_v4,
        load_policy_v4=load_policy_v4,
        build_ppo_environment_v4=build_ppo_environment_v4,
        episode_for_matchup_v4=episode_for_matchup_v4,
        ppo_environment_config_v4=ppo_environment_config_v4,
    )


def standard_deck(native: SimpleNamespace):
    keys = tuple(sorted(f"slot-{index:02d}" for index in range(8)))
    return native.DeckIdentityV4(
        deck_id="standard-both",
        card_keys=keys,
        card_ids=tuple(int(card_id) for card_id in native.STANDARD_DECK),
        form_availability=(0,) * 8,
        tower_key="tower-princess",
        tower_troop_id=int(native.PRINCESS_TOWER_TROOP_ID),
        uses=1,
    )


def engine_spec(native: SimpleNamespace, host: str, port: int):
    return native.AsyncResidentEngineSpecV4(
        engine_index=0,
        cpu=0,
        host=host,
        base_port=int(port),
        lanes=1,
    )


def build_assignment(
    native: SimpleNamespace,
    *,
    sequence: int,
    seed: int,
    learner_owner: int,
    kind: str,
    deck,
    opponent_entry=None,
):
    """一場單邊學習者對凍結對手。kind 是 il（everlight）或 history。"""

    if kind not in {native.POLICY_IL, native.POLICY_HISTORY}:
        raise ValueError(f"未知對手種類 {kind}")
    if kind == native.POLICY_HISTORY and opponent_entry is None:
        raise ValueError("歷史對手要有 league entry")
    if kind == native.POLICY_IL and opponent_entry is not None:
        raise ValueError("everlight 錨點不綁歷史 entry")
    matchup = native.ScheduledMatchupV4(
        sequence=int(sequence),
        category=native.MATCH_FOCUS_FOCUS,
        policy_matchup=kind,
        deck0=deck,
        deck1=deck,
        current_owners=(int(learner_owner),),
        battle_level=11,
        seed=int(seed),
    )
    return native.ClusterMatchAssignmentV4(matchup, opponent=opponent_entry)


def actor_routes(native: SimpleNamespace, spec, assignment) -> tuple[tuple[int, str, bool], ...]:
    actors = native.worker_actor_rows(spec, (assignment,))
    return tuple(
        (int(actor.local_actor) % 2, native.inference_model_key(actor), bool(actor.current)) for actor in actors
    )


def connect_headless(native: SimpleNamespace, host: str, port: int, timeout: float):
    """連已經在聽的離線引擎，並把畫面關掉。不啟動模擬器。"""

    client = native.NativeClashEnv(host, int(port), timeout=float(timeout))
    try:
        status = client.status()
    except (OSError, native.RunnerError) as exc:
        client.close_transport()
        raise EngineUnavailable(
            f"{host}:{port} 沒有回應離線引擎的 status（{exc}）。"
            "這個腳本不開模擬器。請先在獨立的 headless 引擎上聽這個控制埠。"
        ) from exc
    try:
        client.set_rendering(False)
    except (OSError, native.RunnerError) as exc:
        print(f"render off 沒有成功，對戰仍用 headless：{exc}", flush=True)
    return client, status


def _initial_elixir(observations) -> dict[int, float]:
    found = {}
    for owner, observation in observations.items():
        found[int(owner)] = float(next(player.elixir_exact for player in observation.players if player.owner == owner))
    return found


def play_game(
    native: SimpleNamespace,
    environment,
    assignment,
    models: dict,
    *,
    spec,
    device: str,
    sample_current: bool,
    opponent_name: str,
) -> GameResult:
    learner_owner = int(assignment.matchup.current_owners[0])
    routes = actor_routes(native, spec, assignment)
    episode = native.episode_for_matchup_v4(assignment.matchup, environment.environment_config)
    observations, _info = environment.reset(
        episode,
        options={
            "render_mode": "headless",
            "decision_ticks": native.POLICY_DECISION_TICKS,
            "event_driven_decisions": False,
            "allow_initial_remaining_runtime_rejections": True,
        },
    )
    elixir = _initial_elixir(observations)
    sessions = [None, None]
    try:
        for owner, key, current in routes:
            session = native.build_policy_session_v4(
                environment,
                models[key],
                actor_owner=owner,
                device=device,
                sample=bool(sample_current and current),
            )
            session.start_episode(observations[owner], initial_elixir=elixir)
            sessions[owner] = session
        decisions = 0
        terminated = truncated = False
        while not terminated and not truncated and decisions < DECISION_CAP:
            commands = {}
            for owner, session in enumerate(sessions):
                observation = observations[owner]
                chosen = ()
                if observation.tick >= native.FIRST_POLICY_DECISION_TICK:
                    chosen = session.decide(observation).decoded.actions
                else:
                    session.tensorizer.tensorize(observation, validate=False)
                commands[owner] = tuple(chosen) or (
                    native.ActionV1.wait(owner, ticks=native.POLICY_DECISION_TICKS),
                )
            observations, _rewards, terms, truncs, _infos = environment.step(commands, record_trace=False)
            terminated = bool(terms["__all__"])
            truncated = bool(truncs["__all__"])
            decisions += 1
        if decisions >= DECISION_CAP and not terminated:
            truncated = True
        terminal = observations[learner_owner].terminal
        terminal_return = float(terminal.result_by_owner[learner_owner]) if terminal.ended else 0.0
        winner = None if not terminal.ended else terminal.winner
        return GameResult(
            learner_owner=learner_owner,
            winner=winner,
            terminal_return=terminal_return,
            truncated=bool(truncated and winner is None),
            opponent_name=opponent_name,
            decisions=decisions,
        )
    finally:
        for session in sessions:
            if session is not None:
                session.end_episode()


def export_weights(model, source: Path, dest: Path, *, update: int, kl_coef: float, lr: float) -> None:
    import torch
    import uuid

    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(source, map_location="cpu")
    reference = payload.get("model_state_dict")
    if not isinstance(reference, dict):
        raise RuntimeError(f"{source} 沒有 V4 model_state_dict")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if set(state) != set(reference):
        raise RuntimeError("匯出的 state_dict 與 everlight 的鍵不一致")
    payload["model_state_dict"] = state
    payload["optimizer_state_dict"] = None
    payload["scheduler_state_dict"] = None
    payload["grad_scaler_state_dict"] = None
    payload["checkpoint_id"] = uuid.uuid4().hex
    payload["update_step"] = int(update)
    payload["training_stage"] = "native-self-play"
    extra = dict(payload.get("extra") or {})
    extra["native_self_play"] = True
    extra["anchor"] = "everlight.pt"
    extra["kl_coef"] = float(kl_coef)
    extra["lr"] = float(lr)
    payload["extra"] = extra
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dest)


def load_best(path: Path) -> float | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    stored = document.get("best_win_rate")
    return None if stored is None else float(stored)


def save_best(path: Path, win_rate: float, *, games: int, published_to: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "best_win_rate": float(win_rate),
                "self_play_games": int(games),
                "published_to": published_to,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def remembered_publish_path(path: Path) -> str | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    stored = document.get("published_to")
    return None if not stored else str(stored)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="yes-delay 原生引擎的 headless self-play 與凍結評估")
    parser.add_argument("--warm-start", default=str(ANCHOR))
    parser.add_argument("--opponent-pool", default=None, help="逗號分隔的 checkpoint。預設是 everlight 加歷史 snapshot")
    parser.add_argument("--games-per-update", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=4, help="每累積這麼多場 self-play 就跟凍結 everlight 打一組評估")
    parser.add_argument("--eval-games", type=int, default=4)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=26789)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(ROOT / "models" / "firstlight" / "everlight_native.pt"))
    parser.add_argument("--league-dir", default=str(RUNS / "league"))
    parser.add_argument("--run-dir", default=str(RUNS))
    parser.add_argument("--self-check", action="store_true", help="載入 everlight、組一場 actor 分流、探活引擎，不打對局")
    return parser


def resolve_device(requested: str | None) -> str:
    if requested:
        return str(requested)
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _policy_cache(native, device: str, anchor: Path, frozen):
    """凍結 everlight 固定用已經分開載入的那一份，歷史 checkpoint 才進快取。"""

    cache = {Path(anchor).resolve(): frozen}

    def load(path: Path):
        resolved = Path(path).resolve()
        if resolved not in cache:
            cache[resolved] = native.load_policy_v4(resolved, device=device)
        return cache[resolved]

    return load


def run_eval(native, environment, models, spec, deck, anchor_name, *, games, seed, device, start_elo):
    results = []
    for index in range(int(games)):
        learner_owner = index % 2
        assignment = build_assignment(
            native,
            sequence=index + 1,
            seed=int(seed) + index,
            learner_owner=learner_owner,
            kind=native.POLICY_IL,
            deck=deck,
        )
        result = play_game(
            native,
            environment,
            assignment,
            models,
            spec=spec,
            device=device,
            sample_current=False,
            opponent_name=anchor_name,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "phase": "eval",
                    "game": index + 1,
                    "learner_owner": result.learner_owner,
                    "outcome": result.outcome,
                    "return": result.terminal_return,
                    "decisions": result.decisions,
                    "truncated": result.truncated,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return summarize(results, start_elo=start_elo)


def self_check(args) -> int:
    anchor = Path(args.warm_start)
    if not anchor.is_file():
        print(f"找不到熱啟動權重 {anchor}")
        return 2
    native = load_native()
    native.validate_reward_parameters_v4(REWARD_PARAMETERS)
    device = resolve_device(args.device)
    import torch

    torch.set_num_threads(1)
    loaded = native.load_policy_v4(anchor, device=device)
    delay_aware = bool(loaded.model.config.delay_aware_legality)
    if not delay_aware:
        print("everlight 的 delay_aware_legality 不是開的，這不是 20 tick 那份權重")
        return 2
    deck = standard_deck(native)
    spec = engine_spec(native, args.host, args.port)
    assignment = build_assignment(
        native,
        sequence=1,
        seed=max(1, int(args.seed)),
        learner_owner=0,
        kind=native.POLICY_IL,
        deck=deck,
    )
    routes = actor_routes(native, spec, assignment)
    print(
        f"載入 {anchor.name} checkpoint={loaded.checkpoint_id} step={loaded.update_step} "
        f"delay_aware={delay_aware} device={device}",
        flush=True,
    )
    print(
        "actor 分流：" + ", ".join(f"owner{owner}->{key}{'(learner)' if current else ''}" for owner, key, current in routes),
        flush=True,
    )
    print(
        f"參數已收下 lr={args.lr} kl_coef={args.kl_coef}。這一階段不更新權重。",
        flush=True,
    )
    try:
        _client, status = connect_headless(native, args.host, args.port, args.timeout)
    except EngineUnavailable as exc:
        print(exc)
        print("熱啟動與 actor 分流正常。引擎沒起來，所以還沒打評估。", flush=True)
        return 2
    finally:
        if "_client" in locals():
            _client.close_transport()
    mode = status.get("mode", status.get("ok"))
    print(f"引擎已回應 status mode={mode}。可以打 headless 對局。", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if int(args.games_per_update) < 1 or int(args.eval_every) < 1 or int(args.eval_games) < 1:
        print("games-per-update、eval-every、eval-games 都要是正整數")
        return 2
    if float(args.lr) <= 0.0 or float(args.kl_coef) < 0.0:
        print("lr 要是正數，kl-coef 不能是負的")
        return 2
    if int(args.seed) <= 0:
        print("seed 要是正整數")
        return 2
    anchor = Path(args.warm_start)
    out = Path(args.out)
    try:
        assert_out_is_not_anchor(out, anchor)
        pool = resolve_pool(anchor, split_pool_argument(args.opponent_pool), Path(args.league_dir))
    except (OSError, ValueError, FileNotFoundError) as exc:
        print(exc)
        return 2
    if args.self_check or int(args.updates) <= 0:
        print("對手池：" + ", ".join(f"{item.name}={item.path.name}" for item in pool), flush=True)
        return self_check(args)

    native = load_native()
    native.validate_reward_parameters_v4(REWARD_PARAMETERS)
    device = resolve_device(args.device)
    client = None
    try:
        client, status = connect_headless(native, args.host, args.port, args.timeout)
        print(f"引擎 status mode={status.get('mode', status.get('ok'))} device={device}", flush=True)
        import torch

        torch.set_num_threads(1)
        try:
            learner = native.load_policy_v4(anchor, device=device)
            frozen = native.load_policy_v4(anchor, device=device)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"載入 everlight 失敗：{exc}")
            return 2
        if not bool(learner.model.config.delay_aware_legality):
            print("熱啟動不是 20 tick 的 delay-aware everlight")
            return 2
        if learner.model is frozen.model:
            print("學習者與凍結 everlight 必須是兩份權重")
            return 2
        load = _policy_cache(native, device, anchor, frozen)
        deck = standard_deck(native)
        spec = engine_spec(native, args.host, args.port)
        environment_config = native.ppo_environment_config_v4(gamma_per_decision=0.997, shaping_beta=0.0)
        environment = native.build_ppo_environment_v4(client, environment_config)
        rng = random.Random(int(args.seed))
        played = 0
        evaluated = 0
        run_dir = Path(args.run_dir)
        league_dir = Path(args.league_dir)
        best_path = run_dir / "eval_best.json"
        best = load_best(best_path)
        print(
            "對手池：" + ", ".join(item.name for item in pool) + f"。lr={args.lr} kl_coef={args.kl_coef} 本階段不更新權重。",
            flush=True,
        )
        for update in range(1, int(args.updates) + 1):
            for _game in range(int(args.games_per_update)):
                opponent = rng.choice(pool)
                same_anchor = opponent.path.resolve() == anchor.resolve()
                entry = None
                if same_anchor:
                    kind = native.POLICY_IL
                    opponent_model = frozen.model
                else:
                    kind = native.POLICY_HISTORY
                    loaded = load(opponent.path)
                    entry = native.LeagueEntryV4(
                        checkpoint_id=loaded.checkpoint_id,
                        checkpoint_path=str(opponent.path),
                        update_step=int(loaded.update_step),
                    )
                    opponent_model = loaded.model
                assignment = build_assignment(
                    native,
                    sequence=played + 1,
                    seed=int(args.seed) + played + 1,
                    learner_owner=played % 2,
                    kind=kind,
                    deck=deck,
                    opponent_entry=entry,
                )
                models = {"current": learner.model, "anchor": frozen.model}
                if entry is not None:
                    models[f"history:{entry.checkpoint_id}"] = opponent_model
                result = play_game(
                    native,
                    environment,
                    assignment,
                    models,
                    spec=spec,
                    device=device,
                    sample_current=True,
                    opponent_name=opponent.name,
                )
                played += 1
                print(
                    json.dumps(
                        {
                            "phase": "self-play",
                            "update": update,
                            "game": played,
                            "opponent": result.opponent_name,
                            "learner_owner": result.learner_owner,
                            "outcome": result.outcome,
                            "return": result.terminal_return,
                            "decisions": result.decisions,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                if played % int(args.eval_every) == 0:
                    best = _publish_eval(
                        native,
                        environment,
                        learner,
                        frozen,
                        spec,
                        deck,
                        args,
                        device,
                        played,
                        best,
                        best_path,
                        out,
                        league_dir,
                        run_dir,
                        anchor,
                    )
                    evaluated += 1
        if played % int(args.eval_every) != 0:
            best = _publish_eval(
                native,
                environment,
                learner,
                frozen,
                spec,
                deck,
                args,
                device,
                played,
                best,
                best_path,
                out,
                league_dir,
                run_dir,
                anchor,
            )
            evaluated += 1
        print(f"self-play {played} 場，評估 {evaluated} 次。everlight.pt 沒有被改寫。", flush=True)
        return 0
    except EngineUnavailable as exc:
        print(exc)
        return 2
    finally:
        if client is not None:
            client.close_transport()


def _publish_eval(
    native,
    environment,
    learner,
    frozen,
    spec,
    deck,
    args,
    device,
    played,
    best,
    best_path,
    out,
    league_dir,
    run_dir,
    anchor,
) -> float:
    models = {"current": learner.model, "anchor": frozen.model}
    summary = run_eval(
        native,
        environment,
        models,
        spec,
        deck,
        "everlight",
        games=int(args.eval_games),
        seed=int(args.seed) + 10_000 + int(played),
        device=device,
        start_elo=ELO_START,
    )
    publish, stored_best = consider_publish(summary["win_rate"], best)
    published_to = remembered_publish_path(best_path)
    if publish:
        export_weights(learner.model, anchor, out, update=int(played), kl_coef=float(args.kl_coef), lr=float(args.lr))
        league_dir.mkdir(parents=True, exist_ok=True)
        snapshot = league_dir / snapshot_name(int(played))
        snapshot.write_bytes(out.read_bytes())
        published_to = str(out)
    save_best(best_path, stored_best, games=int(played), published_to=published_to)
    record = {
        "self_play_games": int(played),
        "kl_coef": float(args.kl_coef),
        "lr": float(args.lr),
        "weights_updated": False,
        "published": publish,
        "published_to": str(out) if publish else None,
        "accepted_weights": published_to,
        "best_win_rate": stored_best,
        **summary,
    }
    record_path = run_dir / "eval" / eval_record_name(int(played))
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_eval(summary, publish=publish), flush=True)
    return stored_best


if __name__ == "__main__":
    raise SystemExit(main())
