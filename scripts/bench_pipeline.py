"""量估計、決策與手勢規劃的耗時。擷取與 TensorRT 要有裝置才測得到。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.card_cycle import CardCycle
from cr_agent.exec.humanizer import Humanizer
from cr_agent.policy.base import WaitPolicy
from cr_agent.policy.bc_policy import featurize
from cr_agent.state.schemas import CardSlot, ElixirInterval, GameState, play_action
from cr_agent.state.tables import CardStats, Catalog
from cr_agent.policy.tactical_guard import TacticalGuard


def _state() -> GameState:
    hand = [CardSlot(i, None, 0, False) for i in range(4)]
    hand[0] = CardSlot(0, "ice_spirit", 1, True)
    return GameState(
        elapsed_s=40,
        phase=1,
        own_elixir=4,
        hand=tuple(hand),
        opponent_elixir=ElixirInterval(2, 6, 0, 0),
        opponent_cycle=CardCycle().snapshot(),
    )


def bench(repeats: int = 300) -> None:
    belief = BeliefEngine({"hog_rider": 4, "fireball": 4})
    state = _state()
    catalog = Catalog({"ice_spirit": CardStats("ice_spirit", 1, "troop")})
    guard = TacticalGuard(WaitPolicy(), catalog, {"kite_left": (5.5, 8.0)})
    human = Humanizer()
    started = time.perf_counter()
    for i in range(repeats):
        belief.advance_to(i * 0.05)
    advance_us = (time.perf_counter() - started) / repeats * 1e6
    started = time.perf_counter()
    for _ in range(repeats):
        guard.choose(state)
    guard_us = (time.perf_counter() - started) / repeats * 1e6
    started = time.perf_counter()
    for _ in range(repeats):
        featurize(state, {"ice_spirit": 1})
    feature_us = (time.perf_counter() - started) / repeats * 1e6
    command = play_action(0, 5.5, 8.0)
    started = time.perf_counter()
    for i in range(repeats):
        human.plan(
            command,
            (180, 1120),
            (300, 700),
            4 + (i % 3) * 0.1,
            ("ice_spirit", None, None, None),
            mode="drag",
            now_s=float(i),
        )
    gesture_us = (time.perf_counter() - started) / repeats * 1e6
    print(f"advance_to  {advance_us:.1f} us")
    print(f"guard       {guard_us:.1f} us")
    print(f"featurize   {feature_us:.1f} us")
    print(f"humanizer   {gesture_us:.1f} us")
    print("capture / tensorrt 需要 bettercam 與引擎檔，這支腳本不計入那兩段。")


if __name__ == "__main__":
    bench()
