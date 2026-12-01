"""決策介面。choose 只看 GameState，不碰畫面與觸控。"""

from __future__ import annotations

from typing import Protocol

from cr_agent.state.schemas import ActionCommand, GameState, wait_action


class Policy(Protocol):
    def choose(self, state: GameState) -> ActionCommand: ...


class WaitPolicy:
    def choose(self, state: GameState) -> ActionCommand:
        return wait_action()
