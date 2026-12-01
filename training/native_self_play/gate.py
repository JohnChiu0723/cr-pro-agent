"""對手池、評估數字，以及要不要寫回權重。不碰對戰引擎。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ELO_START = 1500.0
ELO_K = 32.0


@dataclass(frozen=True)
class PoolMember:
    name: str
    path: Path


@dataclass(frozen=True)
class GameResult:
    learner_owner: int
    winner: int | None
    terminal_return: float
    truncated: bool
    opponent_name: str
    decisions: int

    @property
    def score(self) -> float:
        if self.winner is None:
            return 0.5
        return 1.0 if self.winner == self.learner_owner else 0.0

    @property
    def outcome(self) -> str:
        if self.winner is None:
            return "draw"
        return "win" if self.winner == self.learner_owner else "loss"


def snapshot_name(update: int) -> str:
    if int(update) < 0:
        raise ValueError("checkpoint 編號不能是負的")
    return f"snapshot-{int(update):06d}.pt"


def eval_record_name(self_play_games: int) -> str:
    if int(self_play_games) < 0:
        raise ValueError("對局數不能是負的")
    return f"eval-after-{int(self_play_games):06d}.json"


def resolve_pool(anchor: Path, listed: list[str] | None, league_dir: Path) -> list[PoolMember]:
    """凍結的熱啟動一定在池裡。沒指定名單時，再掃歷史 snapshot。"""

    members: list[PoolMember] = []
    seen: set[Path] = set()

    def add(path: Path, name: str | None = None) -> None:
        resolved = Path(path).expanduser().resolve()
        if resolved in seen:
            return
        if not resolved.is_file():
            raise FileNotFoundError(f"對手池找不到權重 {resolved}")
        seen.add(resolved)
        members.append(PoolMember(name or resolved.stem, resolved))

    add(anchor, "everlight")
    if listed is None:
        if league_dir.is_dir():
            for path in sorted(league_dir.glob("snapshot-*.pt")):
                add(path)
        return members
    for raw in listed:
        text = raw.strip()
        if text:
            add(Path(text))
    return members


def split_pool_argument(value: str | None) -> list[str] | None:
    if value is None:
        return None
    parts = [item.strip() for item in str(value).split(",")]
    parts = [item for item in parts if item]
    if not parts:
        raise ValueError("--opponent-pool 是空的")
    return parts


def assert_out_is_not_anchor(out: Path, anchor: Path) -> None:
    if Path(out).expanduser().resolve() == Path(anchor).expanduser().resolve():
        raise ValueError("不能把訓練結果寫回 everlight.pt，--out 要換一個路徑")


def apply_elo(elo: float, score: float, *, opponent_elo: float = ELO_START, k: float = ELO_K) -> float:
    expected = 1.0 / (1.0 + 10.0 ** ((float(opponent_elo) - float(elo)) / 400.0))
    return float(elo) + float(k) * (float(score) - expected)


def summarize(results: list[GameResult], *, start_elo: float = ELO_START) -> dict:
    if not results:
        raise ValueError("沒有評估對局")
    wins = sum(item.outcome == "win" for item in results)
    losses = sum(item.outcome == "loss" for item in results)
    draws = sum(item.outcome == "draw" for item in results)
    games = len(results)
    elo = float(start_elo)
    for item in results:
        elo = apply_elo(elo, item.score)
    mean_return = sum(item.terminal_return for item in results) / games
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "truncated": sum(item.truncated for item in results),
        "win_rate": wins / games,
        "mean_return": mean_return,
        "elo": elo,
        "elo_delta": elo - float(start_elo),
    }


def consider_publish(win_rate: float, best: float | None) -> tuple[bool, float]:
    """第一筆只當基準。之後勝率要更高才寫權重。"""

    rate = float(win_rate)
    if best is None:
        return False, rate
    if rate > float(best):
        return True, rate
    return False, float(best)


def format_eval(summary: dict, *, publish: bool) -> str:
    return (
        f"eval 勝率={summary['win_rate']:.3f} "
        f"平均回報={summary['mean_return']:.3f} "
        f"Elo={summary['elo']:.1f} 變化={summary['elo_delta']:+.1f} "
        f"戰績={summary['wins']}-{summary['losses']}-{summary['draws']} "
        f"寫入={'yes' if publish else 'no'}"
    )
