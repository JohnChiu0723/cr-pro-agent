"""chain_run.py train|seeker|exam|signal <arguments of that program> : one step of scripts/training_chain.py.

"--practise <card> <share>" among the arguments of a training gives that share of its matches an opponent who carries
the card, on top of those who carry it anyway (at most 0.3 in all).

CHAIN_PROFILE names the levels that the opponents have in the battles at our own levels. They change only for this
process and the workers it starts, so that training and exams can differ. Runs below normal priority.
"""
import ctypes
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
# Workers import this file again and get both values from the environment.
MODE = os.environ.get("CHAIN_MODE") or (sys.argv[1] if len(sys.argv) > 1 else "")
if __name__ == "__main__":
    os.environ["CHAIN_MODE"] = MODE
    wanted = []
    while "--practise" in sys.argv:
        at = sys.argv.index("--practise")
        wanted.append(":".join(sys.argv[at + 1:at + 3]))
        del sys.argv[at:at + 3]
    os.environ["CHAIN_PRACTISE"] = " ".join(wanted)
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "runs/verify/hog_cycle"), str(ROOT / "runs/verify/grad_noise")]

from training.crforge_rl import rollout  # noqa: E402
from training.crforge_rl.decks import FOCUS_DECKS, LIVE_CARDS, LivePool  # noqa: E402
from training.crforge_rl.live_conditions import MAX_LEVEL, LevelSampler, Levels, _clamp  # noqa: E402

# Weights of the opponent's towers being so many levels above ours, and of each of its cards being so far from its towers.
PROFILES = {
    "old": ({-1: .15, 0: .3, 1: .35, 2: .2}, {-1: .3, 0: .5, 1: .2}),
    "winnable": ({-1: .55, 0: .35, 1: .1}, {-1: .3, 0: .5, 1: .2}),
    "live": ({0: .1, 1: .8, 2: .1}, {-2: .22, -1: .64, 0: .14}),  # Ladder matches 408 to 513.
}


def use_profile(name) -> None:
    gaps, steps = PROFILES[name]
    if name == "old":
        return
    for deck in ("hog", "hog_cycle"):
        FOCUS_DECKS[deck] = replace(FOCUS_DECKS[deck], gaps=gaps)
    before = LevelSampler.sample_account

    def sample_account(self, rng, own_levels, other_rows, **more):
        own, other = before(self, rng, own_levels, other_rows, **more)
        cards = tuple(_clamp(other.tower + rng.choices(*zip(*steps.items()))[0], self.lowest[card], MAX_LEVEL) for card in other_rows)
        return own, Levels(other.tower, cards)

    if name == "live":
        LevelSampler.sample_account = sample_account


def patch_matches() -> None:
    """The fixed guest carries cards seen in live matches, and a frozen target sees the board as it does when it trains."""
    new_game, reset = rollout._new_game, rollout.Match.reset

    def drawn(match, kind, snapshot, seed, rng, settings, counts, extras):
        if kind == "guest":
            rollout.ACCOUNT_DECK = extras["live_pool"].sample(rng, counts)
        return new_game(match, kind, snapshot, seed, rng, settings, counts, extras)

    def begun(self, kind, snapshot, seat, *args, **more):
        reset(self, kind, snapshot, seat, *args, **more)
        if kind == "target":
            self.noise[seat] = None
        if kind == "guest":
            self.full_view[1 - seat] = self.full_view[seat]

    rollout._new_game, rollout.Match.reset = drawn, begun


def practise(wanted, live_decks=.7) -> None:
    """More of the opponents who carry a card that the AI loses to. Nothing is said about how to answer it."""
    shares = [(card, float(share) / live_decks) for card, share in wanted]
    if not shares:
        return
    assert sum(share for _, share in shares) <= .3 / live_decks + 1e-9, shares
    assert all(card in LIVE_CARDS for card, _ in shares), shares
    plain = LivePool.sample

    def sample(self, rng, counts=None):
        roll, deck = rng.random(), plain(self, rng, counts)
        for card, share in shares:
            if 0 <= roll < share:
                while card not in deck:
                    deck = plain(self, rng, counts)
                break
            roll -= share
        return deck

    LivePool.sample = sample


use_profile(os.environ.get("CHAIN_PROFILE") or "old")
if MODE in ("train", "seeker", "signal"):
    patch_matches()
    practise([one.split(":") for one in os.environ.get("CHAIN_PRACTISE", "").split()])
elif MODE in ("exam", "versus"):
    import run as exam  # noqa: F401  Counts, and "plain" versions.
    if MODE == "versus":  # Several opponents of one frozen version, see runs/verify/seeker.
        sys.path.insert(0, str(ROOT / "runs/verify/seeker"))
        import run_seeker  # noqa: F401

if __name__ == "__main__":
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    assert kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # Live matches go first.
    args = sys.argv[2:]
    if MODE in ("train", "seeker"):
        from training.crforge_rl.train_ppo import main
    elif MODE in ("exam", "versus"):
        from training.crforge_rl.arena import main
    elif MODE == "signal":
        path = ROOT / "runs/verify/grad_noise/frozen_rounds.py"
        sys.argv = [str(path), *args]
        code = path.read_text(encoding="utf-8").replace("__file__", repr(str(path)))
        exec(compile(code, str(path), "exec"), globals())
    raise SystemExit(main(args))
