import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import sys; sys.path.insert(0, "scripts")
import random, chain_run
from training.crforge_rl.decks import LivePool, LIVE_CARDS, FOCUS_DECKS
pool = LivePool(set(LIVE_CARDS)); decks = [pool.sample(random.Random(i)) for i in range(3000)]
print(sum("hog_rider" in d for d in decks) / 3000, min(len(set(d)) for d in decks), FOCUS_DECKS["hog_cycle"].gaps)
"""


def shares(practise, profile="old"):
    environment = os.environ | {"CHAIN_MODE": "train", "CHAIN_PRACTISE": practise, "CHAIN_PROFILE": profile, "PYTHONPATH": "src;.", "CUDA_VISIBLE_DEVICES": "-1"}
    done = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=environment, capture_output=True, text=True)
    return done.stdout.split(maxsplit=2) if done.returncode == 0 else done.stderr


def test_more_opponents_carry_the_card_and_every_deck_stays_whole():
    plain, more = shares(""), shares("hog_rider:0.3")
    natural = float(plain[0])
    assert abs(float(more[0]) - (natural + (1 - natural) * .3 / .7)) < .04 and more[1] == "8"


def test_more_than_three_tenths_is_refused():
    assert "AssertionError" in shares("hog_rider:0.2 giant:0.2")


def test_the_levels_change_only_when_asked():
    assert shares("", "winnable")[2] != shares("")[2]
