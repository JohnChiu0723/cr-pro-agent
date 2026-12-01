"""Headless self-play 的對手池、評估門檻，以及 yes-delay actor 分流。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.native_self_play.gate import (  # noqa: E402
    GameResult,
    apply_elo,
    assert_out_is_not_anchor,
    consider_publish,
    eval_record_name,
    resolve_pool,
    snapshot_name,
    split_pool_argument,
    summarize,
)
from training.native_self_play.train_headless import main  # noqa: E402


ANCHOR = ROOT / "models" / "firstlight" / "everlight.pt"


def _touch(folder: Path, name: str) -> Path:
    path = folder / name
    path.write_bytes(b"pt")
    return path


class GateTests(unittest.TestCase):
    def test_pool_always_includes_the_frozen_anchor_and_history_snapshots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            anchor = _touch(root, "everlight.pt")
            league = root / "league"
            league.mkdir()
            _touch(league, "snapshot-000004.pt")
            _touch(league, "notes.txt")
            members = resolve_pool(anchor, None, league)
            self.assertEqual([item.name for item in members], ["everlight", "snapshot-000004"])
            extra = _touch(root, "other.pt")
            listed = resolve_pool(anchor, [str(extra), str(anchor)], league)
            self.assertEqual([item.name for item in listed], ["everlight", "other"])

    def test_empty_pool_argument_is_rejected_and_out_cannot_be_the_anchor(self):
        with self.assertRaises(ValueError):
            split_pool_argument(" , ")
        self.assertIsNone(split_pool_argument(None))
        with tempfile.TemporaryDirectory() as folder:
            anchor = _touch(Path(folder), "everlight.pt")
            with self.assertRaises(ValueError):
                assert_out_is_not_anchor(anchor, anchor)
        self.assertEqual(snapshot_name(4), "snapshot-000004.pt")
        self.assertEqual(eval_record_name(4), "eval-after-000004.json")

    def test_first_eval_is_only_a_baseline_and_a_higher_win_rate_publishes(self):
        publish, best = consider_publish(0.5, None)
        self.assertFalse(publish)
        self.assertEqual(best, 0.5)
        publish, best = consider_publish(0.5, best)
        self.assertFalse(publish)
        publish, best = consider_publish(0.75, best)
        self.assertTrue(publish)
        self.assertEqual(best, 0.75)

    def test_summary_reports_win_rate_return_and_elo(self):
        games = [
            GameResult(0, 0, 1.0, False, "everlight", 10),
            GameResult(1, None, 0.0, False, "everlight", 10),
            GameResult(0, 1, -1.0, False, "everlight", 10),
        ]
        summary = summarize(games)
        self.assertEqual((summary["wins"], summary["losses"], summary["draws"]), (1, 1, 1))
        self.assertAlmostEqual(summary["win_rate"], 1 / 3)
        self.assertAlmostEqual(summary["mean_return"], 0.0)
        self.assertAlmostEqual(summary["elo_delta"], summary["elo"] - 1500.0)
        draw = summarize([GameResult(0, None, 0.0, False, "everlight", 1)])
        win = summarize([GameResult(0, 0, 1.0, False, "everlight", 1)])
        self.assertAlmostEqual(draw["elo"], 1500.0)
        self.assertAlmostEqual(apply_elo(1500.0, 0.5), 1500.0)
        self.assertAlmostEqual(win["elo"], apply_elo(1500.0, 1.0))
        self.assertGreater(win["elo"], 1500.0)

    def test_refuses_to_overwrite_everlight_before_loading_the_engine(self):
        if not ANCHOR.is_file():
            self.skipTest("需要 everlight.pt")
        code = main(["--updates", "0", "--out", str(ANCHOR), "--warm-start", str(ANCHOR)])
        self.assertEqual(code, 2)

    def test_script_does_not_launch_the_emulator(self):
        text = (ROOT / "training" / "native_self_play" / "train_headless.py").read_text(encoding="utf-8")
        self.assertNotIn("start_offline", text)
        self.assertNotIn("MuMu", text)
        self.assertIn("render_mode", text)
        self.assertIn("async_cluster_self_play", text)
        self.assertIn("cr_native_env", text)
        self.assertIn("battle_env", text)


class ActorRouteTests(unittest.TestCase):
    def test_learner_is_current_and_frozen_everlight_is_the_anchor(self):
        from training.native_self_play.train_headless import actor_routes, build_assignment, engine_spec, load_native, standard_deck

        native = load_native()
        deck = standard_deck(native)
        spec = engine_spec(native, "127.0.0.1", 26789)
        anchor_game = build_assignment(
            native, sequence=1, seed=1, learner_owner=0, kind=native.POLICY_IL, deck=deck
        )
        self.assertEqual(actor_routes(native, spec, anchor_game), ((0, "current", True), (1, "anchor", False)))
        entry = native.LeagueEntryV4("abc123", "snapshot-000004.pt", 4)
        history_game = build_assignment(
            native,
            sequence=2,
            seed=2,
            learner_owner=1,
            kind=native.POLICY_HISTORY,
            deck=deck,
            opponent_entry=entry,
        )
        self.assertEqual(
            actor_routes(native, spec, history_game),
            ((0, "history:abc123", False), (1, "current", True)),
        )


if __name__ == "__main__":
    unittest.main()
