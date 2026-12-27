import importlib.util
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.loop.engine import BATTLE_EXIT_FRAMES, Engine, Observation
from cr_agent.perception.capture import Frame, prepare_window_image
from cr_agent.perception.detector import Detection
from cr_agent.perception.hud_reader import (
    CROWN_ROW_ROI,
    ELIXIR_BAR_ROI,
    ELIXIR_ICON_ROI,
    HAND_TRAY_ROI,
    PANEL_EDGE_ROI,
    detect_screen_state,
    is_settlement_screen,
)
from cr_agent.perception.side import PlayClaims, side_from_arena_y
from cr_agent.state.schemas import CardSlot, UnitState, play_action, wait_action


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    script = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _battle_image():
    import numpy as np

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[ELIXIR_ICON_ROI[1] : ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0] : ELIXIR_ICON_ROI[2]] = (230, 40, 180)
    left, top, right, bottom = PANEL_EDGE_ROI
    image[top:bottom, left:right] = (20, 90, 180)
    left, top, right, bottom = ELIXIR_BAR_ROI
    split = left + (right - left) // 3
    image[top:bottom, left:split] = (230, 40, 180)
    image[top:bottom, split:right] = (30, 80, 220)
    return image


def _bar_image(color):
    import numpy as np

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[ELIXIR_ICON_ROI[1] : ELIXIR_ICON_ROI[3], ELIXIR_ICON_ROI[0] : ELIXIR_ICON_ROI[2]] = (230, 40, 180)
    left, top, right, bottom = PANEL_EDGE_ROI
    image[top:bottom, left:right] = (20, 90, 180)
    left, top, right, bottom = ELIXIR_BAR_ROI
    image[top:bottom, left:right] = color
    return image


class AlwaysPlay:
    def choose(self, state):
        del state
        return play_action(0, 9.0, 10.5, reason="should-not-fire")


class Probe:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame):
        del frame
        self.calls += 1
        return [Detection("hog_rider", "unit", "enemy", 0.9, 0.5, 0.5, (0.4, 0.4, 0.1, 0.1))]


class ScreenStateTests(unittest.TestCase):
    def test_elixir_hud_marks_battle_and_a_crown_screen_does_not(self):
        import numpy as np

        self.assertEqual(detect_screen_state(_battle_image()), "battle")
        lobby = np.zeros((1280, 720, 3), dtype=np.uint8)
        lobby[400:520, 280:440] = (230, 40, 180)
        self.assertEqual(detect_screen_state(lobby), "non_battle")
        self.assertEqual(detect_screen_state(np.zeros((100, 100, 3), dtype=np.uint8)), "non_battle")
        self.assertEqual(detect_screen_state(np.full((1280, 720, 3), 255, dtype=np.uint8)), "non_battle")
        try:
            from cr_agent.perception.capture import ImageOrVideoSource
        except ImportError:
            return
        shot = ROOT / "sample_battle.png"
        if not shot.is_file():
            return
        frame = ImageOrVideoSource(str(shot), viewport_crop=None).grab()
        self.assertEqual(detect_screen_state(frame.image), "battle")

    def test_crown_settlement_is_non_battle_even_with_elixir_bar(self):
        import numpy as np

        image = _battle_image()
        self.assertEqual(detect_screen_state(image), "battle")
        self.assertFalse(is_settlement_screen(image))
        left, top, right, bottom = CROWN_ROW_ROI
        image[top:bottom, left:right] = (230, 40, 80)
        tray_left, tray_top, tray_right, tray_bottom = HAND_TRAY_ROI
        image[tray_top:tray_bottom, tray_left:tray_right] = (40, 140, 40)
        self.assertTrue(is_settlement_screen(image))
        self.assertEqual(detect_screen_state(image), "non_battle")
        belief = BeliefEngine({"hog_rider": 4})
        engine = Engine(belief, AlwaysPlay(), detector=Probe())
        battle = Frame(_battle_image(), 720, 1280, 0.0)
        self.assertEqual(engine.tick_frame(battle, 0.0).state.screen, "battle")
        ended = Frame(image, 720, 1280, 0.05)
        result = engine.tick_frame(ended, 0.05)
        self.assertEqual(result.state.screen, "non_battle")
        self.assertEqual(result.action.kind, "wait")

    def test_matchmaking_page_is_not_a_battle(self):
        # 搜尋對手頁：聖水條的位置是磚紅底色（實機量到的平均色）。
        image = _battle_image()
        for left, top, right, bottom in (ELIXIR_BAR_ROI, ELIXIR_ICON_ROI):
            image[top:bottom, left:right] = (172, 75, 52)
        self.assertEqual(detect_screen_state(image), "non_battle")

    def test_the_flash_of_an_opening_chest_is_not_a_battle(self):
        # 彩光湊得出聖水滴和聖水條的顏色，但手牌區左緣是粉紅或紫色（實機量到的平均色），不是藍色面板。
        left, top, right, bottom = PANEL_EDGE_ROI
        for color in ((229, 37, 254), (148, 20, 234), (88, 9, 165)):
            image = _battle_image()
            image[top:bottom, left:right] = color
            self.assertEqual(detect_screen_state(image), "non_battle")

    def test_elixir_glare_inside_the_bar_still_counts_as_battle(self):
        self.assertEqual(BATTLE_EXIT_FRAMES, 20)
        self.assertEqual(detect_screen_state(_bar_image((255, 255, 255))), "battle")
        self.assertEqual(detect_screen_state(_bar_image((255, 220, 245))), "battle")
        self.assertEqual(detect_screen_state(_bar_image((201, 201, 201))), "battle")
        self.assertEqual(detect_screen_state(_bar_image((200, 200, 200))), "non_battle")
        self.assertEqual(detect_screen_state(_bar_image((20, 40, 140))), "battle")

    def test_off_battle_skips_units_and_forces_wait(self):
        import numpy as np

        probe = Probe()
        belief = BeliefEngine({"hog_rider": 4})
        engine = Engine(belief, AlwaysPlay(), detector=probe)
        blank = Frame(np.zeros((1280, 720, 3), dtype=np.uint8), 720, 1280, 0.0)
        result = engine.tick_frame(blank, 1.0)
        self.assertEqual(probe.calls, 0)
        self.assertEqual(result.state.screen, "non_battle")
        self.assertEqual(result.state.units, ())
        self.assertEqual(result.action.kind, "wait")
        self.assertIsNone(result.gesture)
        hand = tuple(CardSlot(i, "hog_rider" if i == 0 else None, 4 if i == 0 else 0, True) for i in range(4))
        observed = engine.tick_observation(
            Observation(
                2.0,
                8.0,
                hand,
                units=(UnitState("hog_rider", "unit", "enemy", 4.0, 10.0),),
                enemy_plays=(("hog_rider", None),),
                screen="non_battle",
            )
        )
        self.assertEqual(observed.action.kind, "wait")
        self.assertEqual(observed.state.units, ())
        self.assertEqual(belief.cycle_state().play_log, ())
        self.assertAlmostEqual(belief.elixir.low, 6.0)
        battle = engine.tick_frame(Frame(_battle_image(), 720, 1280, 0.0), 3.0)
        self.assertEqual(probe.calls, 1)
        self.assertEqual(battle.state.screen, "battle")
        self.assertEqual(len(battle.state.units), 1)
        self.assertEqual(battle.action.kind, "play")

    def test_leaving_battle_waits_for_twenty_frames_and_reentry_is_immediate(self):
        import numpy as np

        probe = Probe()
        engine = Engine(BeliefEngine({"hog_rider": 4}), AlwaysPlay(), detector=probe)
        blank = Frame(np.zeros((1280, 720, 3), dtype=np.uint8), 720, 1280, 0.0)
        battle_frame = Frame(_battle_image(), 720, 1280, 0.0)
        self.assertEqual(engine.tick_frame(blank, 0.0).state.screen, "non_battle")
        self.assertEqual(probe.calls, 0)
        self.assertEqual(engine.tick_frame(battle_frame, 1.0).state.screen, "battle")
        self.assertEqual(probe.calls, 1)
        for index in range(BATTLE_EXIT_FRAMES - 1):
            held = engine.tick_frame(blank, 2.0 + index)
            self.assertEqual(held.state.screen, "battle")
            self.assertEqual(held.action.kind, "play")
        self.assertEqual(probe.calls, BATTLE_EXIT_FRAMES)
        left = engine.tick_frame(blank, 30.0)
        self.assertEqual(left.state.screen, "non_battle")
        self.assertEqual(left.action.kind, "wait")
        self.assertEqual(left.state.units, ())
        self.assertEqual(probe.calls, BATTLE_EXIT_FRAMES)
        self.assertEqual(engine.tick_frame(battle_frame, 31.0).state.screen, "battle")
        for index in range(BATTLE_EXIT_FRAMES - 1):
            self.assertEqual(engine.tick_frame(blank, 32.0 + index).state.screen, "battle")
        self.assertEqual(engine.tick_frame(battle_frame, 60.0).state.screen, "battle")
        for index in range(BATTLE_EXIT_FRAMES - 1):
            self.assertEqual(engine.tick_frame(blank, 61.0 + index).state.screen, "battle")
        self.assertEqual(engine.tick_frame(blank, 90.0).state.screen, "non_battle")

    def test_winner_banner_alone_does_not_fabricate_outcome(self):
        # 舊文字 OCR 已移除：單獨的文字橫幅（無色帶/皇冠）不得報勝負。
        top = _banner("獲勝者！", (180, 220))
        self.assertEqual(detect_screen_state(top), "non_battle")
        bottom = _banner("失敗", (220, 860))
        self.assertEqual(detect_screen_state(bottom), "non_battle")
        ours = _banner("勝利", (240, 860))
        self.assertEqual(detect_screen_state(ours), "non_battle")
        self.assertEqual(detect_screen_state(_battle_image()), "battle")


class _ScriptedDetector:
    def __init__(self) -> None:
        self.queue: list[list[Detection]] = []

    def detect(self, frame):
        del frame
        if not self.queue:
            return []
        return self.queue.pop(0)


def _giant_detection(side: str, x: float, y: float) -> list[Detection]:
    return [Detection("giant", "unit", side, 0.9, x / 18.0, 1.0 - y / 32.0, (0.0, 0.0, 0.1, 0.1))]


class SideTests(unittest.TestCase):
    def test_an_unmatched_play_names_the_side_after_the_unit_has_walked(self):
        self.assertEqual(side_from_arena_y(22.0), "enemy")
        self.assertEqual(side_from_arena_y(10.0), "ally")
        claims = PlayClaims()
        claims.remember(1.0, "enemy", "giant", 16.0, 28.0, counted=True)
        # 8 秒後人已經在河下，離落點很遠。牌序仍是敵方，不看現在站哪。
        self.assertEqual(claims.side_for("giant", 16.0, 12.0, 9.0), "enemy")
        self.assertIsNone(claims.side_for("giant", 16.0, 12.0, 12.0))
        taken = UnitState("giant", "unit", "ally", 16.0, 12.0)
        side, track_id = claims.resolve_new(taken, 9.0)
        self.assertEqual((side, track_id), ("enemy", None))
        self.assertIsNone(claims.side_for("giant", 16.0, 12.0, 9.0))

        class TopGiant:
            def detect(self, frame):
                del frame
                return [Detection("giant", "unit", "enemy", 0.9, 0.8, 0.15, (0.72, 0.08, 0.16, 0.12))]

        engine = Engine(BeliefEngine({"giant": 5}), AlwaysPlay(), detector=TopGiant())
        frame = Frame(_battle_image(), 720, 1280, 0.0)
        first = engine.tick_frame(frame, 1.0)
        self.assertEqual(first.state.units[0].side, "enemy")
        second = engine.tick_frame(frame, 1.2)
        self.assertEqual(second.state.units[0].side, "enemy")
        self.assertEqual(second.state.units[0].track_id, first.state.units[0].track_id)
        engine.claims.remember(1.3, "ally", "giant", first.state.units[0].x, first.state.units[0].y)
        # 舊軌還在：新記的 ally 出牌不改變既有軌的 side。
        third = engine.tick_frame(frame, 1.4)
        self.assertEqual(third.state.units[0].side, "enemy")

    def test_card_order_keeps_an_enemy_giant_after_it_crosses(self):
        script = _ScriptedDetector()
        engine = Engine(BeliefEngine({"giant": 5}), AlwaysPlay(), detector=script)
        frame = Frame(_battle_image(), 720, 1280, 0.0)
        engine.tick_frame(frame, 0.2)
        engine.claims.remember(0.5, "enemy", "giant", 16.0, 28.0, counted=True)
        below = _giant_detection("unknown", 16.0, 12.0)
        ids = []
        for index in range(3):
            script.queue.append(below)
            state = engine.tick_frame(frame, 8.0 + index * 0.1).state
            self.assertEqual(state.units[0].side, "enemy")
            ids.append(state.units[0].track_id)
        self.assertEqual(len(set(ids)), 1)
        for index in range(10):
            script.queue.append([])
            engine.tick_frame(frame, 8.4 + index * 0.1)
        script.queue.append(_giant_detection("unknown", 16.4, 10.5))
        again = engine.tick_frame(frame, 9.6).state
        self.assertEqual(again.units[0].side, "enemy")
        self.assertEqual(again.units[0].track_id, ids[0])
        self.assertEqual(engine.belief.cycle_state().play_log, ())
        self.assertEqual(engine.claims.deployments("giant"), 1)

    def test_a_short_track_is_not_a_play_and_a_revived_one_is_not_another(self):
        script = _ScriptedDetector()
        engine = Engine(BeliefEngine({"giant": 5}), AlwaysPlay(), detector=script)
        frame = Frame(_battle_image(), 720, 1280, 0.0)
        engine.tick_frame(frame, 0.0)
        script.queue.append(_giant_detection("enemy", 4.0, 24.0))
        engine.tick_frame(frame, 1.0)
        for index in range(10):
            script.queue.append([])
            engine.tick_frame(frame, 1.2 + index * 0.1)
        self.assertEqual(engine.belief.cycle_state().play_log, ())
        self.assertEqual(engine.claims.deployments("giant"), 0)
        kept = None
        for index in range(3):
            script.queue.append(_giant_detection("enemy", 4.2, 22.0))
            state = engine.tick_frame(frame, 3.0 + index * 0.1).state
            self.assertEqual(state.units[0].side, "enemy")
            kept = state.units[0].track_id
        # 沒有落兵時鐘的單位不算出牌；看到時鐘才算一次。
        self.assertEqual(engine.belief.cycle_state().play_log, ())
        x, y, w, h = state.units[0].bbox
        clock = ((x + w / 2) * 720, (y + h) * 1280, None)
        with patch("cr_agent.loop.engine.find_enemy_clocks", return_value=[clock]):
            for index in range(8):
                script.queue.append(_giant_detection("enemy", 4.2, 22.0))
                engine.tick_frame(frame, 3.3 + index * 0.1)
        self.assertEqual(engine.belief.cycle_state().play_log, ("giant",))
        for index in range(10):
            script.queue.append([])
            engine.tick_frame(frame, 4.1 + index * 0.05)
        script.queue.append(_giant_detection("enemy", 4.6, 20.5))
        revived = engine.tick_frame(frame, 5.0).state
        self.assertEqual(revived.units[0].track_id, kept)
        self.assertEqual(revived.units[0].side, "enemy")
        self.assertEqual(engine.belief.cycle_state().play_log, ("giant",))
        self.assertEqual(engine.claims.deployments("giant"), 1)


def _banner(word: str, origin: tuple[int, int]):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    plate = Image.fromarray(image)
    font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 56)
    ImageDraw.Draw(plate).text(origin, word, fill=(255, 255, 255), font=font)
    return np.asarray(plate)


class ToolbarCropTests(unittest.TestCase):
    def test_toolbar_is_measured_and_written(self):
        import numpy as np

        module = _load_script("calibrate_roi.py")
        image = np.zeros((200, 120, 3), dtype=np.uint8)
        image[:36] = (232, 232, 232)
        image[:36, 10:18] = (30, 30, 30)
        image[36:] = (210, 20, 20)
        self.assertEqual(module.detect_toolbar_height(image), 36)
        self.assertEqual(module.viewport_crop_for(image), (0, 36, 120, 200))
        flat = np.full((200, 120, 3), 232, dtype=np.uint8)
        self.assertEqual(module.detect_toolbar_height(flat), 0)
        self.assertIsNone(module.viewport_crop_for(flat))
        aligned = prepare_window_image(image, (0, 36, 120, 200))
        self.assertEqual(aligned.shape, (1280, 720, 3))
        self.assertGreater(int(aligned[0, 0, 0]), 150)
        baseline = np.zeros((1280, 720, 3), dtype=np.uint8)
        baseline[0, :, 0] = 255
        kept = prepare_window_image(baseline, (0, 36, 720, 1280))
        self.assertEqual(int(kept[0, 0, 0]), 255)
        import tempfile

        source = (ROOT / "configs" / "arena_calibration.yaml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "arena_calibration.yaml"
            path.write_text(source, encoding="utf-8")
            module.write_viewport_crop(str(path), (0, 36, 720, 1316))
            from cr_agent.state.tables import load_arena

            arena = load_arena(str(path))
            self.assertEqual(arena.viewport_crop, (0.0, 36.0, 720.0, 1316.0))

    def test_run_live_drops_clicks_off_battle(self):
        module = _load_script("run_live.py")
        from cr_agent.estimator.card_cycle import empty_cycle
        from cr_agent.state.schemas import ElixirInterval, GameState

        state = GameState(
            elapsed_s=0,
            phase=1,
            own_elixir=9.0,
            hand=tuple(CardSlot(i, None, 0, False) for i in range(4)),
            opponent_elixir=ElixirInterval(4, 6, 0, 0),
            opponent_cycle=empty_cycle(),
            screen="non_battle",
        )
        action, gesture = module.suppress_off_battle(state, play_action(0, 3.5, 15.5), object())
        self.assertEqual(action.kind, "wait")
        self.assertIsNone(gesture)

    def test_live_log_appends_card_slot_and_tile(self):
        module = _load_script("run_live.py")
        from cr_agent.estimator.card_cycle import empty_cycle
        from cr_agent.state.schemas import ElixirInterval, GameState

        hand = tuple(CardSlot(i, "knight" if i == 2 else None, 3 if i == 2 else 0, True) for i in range(4))
        state = GameState(
            elapsed_s=0,
            phase=1,
            own_elixir=9.0,
            hand=hand,
            opponent_elixir=ElixirInterval(4, 6, 0, 0),
            opponent_cycle=empty_cycle(),
            screen="battle",
        )
        timings = {"detect": 1.25, "ingest": 0.34, "decide": 0.41, "execute": 1.56}
        line = module.format_live_log(timings, state, play_action(2, 3.5, 15.5))
        self.assertEqual(
            line,
            "detect=1.2ms ingest=0.3ms decide=0.4ms execute=1.6ms battle play card=knight slot=2 -> (3.5, 15.5)",
        )
        self.assertTrue(line.endswith("card=knight slot=2 -> (3.5, 15.5)"))
        waiting = module.format_live_log(timings, state, wait_action())
        self.assertEqual(waiting, "detect=1.2ms ingest=0.3ms decide=0.4ms execute=1.6ms battle wait")
        self.assertNotIn("card=", waiting)
        off = GameState(
            elapsed_s=0,
            phase=1,
            own_elixir=9.0,
            hand=hand,
            opponent_elixir=ElixirInterval(4, 6, 0, 0),
            opponent_cycle=empty_cycle(),
            screen="non_battle",
        )
        hidden = module.format_live_log(timings, off, play_action(2, 3.54, 14.96))
        self.assertEqual(hidden, "detect=1.2ms ingest=0.3ms decide=0.4ms execute=1.6ms non_battle play")
        status = module.format_status_log(58.0, 2.14, {"detect": 2.44, "decide": 0.14, "execute": 0.0}, state)
        self.assertEqual(status, "fps=58.0 cap=2.1ms detect=2.4ms decide=0.1ms execute=0.0ms battle")

    def test_dry_run_pumps_preview_every_frame(self):
        module = _load_script("run_live.py")
        try:
            import numpy as np
        except ImportError:
            self.skipTest("需要 numpy")
        shown = []
        keys = []
        canvas = np.zeros((1280, 720, 3), dtype=np.uint8)

        def show(name, image):
            shown.append((name, image.shape))

        def wait(delay):
            keys.append(delay)
            return 0

        key, preview = module.pump_preview("cr-agent dry-run", canvas, None, imshow=show, wait_key=wait)
        self.assertEqual(key, 0)
        self.assertEqual(shown, [("cr-agent dry-run", (800, 450, 3))])
        self.assertEqual(keys, [1])
        self.assertEqual(preview.shape, (800, 450, 3))
        shown.clear()
        keys.clear()
        key, again = module.pump_preview("cr-agent dry-run", None, preview, imshow=show, wait_key=wait)
        self.assertEqual(shown, [("cr-agent dry-run", (800, 450, 3))])
        self.assertEqual(keys, [1])
        self.assertIs(again, preview)
        shown.clear()
        key, blank = module.pump_preview(
            "cr-agent dry-run",
            None,
            None,
            imshow=lambda _name, image: shown.append(image.shape),
            wait_key=lambda _delay: 27,
        )
        self.assertEqual(shown, [(800, 450, 3)])
        self.assertEqual(key, 27)
        self.assertEqual(blank.shape, (800, 450, 3))

    def test_non_battle_records_capture_ms(self):
        import numpy as np

        from cr_agent.perception.capture import Frame
        from cr_agent.perception.detector import MockDetector
        from cr_agent.policy.base import WaitPolicy

        engine = Engine(BeliefEngine({}), WaitPolicy(), detector=MockDetector())
        frame = Frame(np.zeros((1280, 720, 3), dtype=np.uint8), 720, 1280, 0.0, grab_s=2.1 / 1000.0)
        result = engine.tick_frame(frame, 1.0)
        self.assertEqual(result.state.screen, "non_battle")
        self.assertAlmostEqual(result.timings_ms["cap"], 2.1, places=3)
        self.assertEqual(result.timings_ms["decide"], 0.0)
        self.assertEqual(result.timings_ms["execute"], 0.0)

    def test_root_crop_excludes_the_window_frame(self):
        import numpy as np

        from cr_agent.perception.capture import (
            GA_ROOT,
            PW_RENDERFULLCONTENT,
            WindowCaptureSource,
            client_crop_in_root,
            crop_root_to_client,
            prepare_window_image,
            printwindow_hwnd,
        )

        self.assertEqual(GA_ROOT, 2)
        self.assertEqual(PW_RENDERFULLCONTENT, 2)
        self.assertEqual(printwindow_hwnd(0x11, 0x22), 0x22)
        self.assertEqual(printwindow_hwnd(0x11, 0), 0x11)
        root = (100, 40, 100 + 8 + 720 + 8, 40 + 31 + 1320 + 8)
        client = (108, 71, 108 + 720, 71 + 1320)
        self.assertEqual(client_crop_in_root(root, client), (8, 31, 720, 1320))
        image = np.zeros((root[3] - root[1], root[2] - root[0], 3), dtype=np.uint8)
        image[:, :] = (1, 2, 3)
        image[31 : 31 + 1320, 8 : 8 + 720] = (20, 30, 40)
        image[31 + 40, 8] = (210, 20, 20)
        cropped = crop_root_to_client(image, root, client)
        self.assertEqual(cropped.shape, (1320, 720, 3))
        self.assertEqual(tuple(int(v) for v in cropped[0, 0]), (20, 30, 40))
        aligned = prepare_window_image(cropped, (0, 40, 720, 1320))
        self.assertEqual(aligned.shape, (1280, 720, 3))
        self.assertEqual(tuple(int(v) for v in aligned[0, 0]), (210, 20, 20))
        with self.assertRaises(ValueError):
            client_crop_in_root(root, (90, 71, 108 + 720, 71 + 1320))

        source = WindowCaptureSource("MuMu", viewport_crop=(0, 40, 720, 1320))
        source._ready = True
        source._geometry = lambda: (root, client)
        source._root_bitmap = lambda *_args: image
        source._mss_rgb = lambda _client_rect: (_ for _ in ()).throw(AssertionError("不該改走 mss"))
        frame = source.grab()
        self.assertEqual(source.capture_backend, "print_window")
        self.assertEqual(frame.image.shape, (1280, 720, 3))
        self.assertEqual(tuple(int(v) for v in frame.image[0, 0]), (210, 20, 20))
        self.assertEqual((frame.origin_x, frame.origin_y), (108, 71))
        self.assertGreaterEqual(source.last_capture_ms, 0.0)

        black = np.zeros_like(image)
        seen = {}

        def mss(client_rect):
            seen["rect"] = client_rect
            shot = np.zeros((1320, 720, 3), dtype=np.uint8)
            shot[40, 0] = (8, 9, 10)
            return shot

        source._root_bitmap = lambda *_args: black
        source._mss_rgb = mss
        frame = source.grab()
        self.assertEqual(source.capture_backend, "mss")
        self.assertEqual(seen["rect"], client)
        self.assertEqual(tuple(int(v) for v in frame.image[0, 0]), (8, 9, 10))


if __name__ == "__main__":
    unittest.main()
