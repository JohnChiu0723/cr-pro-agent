"""主迴圈：觀測進來，信念與決策出去。預設不送觸控。"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from cr_agent.estimator.belief_engine import BeliefEngine
from cr_agent.estimator.clock import elixir_per_second, multiplier
from cr_agent.exec.humanizer import Gesture, Humanizer, after_waiting
from cr_agent.perception.badge import badge_side, find_badges
from cr_agent.perception.detector import ColorBlobUnitDetector, Detection, Detector, select_detector
from cr_agent.perception.field_spells import FieldSpells
from cr_agent.perception.hp_reader import (
    DigitTemplateReader,
    digit_band_roi,
    estimate_tower_abs_hp,
    hp_ratio,
    ratio_above_bbox,
)
from cr_agent.perception.hud_reader import HudReader, crop, detect_screen_state, is_settlement_screen
from cr_agent.perception.side import PlayClaims
from cr_agent.perception.tower_bar import TowerBarTracker
from cr_agent.perception.tower_level import TowerLevels
from cr_agent.perception.tracks import DeploymentTracker
from cr_agent.perception.ability_button import CENTRE as ABILITY_BUTTON, ability_ready
from cr_agent.perception.deploy_clock import find_enemy_clocks
from cr_agent.perception.opponent_plays import FLYING_SPELLS, NO_CLOCK, OpponentPlays
from cr_agent.perception.own_units import (
    BRAWLER_READ_AS, SPAWNS, allowed_names, keep_possible, with_own_buildings,
)
from cr_agent.perception.own_brawler import (
    CAGE, CAGE_LASTS_S, CAGE_MIDDLE, find_own_brawlers, with_own_brawlers,
)
from cr_agent.perception.own_valkyrie import BODY_H, NAME as VALKYRIE, find_own_valkyries, with_own_valkyries
from cr_agent.perception.unit_tracker import BRAWLER, SURE_CONFIDENCE, UnitTracker, trust_badges
from cr_agent.policy.base import Policy
from cr_agent.policy.rule_policy import MIN_DEPLOY_Y
from cr_agent.loop.just_played import JustPlayed
from cr_agent.loop.laugh import Laugh, quiet
from cr_agent.estimator.opponent_elixir import collapse_swarm_plays
from cr_agent.state.schemas import (
    CHAMPION_ABILITIES,
    AbilityState,
    ActionCommand,
    CardSlot,
    DamageEvent,
    GameState,
    TowerState,
    UnitState,
    play_action,
    wait_action,
)
from cr_agent.state.tables import ArenaCalibration, Catalog, resolve_card_name


# 拖牌、法術光或扣費閃白會讓聖水槽短暫對不上。進對戰立即生效；
# 離開對戰要連續這麼多幀都判成非對戰，才真正切過去。
BATTLE_EXIT_FRAMES = 20
# 出牌後這麼久聖水還沒掉、牌也還在手上，視為遊戲沒收這格。
REJECT_CONFIRM_S = 1.2
# 沒收的 (卡, 落點) 在這段時間內不再送一次。
REJECT_BAN_S = 8.0
# 自己放的法術這麼久以內看到同名投射物，算自己的。
OWN_SPELL_S = 4.0
# 自己的法術從按下到飛完、炸完，偵測器讀到的都不算對手的。
OWN_FLIGHT_S = 5.5
# 範圍法術最久的（毒藥、墓園）約十秒。
OWN_AREA_S = 11.0
# 建築占 3x3 格，偵測框的下緣是占地的前緣，中心還要再往後這麼多格。
# 60 幾場實戰裡自己放的牢籠都是 1.16；對手的加農砲、地獄塔、墓碑、炸彈塔換算後也都對齊格子（差 0.3 格以內）。
BUILDING_FRONT = 1.16
# 飛行單位畫得比所在的格子高，位置要往下修這麼多格。小兵量自自己剛放下的，其餘量自對手的落兵時鐘；沒量過的修 1 格。
# 蝙蝠的位置取自框的中心，不是下緣，所以多修一點。
FLYING_LIFT = {"minions": 0.7, "minion_horde": 0.7, "mega_minion": 0.0, "skeleton_dragons": 1.2, "bats": 1.4}
# 我方野豬背對鏡頭，框底是豬的後腳，比所在的格子低。30 次落地等待時都低 0.7 到 0.8 格；敵方面向鏡頭，量起來沒有偏。
# 模擬裡模型看到的是真正的位置，所以每個版本都要修。
OWN_FOOT_LOW = {"hog_rider": 0.77}
# 一次出幾隻的牌，落地時各站在離落點多遠（格）。和模擬相同。
LANDING_SPOTS = {1: ((0.0, 0.0),), 3: ((0.0, 0.58), (-0.5, -0.29), (0.5, -0.29))}
# 同一張法術要再輪回手上才能再放，這段時間內重複看到算同一發。
SAME_SPELL_S = 6.0
# 按了技能之後，按鈕還會亮著一小段，這段時間不再按。過了還亮著就是沒按到，模型可以再選一次。
ABILITY_SHOWS_BY_S = 1.0
# 牌組裡哪張牌是英雄型：有技能按鈕樣板的才算。骷髏王的樣板還沒有。
ABILITY_HEROES = ("musketeer",)


@dataclass
class Observation:
    elapsed_s: float
    own_elixir: float
    hand: tuple[CardSlot, ...]
    overtime: bool = False
    time_left_s: float | None = None
    next_card: CardSlot | None = None
    units: tuple[UnitState, ...] = ()
    towers: dict = field(default_factory=dict)
    screen: str = "battle"
    projectiles: tuple[str, ...] = ()
    # 牌名 None：看到落兵時鐘，但認不出是哪張牌。
    enemy_plays: tuple[tuple[str | None, bool | None], ...] = ()
    damages: tuple[DamageEvent, ...] = ()
    own_plays: tuple[tuple[str, bool | None], ...] = ()
    complexity: float = 0.0
    ability: str | None = None  # 畫面上亮著誰的技能按鈕


@dataclass
class TickResult:
    state: GameState
    action: ActionCommand
    gesture: Gesture | None
    timings_ms: dict[str, float]


def _on_own_king(action: ActionCommand) -> bool:
    """落點壓在己方國王塔上：中心 (9, 3)、4x4 格。"""
    return abs(float(action.target_x or 0.0) - 9.0) < 2.0 and 1.0 <= float(action.target_y) < MIN_DEPLOY_Y


class Engine:
    # 模型訓練時看得到飛行和範圍法術才打開；沒練過的版本看到會亂掉。
    full_view = False

    def __init__(
        self,
        belief: BeliefEngine,
        policy: Policy,
        catalog: Catalog | None = None,
        calibration: ArenaCalibration | None = None,
        detector: Detector | None = None,
        hud: HudReader | None = None,
        humanizer: Humanizer | None = None,
        driver=None,
        *,
        execute: bool = False,
        pace: bool = True,
        tracker: DeploymentTracker | None = None,
        digit_reader: DigitTemplateReader | None = None,
        engine_path: str = "models/detector.engine",
        bc_weights: str | None = "models/bc_policy.pt",
        pure_model: bool = False,
        unit_tracker: UnitTracker | None = None,
        own_deck: tuple[str, ...] = (),
        full_view: bool = False,
        laugh: Laugh | None = None,
    ) -> None:
        self.laugh = laugh
        self.full_view = bool(full_view)
        self.field_spells = FieldSpells()
        self.own_deck = tuple(own_deck)
        self.belief = belief
        self.pure_model = bool(pure_model)
        self.policy = adopt_bc_policy(policy, bc_weights, pure_model=self.pure_model)
        self.catalog = catalog
        self.calibration = calibration
        if detector is None:
            detector = select_detector(engine_path, calibration)
        self.detector = detector
        self.hud = hud
        self.digit_reader = digit_reader if digit_reader is not None else DigitTemplateReader()
        self.humanizer = humanizer
        self.driver = driver
        self.execute = execute
        self.pace = pace
        self.on_execution_failure: Callable[[GameState, ActionCommand, Gesture | None, bool, Exception], None] | None = None
        self.tracker = tracker or DeploymentTracker()
        self.tower_bar_tracker = TowerBarTracker()
        # 自己 8 張牌的平均等級。有值代表目前的模型訓練時看得到塔的等級；None 時一律當 11 級。
        self.card_level: float | None = None
        self.tower_levels = TowerLevels()
        self.unit_tracker = unit_tracker if unit_tracker is not None else UnitTracker()
        self.claims = PlayClaims()
        self.opponent_plays = OpponentPlays()
        self._side_pool = ThreadPoolExecutor(1, thread_name_prefix="side-reads")
        self._deploy_attempts: list[dict] = []
        self._ability_hold_until = 0.0
        self._reject_until: dict[tuple, float] = {}
        self.just_played = JustPlayed()
        self._seen_at: float | None = None  # 目前這張畫面是什麼時候擷取的
        self.outcome: str | None = None
        self._spell_at: dict[str, float] = {}
        self._screen = "non_battle"
        self._non_battle_frames = 0

    @property
    def in_battle(self) -> bool:
        return self._screen == "battle"

    def reset_match(self) -> None:
        """新的一局。清掉所有逐局狀態，不動權重、卡表與校準。"""
        self.belief.reset()
        self.tracker = DeploymentTracker()
        self.tower_bar_tracker.reset()
        self.tower_levels = TowerLevels()
        self.unit_tracker.reset()
        self.claims.clear()
        self.opponent_plays.reset()
        self.field_spells.reset()
        self._deploy_attempts.clear()
        self._reject_until.clear()
        self._ability_hold_until = 0.0
        if self.laugh is not None:
            self.laugh.reset()
        self.just_played.clear()
        self._spell_at.clear()
        self.outcome = None
        self._screen = "non_battle"
        self._non_battle_frames = 0
        evolution = getattr(self.hud, "evolution", None)
        if evolution is not None:
            evolution.charges.clear()
        reset = getattr(self.policy, "reset_match", None)
        if reset is not None:
            reset()

    def tick_observation(self, obs: Observation) -> TickResult:
        started = time.perf_counter()
        seen_at, self._seen_at = started if self._seen_at is None else self._seen_at, None
        if obs.screen != "battle":
            # 結算、寶箱、大廳沒有可出的牌。不記單位，也不把策略的出牌送出去。
            reset = getattr(self.policy, "reset_match", None)
            if reset is not None:
                reset()
            self._deploy_attempts.clear()
            self._reject_until.clear()
            self.just_played.clear()
            quiet = Observation(
                elapsed_s=obs.elapsed_s,
                own_elixir=obs.own_elixir,
                hand=obs.hand,
                overtime=obs.overtime,
                time_left_s=obs.time_left_s,
                next_card=obs.next_card,
                units=(),
                towers={},
                screen=obs.screen,
            )
            state = self._state_from(quiet)
            ingest_ms = (time.perf_counter() - started) * 1000.0
            return TickResult(
                state,
                wait_action(),
                None,
                {"ingest": ingest_ms, "decide": 0.0, "execute": 0.0},
            )
        self._ingest(obs)
        self._review_deploys(obs)
        regen = elixir_per_second(multiplier(self.belief.elapsed))
        elixir, hand = self.just_played.correct(obs.elapsed_s, obs.own_elixir, obs.hand, regen)
        obs = replace(obs, own_elixir=elixir, hand=hand)
        ingest_ms = (time.perf_counter() - started) * 1000.0
        state = self._state_from(obs)
        decided = time.perf_counter()
        # 感知每幀都更新。策略若自帶節拍閘，沒到點就回 wait，這裡不再改寫出牌。
        action = self.policy.choose(state)
        if self.laugh is not None and self.laugh.busy and action.kind != "wait":
            # 表情選單蓋住手牌，現在點下去會點到文字。下一次判斷再出。
            action = ActionCommand("wait", reason="emote_menu")
            for policy in (self.policy, getattr(self.policy, "inner", None)):
                if hasattr(policy, "not_played"):
                    policy.not_played()
        action = self._play_or_hold(state, action)
        decide_ms = (time.perf_counter() - decided) * 1000.0
        gesture = None
        exec_ms = 0.0
        if action.kind == "play" and action.card_slot is not None and state.screen == "battle":
            slot = state.hand[int(action.card_slot)]
            if slot.name and action.target_x is not None and action.target_y is not None:
                self.claims.remember(
                    state.elapsed_s,
                    "ally",
                    slot.name,
                    float(action.target_x),
                    float(action.target_y),
                    counted=True,
                )
        if (
            self.humanizer is not None
            and self.calibration is not None
            and action.kind in ("play", "ability")
            and state.screen == "battle"
        ):
            began = time.perf_counter()
            driver_called = False
            try:
                gesture = self._gesture(state, action, obs)
                if gesture is not None and self.execute and self.driver is not None:
                    driver_called = True
                    gesture = after_waiting(gesture, time.perf_counter() - seen_at)
                    self.driver.send(gesture, pace=self.pace)
                    waited = time.perf_counter() - seen_at
                    self._note_sent(state, action, obs.elapsed_s + waited, min(10.0, state.own_elixir + regen * waited))
            except Exception as error:
                if self.on_execution_failure is not None:
                    try:
                        self.on_execution_failure(state, action, gesture, driver_called, error)
                    except Exception as trace_error:
                        error.add_note(f"Decision trace failed: {trace_error}")
                raise
            exec_ms = (time.perf_counter() - began) * 1000.0
        return TickResult(
            state,
            action,
            gesture,
            {"ingest": ingest_ms, "decide": decide_ms, "execute": exec_ms},
        )

    def _note_sent(self, state: GameState, action: ActionCommand, now: float, elixir: float) -> None:
        """手勢在 now 送出。畫面跟上之前，先照遊戲會扣的算。"""
        if action.kind == "ability":
            self.just_played.spend(now, CHAMPION_ABILITIES[action.ability][1], elixir)
            self._ability_hold_until = now + ABILITY_SHOWS_BY_S
            return
        card = state.hand[int(action.card_slot)]
        x, y = float(action.target_x), float(action.target_y)
        self.just_played.note(now, card, elixir, self._landing(card.name, x, y))
        if card.name and self._is_spell(card.name):
            self.just_played.cast(now, card, x, y)

    def _abilities(self, obs: Observation) -> tuple[AbilityState, ...]:
        """按得下去的技能。按鈕亮著，而且剛花掉的聖水扣掉之後仍然夠。"""
        name = obs.ability
        if name is None or obs.elapsed_s < self._ability_hold_until:
            return ()
        if obs.own_elixir + 0.15 < CHAMPION_ABILITIES[name][1]:
            return ()
        body = next((unit.track_id for unit in obs.units if unit.side == "ally" and unit.name == name), None)
        return (AbilityState(name, 0, True, body),)

    def _hold_battle(self, detected: str, *, settlement: bool = False) -> str:
        """進 battle 立刻算。已經在 battle 時，要連續多幀 non_battle 才離開。

        三冠結算不套這段等待。聖水條還在的結算畫面要立刻停手。
        """
        if detected in ("victory", "defeat"):
            self.outcome = detected
            self._screen = detected
            self._non_battle_frames = 0
            return detected
        if settlement:
            self._screen = "non_battle"
            self._non_battle_frames = 0
            return "non_battle"
        if detected == "battle":
            self.outcome = None
            self._screen = "battle"
            self._non_battle_frames = 0
            return "battle"
        if self._screen != "battle":
            self._screen = "non_battle"
            self._non_battle_frames = 0
            return "non_battle"
        self._non_battle_frames += 1
        if self._non_battle_frames < BATTLE_EXIT_FRAMES:
            return "battle"
        self._screen = "non_battle"
        self._non_battle_frames = 0
        return "non_battle"

    def tick_frame(self, frame, elapsed_s: float, *, overtime: bool = False) -> TickResult:
        image = None if frame is None else getattr(frame, "image", None)
        self._seen_at = time.perf_counter() - float(getattr(frame, "grab_s", 0.0) or 0.0)
        settlement = is_settlement_screen(image) if image is not None else False
        detected_screen = detect_screen_state(image, settlement) if image is not None else "non_battle"
        screen = self._hold_battle(detected_screen, settlement=settlement)
        detected = time.perf_counter()
        actual = image
        if self.laugh is not None and screen == "battle" and _phone_size(image):
            image = self.laugh.clear_view(image, elapsed_s)
            if image is not actual:
                frame = replace(frame, image=image)
        # 落兵時鐘、手牌聖水和我方瓦基麗，都和單位偵測同時讀，不多花時間。
        # 別種尺寸的畫面沒有時鐘可比，照舊用單位軌計數。
        clocks = valkyries = brawlers = badges = None
        seen: list[UnitState] = []
        if screen == "battle" and _phone_size(image):
            clocks = self._side_pool.submit(find_enemy_clocks, image)
            badges = self._side_pool.submit(find_badges, image)
            if VALKYRIE in self.own_deck:
                valkyries = self._side_pool.submit(find_own_valkyries, image, self._own_valkyries(elapsed_s))
            if CAGE in self.own_deck:
                brawlers = self._side_pool.submit(find_own_brawlers, image, self._own_brawlers(elapsed_s))
        reading = self._side_pool.submit(self._read_hud, frame)
        if screen != "battle":
            tracked = []
            fresh: list[UnitState] = []
            self.unit_tracker.reset()
            self.claims.clear()
            self.opponent_plays.reset()
            self.field_spells.reset()
            self._deploy_attempts.clear()
            self._reject_until.clear()
        elif isinstance(self.detector, ColorBlobUnitDetector):
            units = self.unit_tracker.update(
                self.detector.detect_units(frame),
                side_of_new=lambda unit: self._resolve_new(unit, elapsed_s, image),
            )
            units = self._with_side_flips(units, image)
            self.claims.observe(units, self.unit_tracker.held, elapsed_s)
            tracked, fresh = self.tracker.update(units)
        else:
            detections = self.detector.detect(frame)
            if valkyries is not None:
                detections = with_own_valkyries(detections, valkyries.result())
            cages = []
            if badges is not None and self.calibration is not None:
                self.just_played.check_badges(elapsed_s, badges.result(), self.calibration)
                cages = self.just_played.standing(elapsed_s, self.calibration, hidden_s=0.0)
            if brawlers is not None:
                detections = with_own_brawlers(detections, brawlers.result(), cages)
                for his in detections:
                    if his.name == BRAWLER:
                        # 牠出來了，牢籠就是破了。
                        out = self._unit_from_detection(frame, his)
                        self.just_played.broke(CAGE, out.x, out.y)
                        self.unit_tracker.forget(CAGE, out.x, out.y)
            if badges is not None and self.calibration is not None:
                detections = with_own_buildings(detections, self.just_played.standing(elapsed_s, self.calibration))
            deck_known = allowed_names(self.own_deck) is not None
            units = seen = [self._unit_from_detection(frame, det) for det in detections]
            faint = []
            if badges is not None:
                if deck_known:
                    faint = [self._unit_from_detection(frame, det) for det in getattr(self.detector, "faint", ())]
                units, faint = trust_badges(units, faint, badges.result(), self.unit_tracker.badge_owners)
            units = self.unit_tracker.update(
                keep_possible(units, self.own_deck, self.unit_tracker.units),
                side_of_new=lambda unit: self._resolve_new(unit, elapsed_s, image),
                trust_ally=deck_known,
            )
            if badges is not None:
                units = self.unit_tracker.follow(
                    badges.result(),
                    self._moved,
                    faint=keep_possible(faint, self.own_deck),
                    sure={tuple(det.bbox) for det in detections if (det.confidence or 0.0) >= SURE_CONFIDENCE},
                    side_of_new=lambda unit: self._resolve_new(unit, elapsed_s, image),
                )
                # 還沒看過血條的都沒受過傷。模型把「沒有血量」當成快死了，不能留空白。
                units = [
                    replace(unit, hp_ratio=1.0) if unit.hp_ratio is None and unit.category != "spell_projectile"
                    else unit for unit in units
                ]
            units = self._with_side_flips(units, image)
            self.claims.observe(units, self.unit_tracker.held, elapsed_s)
            tracked, fresh = self.tracker.update(units)
        by_clock, flying = None, []
        if clocks is not None:
            # 已經不在場上的不投票，只閃過一幀的錯名字才不會被當成對手出的牌。
            by_clock = self.opponent_plays.update(
                elapsed_s, clocks.result(), self._not_gone(tracked), most_elixir=self.belief.elixir_interval().high
            )
            # 我方的硬漢哥布林會被認成火箭，追蹤器才分得出來。
            own_cage = CAGE in self.own_deck
            flying = self.opponent_plays.spells(elapsed_s, [
                *(unit for unit in seen if not (own_cage and unit.name == BRAWLER_READ_AS)),
                *(unit for unit in tracked if own_cage and unit.name == BRAWLER_READ_AS),
            ])
        detect_ms = (time.perf_counter() - detected) * 1000.0
        enemy_plays: list[tuple[str | None, bool | None]] = []
        projectiles: list[str] = []
        own_plays: list[tuple[str, bool | None]] = []
        for unit in fresh:
            if unit.category != "spell_projectile" or unit.side != "enemy":
                continue
            if by_clock is not None and unit.name in FLYING_SPELLS:
                continue
            projectiles.append(unit.name)
        projectiles += flying
        # 牢籠打破後跑出來的硬漢哥布林會被認成火箭；我方剛放的法術也不是對手的。
        projectiles = [
            name for name in projectiles
            if not (name == BRAWLER_READ_AS and self.opponent_plays.has_cage)
            and not self.claims.played_recently("ally", name, elapsed_s, OWN_SPELL_S)
        ]
        for play in self.claims.ready():
            if play.category in ("tower_troop", "spell_projectile") or not self._counts(play.name):
                continue
            # 已經在牌序裡的出牌（自己按下的、或更早記到的）不再加一筆。
            # 偵測軌要活過最短幀數才會出現在 ready()，斷軌重連不會再進這裡。
            if play.side == "enemy" and play.from_detection:
                if by_clock is not None and play.name not in NO_CLOCK:
                    continue
                enemy_plays.append((play.name, play.evolved))
            elif play.side == "ally":
                own_plays.append((play.name, play.evolved))
        spawn_counts = self._spawn_counts()
        enemy_plays = collapse_swarm_plays(enemy_plays, spawn_counts)
        own_plays = collapse_swarm_plays(own_plays, spawn_counts)
        for name, evolved in by_clock or ():
            enemy_plays.append((name if name is not None and self._counts(name) else None, evolved))
        hand, nxt, elixir = reading.result()
        hand = only_deck_cards(hand, self.own_deck)
        towers = self._read_towers(frame, elapsed_s)
        obs = Observation(
            elapsed_s=elapsed_s,
            own_elixir=elixir,
            hand=hand,
            overtime=overtime,
            next_card=nxt,
            units=() if screen != "battle" else self._on_field(elapsed_s, tracked, image) + self._spells_on_field(elapsed_s, seen),
            towers={} if screen != "battle" else towers,
            screen=screen,
            projectiles=() if screen != "battle" else tuple(projectiles),
            enemy_plays=tuple(enemy_plays),
            own_plays=tuple(own_plays),
            ability=self._lit_ability(image) if screen == "battle" else None,
        )
        result = self.tick_observation(obs)
        if self.laugh is not None and actual is not None:
            self._maybe_laugh(actual, result, elapsed_s)
        result.timings_ms["detect"] = detect_ms
        grab_s = 0.0 if frame is None else float(getattr(frame, "grab_s", 0.0) or 0.0)
        result.timings_ms["cap"] = grab_s * 1000.0
        return result

    def _maybe_laugh(self, image, result: TickResult, now: float) -> None:
        """出牌之後才輪到表情。表情出任何錯都只關掉表情，對戰照常。"""
        laugh, state = self.laugh, result.state
        if state.screen != "battle" or not _phone_size(image):
            if laugh.busy:
                laugh.reset()
            return
        if self.driver is None or self.humanizer is None or not self.execute:
            return
        if result.action.kind != "wait":
            return
        try:
            calm = not self._deploy_attempts and self.just_played.settled and quiet(state.units, state.own_elixir)
            spot = laugh.next_tap(now, image, calm)
            if spot is not None:
                self.driver.send(self.humanizer.tap(spot, reaction_s=0.0), pace=self.pace)
        except Exception as error:
            laugh.give_up(f"出錯 {type(error).__name__}: {error}")

    def _not_gone(self, tracked: list[UnitState]) -> tuple[UnitState, ...]:
        gone = {(unit.name, unit.x, unit.y) for unit in self.unit_tracker.gone}
        return tuple(unit for unit in tracked if (unit.name, unit.x, unit.y) not in gone)

    def _on_field(self, elapsed_s: float, tracked: list[UnitState], image) -> tuple[UnitState, ...]:
        """給模型看的單位：死掉的不能一直留著，自己剛放下的不能等偵測器認到才算。

        和訓練時同一套標法：飛行中的法術不算單位，覺醒的自成一類。
        """
        units = self.just_played.mark_evolved(elapsed_s, self._not_gone(tracked))
        to_screen = None if self.calibration is None else self.calibration.arena_to_screen
        units += self.just_played.unseen(elapsed_s, units, image, to_screen)
        return tuple(
            replace(unit, category="evolution") if unit.evolved else unit
            for unit in units if unit.category != "spell_projectile" and not self._is_spell(unit.name)
        )

    def _spells_on_field(self, elapsed_s: float, seen: list[UnitState]) -> tuple[UnitState, ...]:
        if not self.full_view:
            return ()
        centred = []
        for unit in seen:
            if unit.bbox is not None and self.calibration is not None:
                left, top, width, height = unit.bbox
                x, y = self.calibration.screen_to_arena((left + width / 2) * 720, (top + height / 2) * 1280)
                unit = replace(unit, x=x, y=y)
            centred.append(unit)
        return self.just_played.flying(elapsed_s) + self.field_spells.update(
            elapsed_s, centred,
            lambda name: self.claims.played_recently(
                "ally", name, elapsed_s, OWN_FLIGHT_S if name in FLYING_SPELLS else OWN_AREA_S),
            self.calibration,
        )

    def _moved(self, unit: UnitState, dx: float, dy: float) -> UnitState:
        """偵測器漏看、但等級牌還在的單位：在畫面上移了 dx、dy 像素。"""
        if self.calibration is None or unit.bbox is None:
            return unit
        px, py = self.calibration.arena_to_screen(unit.x, unit.y)
        x, y = self.calibration.screen_to_arena(px + dx, py + dy)
        left, top, width, height = unit.bbox
        return replace(unit, x=x, y=y, bbox=(left + dx / 720, top + dy / 1280, width, height))

    def _landing(self, name: str | None, x: float, y: float) -> tuple[UnitState, ...]:
        """這張牌落地時場上多出來的單位。法術、成群的牌和出來的單位另有名字的牌，交給偵測器。"""
        stats = None if self.catalog is None or not name else self.catalog.get(name)
        if stats is None or stats.kind == "spell" or (stats.spawn_count > 1 and name in SPAWNS):
            return ()
        building = stats.kind == "building"
        if building:
            # 建築占 3x3 格，放在最邊邊時遊戲會往場內移；最底下那一排只有國王塔後面能用。
            x, y = min(max(x, 1.5), 16.5), max(y, 2.5)
        return tuple(
            UnitState(
                name=name, category="building" if building else "unit", side="ally",
                x=x + dx, y=y + dy, hp_ratio=1.0, air=stats.air,
            )
            for dx, dy in LANDING_SPOTS.get(stats.spawn_count, ())
        )

    def _own_valkyries(self, elapsed_s: float) -> list[tuple[float, float]]:
        """我方瓦基麗應該在畫面哪裡（頭頂的像素），包含剛落地和剛漏看的。"""
        spots = [
            ((unit.bbox[0] + unit.bbox[2] / 2) * 720, unit.bbox[1] * 1280)
            for unit in self.unit_tracker.units
            if unit.name == VALKYRIE and unit.side == "ally" and unit.bbox is not None
        ]
        if self.calibration is not None:
            for unit in self.just_played.landed(elapsed_s):
                if unit.name == VALKYRIE:
                    px, py = self.calibration.arena_to_screen(unit.x, unit.y)
                    spots.append((px, py - BODY_H))
        return spots

    def _own_brawlers(self, elapsed_s: float) -> list[tuple[float, float]]:
        """我方硬漢哥布林應該在畫面哪裡（身體中央的像素）：牠剛才的位置，和自己放過的牢籠。"""
        spots = [
            ((unit.bbox[0] + unit.bbox[2] / 2) * 720, (unit.bbox[1] + unit.bbox[3] / 2) * 1280)
            for unit in self.unit_tracker.units
            if unit.name == BRAWLER and unit.side == "ally" and unit.bbox is not None
        ]
        if self.calibration is not None:
            for cage in self.just_played.built(elapsed_s, CAGE, CAGE_LASTS_S):
                px, py = self.calibration.arena_to_screen(cage.x, cage.y)
                spots.append((px, py - CAGE_MIDDLE))
        return spots

    def _counts(self, name: str) -> bool:
        if self.catalog is None:
            return True
        stats = self.catalog.get(name)
        return stats is not None and stats.counts_as_play and stats.cost > 0

    def _ingest(self, obs: Observation) -> None:
        for name, evolved in obs.enemy_plays:
            if name is None:
                self.belief.observe_unnamed(obs.elapsed_s)
                continue
            self.belief.observe_card(obs.elapsed_s, name, evolved)
        for spell in obs.projectiles:
            self._note_spell(obs.elapsed_s, spell)
        # 同一幀已經看到投射物時，掉血算它造成的，不再反推第二張法術。
        if not obs.projectiles:
            for damage in obs.damages:
                self.belief.attribute_damage(
                    obs.elapsed_s,
                    damage.amount,
                    explained_by_unit=damage.explained_by_unit,
                )
        if self.hud is not None:
            for name, evolved in obs.own_plays:
                self.hud.note_play(name, evolved)
        self.belief.advance_to(obs.elapsed_s)

    def _note_spell(self, elapsed_s: float, spell: str) -> None:
        last = self._spell_at.get(spell, -999.0)
        if elapsed_s - last < SAME_SPELL_S:
            return
        self._spell_at[spell] = elapsed_s
        self.belief.observe_card(elapsed_s, spell)

    def _lit_ability(self, image) -> str | None:
        return next((name for name in ABILITY_HEROES if name in self.own_deck and ability_ready(image, name)), None)

    def _state_from(self, obs: Observation) -> GameState:
        return GameState(
            elapsed_s=self.belief.elapsed,
            phase=multiplier(self.belief.elapsed),
            own_elixir=obs.own_elixir,
            hand=obs.hand,
            opponent_elixir=self.belief.elixir_interval(),
            opponent_cycle=self.belief.cycle_state(),
            time_left_s=obs.time_left_s,
            overtime=obs.overtime,
            next_card=obs.next_card,
            units=obs.units,
            towers=dict(obs.towers),
            screen=obs.screen,
            own_deck=self.own_deck,
            abilities=self._abilities(obs),
            full_view=self.full_view,
        )

    def _gesture(self, state: GameState, action: ActionCommand, obs: Observation) -> Gesture | None:
        assert self.humanizer is not None and self.calibration is not None
        if action.kind == "ability":
            return self.humanizer.tap(ABILITY_BUTTON, complexity=obs.complexity)
        assert action.card_slot is not None and action.target_x is not None and action.target_y is not None
        slot_xy = self.calibration.slots[action.card_slot]
        target_xy = self.calibration.arena_to_screen(action.target_x, action.target_y)
        names = tuple(slot.name for slot in state.hand)
        mode = "drag" if type(self.driver).__name__ == "MaatouchDriver" else None
        return self.humanizer.plan(
            action,
            slot_xy,
            target_xy,
            state.own_elixir,
            names,
            complexity=obs.complexity,
            mode=mode,
        )

    def _resolve_new(self, unit: UnitState, elapsed_s: float, image=None) -> tuple[str, int | None]:
        return self.claims.resolve_new(unit, elapsed_s, self._seen_side(unit, unit.side, image))

    def _seen_side(self, unit: UnitState, detected: str | None, image) -> str | None:
        """偵測器前綴在留出畫面上比等級牌準，只有它沒給敵我時才讀等級牌。"""
        if detected in ("ally", "enemy"):
            return detected
        if image is None or unit.bbox is None:
            return None
        return badge_side(image, unit.bbox)

    def _with_side_flips(self, units: list[UnitState], image) -> list[UnitState]:
        tracker = self.unit_tracker
        seen = [
            None if held else self._seen_side(unit, side, image)
            for unit, side, held in zip(units, tracker.seen_sides, tracker.held)
        ]
        flips = self.claims.side_flips(units, seen)
        if not flips:
            return units
        tracker.force_sides(flips)
        return [replace(unit, side=flips[unit.track_id]) if unit.track_id in flips else unit for unit in units]

    def _is_spell(self, name: str | None) -> bool:
        if not name or self.catalog is None:
            return False
        stats = self.catalog.get(name)
        return stats is not None and stats.kind == "spell"

    def _floor_deploy(self, state: GameState, action: ActionCommand) -> ActionCommand:
        """國王塔碰撞箱會吃掉壓在塔上的兵，拉到塔前。塔後和兩旁照放，法術仍可指塔。"""
        if action.kind != "play" or action.target_y is None or action.card_slot is None:
            return action
        if not _on_own_king(action):
            return action
        name = state.hand[int(action.card_slot)].name
        if self._is_spell(name):
            return action
        return play_action(
            int(action.card_slot),
            float(action.target_x or 0.0),
            MIN_DEPLOY_Y,
            drag=action.is_drag,
            reason=action.reason,
        )

    def _review_deploys(self, seen: Observation) -> None:
        """要看畫面上真的讀到的聖水和手牌，不是先扣過的。"""
        now = float(seen.elapsed_s)
        elixir = float(seen.own_elixir)
        names = {slot.name for slot in seen.hand if slot.name}
        kept: list[dict] = []
        for attempt in self._deploy_attempts:
            if now - float(attempt["t"]) < REJECT_CONFIRM_S:
                kept.append(attempt)
                continue
            spent = elixir <= float(attempt["elixir"]) - 1.0
            if spent or attempt["card"] not in names:
                continue
            until = now + REJECT_BAN_S
            if attempt["sunk"]:
                self._reject_until[("sunk", attempt["card"])] = until
            else:
                self._reject_until[("tile", attempt["card"], attempt["tile"])] = until
        self._deploy_attempts = kept
        self._reject_until = {key: until for key, until in self._reject_until.items() if until > now}

    def _play_or_hold(self, state: GameState, action: ActionCommand) -> ActionCommand:
        """落點先離開國王塔。聖水沒扣的同一張卡、同一格，短期內不再送。"""
        if action.kind != "play" or action.card_slot is None or action.target_y is None:
            return action
        sunk = _on_own_king(action)
        action = self._floor_deploy(state, action)
        name = state.hand[int(action.card_slot)].name
        if not name or self._is_spell(name):
            return action
        tile = (round(float(action.target_x or 0.0) * 2) / 2.0, round(float(action.target_y or 0.0) * 2) / 2.0)
        now = float(state.elapsed_s)
        banned = self._reject_until.get(("tile", name, tile), 0.0) > now
        if sunk and self._reject_until.get(("sunk", name), 0.0) > now:
            banned = True
        if banned:
            return ActionCommand("wait", reason="rejected")
        self._deploy_attempts.append(
            {
                "t": now,
                "card": name,
                "elixir": float(state.own_elixir),
                "tile": tile,
                "sunk": sunk,
            }
        )
        return action

    def _unit_from_detection(self, frame, det: Detection) -> UnitState:
        if self.calibration is not None:
            # Detection 腳點是擷取畫面內的正規化位置，arena ROI 也是畫面內座標。
            # 桌面客戶區原點（Frame.origin_*）不得加進來，否則會把整張棋盤偏移。
            px = det.foot_x_norm * frame.width
            py = det.foot_y_norm * frame.height
            x, y = self.calibration.screen_to_arena(px, py)
        else:
            x = det.foot_x_norm * 18.0
            y = (1.0 - det.foot_y_norm) * 32.0
        name = resolve_card_name(det.name)
        category, air = det.category, det.air
        stats = None if self.catalog is None else self.catalog.get(name)
        if stats is not None and stats.kind in ("troop", "building") and category not in ("tower_troop", "spell_projectile"):
            # 偵測器只知道少數幾種是建築或會飛，其餘一律當成地面部隊；模型是照卡片資料學的。
            category, air = "building" if stats.kind == "building" else "unit", stats.air
        if stats is not None and stats.kind == "building":
            y += BUILDING_FRONT
        elif air and category == "unit":
            y -= FLYING_LIFT.get(name, 1.0)
        if det.side == "ally":
            y += OWN_FOOT_LOW.get(name, 0.0)
        hp = None
        image = getattr(frame, "image", None)
        if image is not None and not _phone_size(image):
            # 手機大小的畫面由等級牌旁邊的血條決定，框頂上方那一條多半不是血條。
            hp = ratio_above_bbox(image, det.bbox)
        return UnitState(
            name=name,
            category=category,
            side=det.side or "unknown",
            x=x,
            y=y,
            hp_ratio=hp,
            evolved=det.evolved,
            air=air,
            bbox=tuple(float(v) for v in det.bbox),
        )

    def _read_hud(self, frame) -> tuple[tuple[CardSlot, ...], CardSlot | None, float]:
        blank = tuple(CardSlot(index, None, 0, False) for index in range(4))
        if self.hud is None or self.calibration is None or len(self.calibration.hand_rois) != 4:
            return blank, None, 0.0
        image = getattr(frame, "image", None)
        if image is None:
            return blank, None, 0.0
        slots = tuple(
            self.hud.read_slot(crop(image, roi), index)
            for index, roi in enumerate(self.calibration.hand_rois)
        )
        nxt = None
        if self.calibration.next_roi is not None:
            nxt = self.hud.read_slot(crop(image, self.calibration.next_roi), -1)
        elixir = 0.0
        if self.calibration.elixir_roi is not None:
            value = self.hud.read_elixir(image, self.calibration.elixir_roi)
            if value is not None:
                elixir = value
        return slots, nxt, elixir

    def _spawn_counts(self) -> dict[str, int]:
        if self.catalog is None:
            return {}
        return {name: card.spawn_count for name, card in self.catalog.cards.items()}

    def _tower_scales(self, image) -> dict[str, float]:
        """塔血的等級倍率，以自己卡牌的平均等級當 11 級，和訓練時的算法相同。讀不到等級就不調。"""
        scales = {"ally": 1.0, "enemy": 1.0}
        if self.card_level is not None and isinstance(image, np.ndarray) and image.dtype == np.uint8:
            for side, level in zip(scales, self.tower_levels.update(image), strict=True):
                if level is not None:
                    scales[side] = 1.1 ** (level - self.card_level)
        return scales

    def _read_towers(self, frame, elapsed_s: float) -> dict[str, TowerState]:
        if self.calibration is None:
            return {}
        image = getattr(frame, "image", None)
        if image is None:
            return {}
        level = self.calibration.tower_level
        towers: dict[str, TowerState] = {}
        tracked_ratios = None
        if isinstance(image, np.ndarray) and image.shape == (1280, 720, 3) and image.dtype == np.uint8:
            tracked_ratios = self.tower_bar_tracker.update(float(elapsed_s), image)
        scales = self._tower_scales(image)
        for name, roi in self.calibration.tower_rois.items():
            if tracked_ratios is not None:
                ratio = tracked_ratios.get(name)
                # hp uses calibration.tower_level intentionally: model and TacticalGuard damage are calculated at that level.
                hp = None if ratio is None else scales[name.split("_")[0]] * estimate_tower_abs_hp(ratio, name, level)
            else:
                patch = crop(image, roi)
                ratio = hp_ratio(patch)
                digits = None
                if self.digit_reader is not None:
                    digits = self.digit_reader.read(crop(image, digit_band_roi(roi)))
                hp = digits
                if hp is None and ratio is not None:
                    hp = estimate_tower_abs_hp(ratio, name, level)
            troop = "king" if "king" in name else "princess"
            towers[name] = TowerState(hp=None if hp is None else float(hp), hp_ratio=ratio, troop=troop)
        return towers


def _phone_size(image) -> bool:
    """等級牌、時鐘和血條的樣子只在 720x1280 的畫面上比對過。"""
    return getattr(image, "shape", ())[:2] == (1280, 720)


def only_deck_cards(hand: tuple[CardSlot, ...], deck: tuple[str, ...]) -> tuple[CardSlot, ...]:
    """已知牌組時，讀不出是哪張牌的亮格還不能出：不是補牌動畫，就是對戰已經結束的畫面。"""
    if len(set(deck)) != 8:
        return hand
    return tuple(
        slot if slot.name in deck or not (slot.name or slot.ready) else CardSlot(slot.index, None, 0, False)
        for slot in hand
    )


def _bc_weights_path(weights_path: str | None):
    from pathlib import Path

    if not weights_path:
        return None
    path = Path(weights_path)
    if path.is_file():
        return path
    packaged = Path(__file__).resolve().parents[3] / weights_path
    if packaged.is_file():
        return packaged
    return None


def adopt_bc_policy(policy: Policy, weights_path: str | None, *, pure_model: bool = False) -> Policy:
    """models/bc_policy.pt 存在時，用 BCPolicy 換掉過渡期的 RulePolicy，並保留神經網路落點。

    純模型模式把 FirstLight 從 TacticalGuard 裡拆出來，斬殺與幾何吸點都不介入。
    """
    inner = getattr(policy, "inner", None)
    if pure_model:
        if type(policy).__name__ == "FirstLightPolicy":
            return policy
        if inner is not None and type(inner).__name__ == "FirstLightPolicy":
            return inner
    if inner is not None and type(inner).__name__ == "FirstLightPolicy":
        # 手動留下護欄時，FirstLight 的落點仍做貼近幾何校準。
        policy.bypass_geometry_snap = False
        return policy
    from cr_agent.policy.bc_policy import BCPolicy
    from cr_agent.policy.rule_policy import RulePolicy
    from cr_agent.policy.tactical_guard import TacticalGuard

    if isinstance(policy, TacticalGuard) and isinstance(policy.inner, BCPolicy):
        policy.bypass_geometry_snap = True
        return policy
    replaces_rule = isinstance(policy, RulePolicy) or (
        isinstance(policy, TacticalGuard) and isinstance(policy.inner, RulePolicy)
    )
    if not replaces_rule:
        return policy
    path = _bc_weights_path(weights_path)
    if path is None:
        return policy
    loaded = BCPolicy.load(str(path))
    if isinstance(policy, RulePolicy):
        return loaded
    policy.inner = loaded
    policy.bypass_geometry_snap = True
    return policy
