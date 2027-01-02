"""Spawn-safe crforge collection; only CPU tensors cross the process boundary."""

from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from copy import copy, deepcopy
import ctypes
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from itertools import count
from pathlib import Path
import random
import signal
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_firstlight_model
from cr_agent.policy.firstlight_v4.tensors import (
    RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)
from cr_agent.state.tables import load_catalog
from .decks import (
    ACCOUNT_DECK,
    DEFAULT_DECK_MIX,
    DEFAULT_POOL,
    FOCUS_DECKS,
    LivePool,
    MIRROR_CHANCE,
    TRAIN_DECKS,
    USER_DECK,
    low_arena_pool,
    sample_matchup,
    sample_opponent_deck,
)
from .duel import DECISION_TICKS, INSTALL, ROOT, TABLES, DeckRowCache, _engine_module
from .inference_server import ask, lead_tower_up
from .live_conditions import GAPS, LIVE_GAPS, Conditions, LevelSampler, busy, give
from .live_view import LiveView
from .ppo_core import MAX_TOKENS, TOKEN_DIM, atomic_save, first_distribution, first_step, shaped_reward
from .sim_policy import BatchedFirstLight, MaskStats, WAIT, decode_play, encode_play, project_play
from .styles import SELF, draw
from .sim_state import NameMap, SeatState, convert_observation
from .vision_noise import NoiseConfig, VisionNoise


EVERLIGHT = ROOT / "models/firstlight/everlight.pt"
OPPONENTS = ("current", "everlight", "snapshot", "scripted")
TRAIN_SEED_LIMIT = 2**30
KING_HP_11 = 4824
# A battle worth replaying: the learner leads by one tower with at most 35 s of regular time left.
LATE_FROM, LATE_UNTIL = 145 * 20, 180 * 20
MOST_TAKE_UPS = 2  # per kept moment, so that no board is practised over and over


def training_seed(seed, game_id):
    """One permutation per run; no collisions within a run before wrapping."""
    return (seed + 0x2C9277B5 * game_id) % TRAIN_SEED_LIMIT


def autocast(device, bf16):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and bf16 else nullcontext()


def process_rss():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss


def full_speed() -> bool:
    """Ask Windows not to move this process to the efficiency cores.

    It does that to programs without a window, which made whole training rounds 1.5x slower.
    """
    if sys.platform != "win32":
        return False
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong)
    # PROCESS_POWER_THROTTLING_STATE: version 1, control execution speed, throttling off.
    state = (ctypes.c_ulong * 3)(1, 1, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state)))


class CleanFeatures:
    """Critic-only data. Both sides' gauges are read from their own observation."""

    def __init__(self, vector):
        self.schema = vector.schema
        self.scalar_names = ("entity.count.true",)
        fields = {f["name"]: f for f in vector.metadata["fields"]["fields"]}
        self.count = fields["entity.count.true"]["offset"]
        self.columns = {name: fields[f"entity.{name}.true"]["offset"]
                        for name in ("hp", "max_hp", "flags", "kind", "side", "y")}
        self.hp_order = [f"own_{tower}" for tower in ("left", "right", "king")]

    def level_scale(self, vector):
        """How strong this battle's levels are next to level 11, from both king towers."""
        maxima = [self.schema.field(vector.observations[0, side], "own_king_max_hp") for side in range(2)]
        return sum(maxima) / (2 * KING_HP_11) if min(maxima) > 0 else 1.

    def __call__(self, vector, seat, info, settings):
        s = self.schema
        block = vector.fields[0]
        n = int(block[self.count])
        cols = {name: block[i:i + n] for name, i in self.columns.items()}
        char = (cols["kind"] == s.kinds["character"]) & ((cols["flags"] & s.flags["alive"]) != 0)
        air = (cols["flags"] & s.flags["air"]) != 0
        building = (cols["flags"] & s.flags["building"]) != 0
        features, towers = [], []
        unit = 1000 * self.level_scale(vector)
        for side in (seat, 1 - seat):
            obs = vector.observations[0, side]
            features.append(s.field(obs, "elixir") / (s.scales["elixir_scale"] * vector.max_elixir))
            hp = [max(0, s.field(obs, f"{name}_hp")) / max(1, s.field(obs, f"{name}_max_hp"))
                  for name in self.hp_order]
            towers.append(sum(hp) / 3.)
            features.extend(hp)
            selected = char & (cols["side"] == side)
            for category in (~air & ~building, air & ~building, building):
                matches = selected & category
                features.extend((np.log1p(np.count_nonzero(matches)), np.log1p(cols["hp"][matches].clip(0).sum() / unit)))
            y = cols["y"][selected]
            norm_y = float(y.mean() / 32_000) if len(y) else .5
            features.append(norm_y if side == 0 else 1. - norm_y)
        own = vector.observations[0, seat]
        features.extend((s.field(own, "time_ms") / 300_000, float(s.field(own, "overtime"))))
        crown_diff = (info[f"crowns_{seat}"] - info[f"crowns_{1 - seat}"]) / 3.
        phi = settings["crown_shaping"] * crown_diff + settings["hp_shaping"] * (towers[0] - towers[1])
        return torch.tensor(features, dtype=torch.float32), phi


class UnitFeatures(CleanFeatures):
    """The plain critic data followed by one token per unit, effect, hand card and pending play."""

    def __init__(self, vector):
        super().__init__(vector)
        fields = {f["name"]: f for f in vector.metadata["fields"]["fields"]}
        self.columns |= {name: fields[f"entity.{name}.true"]["offset"] for name in ("row", "x", "deploy_ms")}
        self.cards = {name: fields[f"own.{name}"]["offset"]
                      for name in ("hand.card", "pending.card", "pending.x", "pending.y")}

    def __call__(self, vector, seat, info, settings):
        plain, phi = super().__call__(vector, seat, info, settings)
        s, block = self.schema, vector.fields[0]
        n = int(block[self.count])
        cols = {name: block[i:i + n] for name, i in self.columns.items()}
        scale = 1000 * self.level_scale(vector)

        def place(x, y):
            x, y = x / s.scales["width_units"], y / s.scales["height_units"]
            return (x, y) if seat == 0 else (1. - x, 1. - y)

        tokens, effects = [], {}
        for i in np.flatnonzero(cols["kind"] != s.kinds["tower"]):
            own = 1. if cols["side"][i] == seat else -1.
            row, spot = int(cols["row"][i]), place(cols["x"][i], cols["y"][i])
            if cols["kind"][i] != s.kinds["character"]:
                group = effects.setdefault((row, own), [0, 0., 0.])
                group[0] += 1
                group[1] += spot[0]
                group[2] += spot[1]
            elif cols["flags"][i] & s.flags["alive"]:
                hp = max(0, int(cols["hp"][i]))
                tokens.append((row, 0, own, *spot, hp / scale, hp / max(1, int(cols["max_hp"][i])), 1.,
                               float(cols["deploy_ms"][i] > 0)))
        tokens = tokens[:MAX_TOKENS - 16]
        for side, own in ((seat, 1.), (1 - seat, -1.)):
            def four(name, side=side):
                return block[self.cards[name] + 4 * side:][:4]
            tokens.extend((int(row), 2, own, 0., 0., 0., 0., 1., 0.) for row in four("hand.card") if row > 0)
            tokens.extend((int(row), 3, own, *place(x, y), 0., 0., 1., 1.) for row, x, y in
                          zip(four("pending.card"), four("pending.x"), four("pending.y"), strict=True) if row > 0)
        tokens.extend((row, 1, own, x / count, y / count, 0., 0., count / 8, 0.)
                      for (row, own), (count, x, y) in effects.items())
        table = torch.zeros(MAX_TOKENS, TOKEN_DIM)
        if tokens:
            table[:len(tokens)] = torch.tensor(tokens[:MAX_TOKENS], dtype=torch.float32)
        return torch.cat((plain, table.flatten())), phi


@dataclass
class Decision:
    obs: object
    initial: object
    action: torch.Tensor
    logp: torch.Tensor
    gate: torch.Tensor
    entropy: torch.Tensor
    candidate_logp: torch.Tensor
    reference: torch.Tensor | None
    features: torch.Tensor
    reward: float
    done: bool
    start: bool
    valid: bool


def _clone_seat(memory, seat_state):
    adapter = copy(memory.adapter)
    for attr in ("previous", "_tower_hurt", "_tower_down", "_tower_ratios", "_own_row"):
        if hasattr(adapter, attr):
            setattr(adapter, attr, copy(getattr(adapter, attr)))
    # The templates themselves are read-only (encode clones every tensor).
    if hasattr(adapter, "_group_templates"):
        adapter._group_templates = adapter._group_templates.copy()
    cloned = copy(memory)
    cloned.adapter = adapter
    cloned.recurrent = RecurrentPolicyStateV4(memory.recurrent.hidden.clone(), memory.recurrent.cell.clone())
    return cloned, deepcopy(seat_state)


def _segment(rows):
    data = {name: torch.stack([getattr(r, name) for r in rows]) for name in
            ("action", "logp", "gate", "entropy", "candidate_logp", "features")}
    data.update({name: torch.tensor([getattr(r, name) for r in rows]) for name in
                 ("reward", "done", "start", "valid")})
    if rows[0].obs is not None:
        data["obs"] = concatenate_padded_tensor_records(tuple(r.obs for r in rows))
        data["initial"] = rows[0].initial
        # Battles taken up again halfway start from the memory they were left with.
        taken_up = {t: r.initial for t, r in enumerate(rows) if t and r.initial is not None}
        if taken_up:
            data["taken_up"] = taken_up
        if rows[0].reference is not None:
            data["reference"] = torch.stack([r.reference for r in rows])
    return data


def trim_padding(obs):
    """Drop unused unit rows. The net masks them, and batches pad again to their own widest row.

    Observations have room for 48 groups and 160 units but usually hold 3 or 4.
    """
    groups = obs.groups
    used = max(1, int(groups.mask.sum(1).max()))
    children = max(1, int(groups.child_mask.sum(1).max()))
    return replace(obs, groups=replace(groups, **{
        f.name: getattr(groups, f.name)[:, :children if f.name.startswith("child_") else used].clone()
        for f in fields(groups)}))


@lru_cache(maxsize=1)
def _evolvable():
    cards = load_catalog(str(ROOT / "configs/cards.yaml")).cards
    return frozenset(name for name, card in cards.items() if card.evo_cycles)


def deck_slots(deck, focus, schema, seed):
    """Slot flags of a deck: the focus deck's own, else up to two of the cards that have an evolution."""
    if tuple(deck) == focus.cards:
        evolved, hero = focus.evolutions, focus.hero
    else:
        able = [card for card in deck if card in _evolvable()]
        rng = random.Random(f"slots-{seed}")
        evolved, hero = rng.sample(able, min(2, len(able))), None
        evolved = evolved[:rng.choices((0, 1, 2), focus.foe_evolutions)[0]]
    return [schema.slot_evolution * (card in evolved) + schema.slot_hero * (card == hero) for card in deck]


class Match:
    def __init__(self, vector, bot, wrapper, deck_cache=None):
        self.vector = vector
        self.bot = bot
        self.wrapper = wrapper
        self.deck_cache = deck_cache if deck_cache is not None else DeckRowCache(vector)
        self.game_index = 0
        self.snapshot = None
        self.style = SELF  # how the opponent plays, see styles.py
        self.own_deck = None
        self.other_deck = None
        self.done = True
        self.store = None  # a second battle that holds the kept moment
        self.kept = None
        self.late = False  # this battle was taken up at a kept moment
        self.hold_until = None  # tick until which the learner cannot play; None before it is drawn
        self.held = False

    def reset(self, kind, snapshot, seat, seed, own_deck, other_deck, settings, levels=None, reactions=None,
              focus=None):
        """``levels`` and ``reactions`` are per physical seat (see live_conditions); None for neither.

        With a ``focus`` that has evolution or hero slots, both sides' evolutions and abilities work.
        """
        self.kind, self.snapshot, self.seat = kind, snapshot, seat
        self.reactions = reactions
        self.levels = None if levels is None else [side.plain for side in levels]
        # What each seat sees of its own and the enemy's tower levels.
        self.tower_scales = [(1., 1.)] * 2 if levels is None or not settings.get("see_levels") else [
            (own.seen_from(own), enemy.seen_from(own)) for own, enemy in (levels, levels[::-1])]
        # Who is told about spells in flight and the units that used to be left out. Versions that never learned
        # with them (the base, an adopted one) keep the view they know.
        self.full_view = [bool(settings.get("full_view")) and (i == seat or kind in ("current", "snapshot", "target"))
                          for i in range(2)]
        setups = {} if levels is None else {f"setup{i}": side.setup() for i, side in enumerate(levels)}
        self.game_seed = seed
        self.own_deck = tuple(own_deck)
        self.other_deck = tuple(other_deck)
        self.rng = np.random.default_rng(seed)
        kind = settings.get("live_noise")
        config = NoiseConfig.measured() if kind == "measured" else NoiseConfig.live() if kind else NoiseConfig()
        self.noise = [VisionNoise(seed * 2 + i, config) if settings["vision_noise"] and
                      (i == seat or settings["opponent_noise"]) else None for i in range(2)]
        self.buttons = focus is not None and focus.slotted  # Whether the policies may use abilities.
        if self.buttons:
            pair = [deck_slots(deck, focus, self.vector.schema, seed) for deck in (self.own_deck, self.other_deck)]
            setups |= {f"slots{i}": slots for i, slots in enumerate(pair if seat == 0 else pair[::-1])}
        own_rows = self.deck_cache(self.own_deck)
        other_rows = self.deck_cache(self.other_deck)
        self.vector.reset([seed], own_rows if seat == 0 else other_rows,
                          other_rows if seat == 0 else own_rows, **setups)
        if self.vector.dones[0]:
            raise RuntimeError(f"crforge reset failed, seed={seed}: {self.vector.fault(0)}")
        self.seat_state = [SeatState(), SeatState()]
        self.memory = [self.wrapper._new_seat(), self.wrapper._new_seat()]
        self.ref = self.wrapper.net.initial_state(1)
        self.start, self.done = True, False
        self.pending = None
        self.late = self.was_kept = self.taken_up = self.held = False
        self.hold_until = None
        self.full = self.full_wait = self.steps = self.chosen = 0
        self.elixir_at_play_sum = 0.
        self.game_index += 1

    KEPT = ("kind", "snapshot", "seat", "levels", "tower_scales", "full_view", "own_deck", "other_deck",
            "buttons", "style", "elixir_at_play_sum")

    def leads_late(self) -> bool:
        """Whether the learner is one side tower ahead near the end of regular time."""
        s, own = self.vector.schema, self.vector.observations[0, self.seat]
        if not LATE_FROM <= int(s.field(own, "tick")) < LATE_UNTIL:
            return False
        down = [sum(s.field(own, f"{who}_{lane}_hp") == 0 for lane in ("left", "right")) for who in ("enemy", "own")]
        return down[0] - down[1] == 1

    def hold(self, rng, share, shortest, longest) -> None:
        """Once per late lead, maybe keep the learner from playing for a while."""
        self.held = self.hold_until != 0 and self.leads_late()
        if not self.held:
            return
        s = self.vector.schema
        tick = int(s.field(self.vector.observations[0, self.seat], "tick"))
        if self.hold_until is None:
            self.hold_until = tick + round(20 * rng.uniform(shortest, longest)) if rng.random() < share else 0
        self.held = tick < self.hold_until

    def keep(self) -> None:
        """Remember this moment; the battle itself goes on. The networks' memories stay with whoever runs them."""
        self.store.fork_from(self.vector, 0, seat=-1, targets=[0], seeds=[self.game_seed])
        self.kept = {name: getattr(self, name) for name in self.KEPT} | self._minds(self.game_seed)
        self.take_ups = 0

    def take_up(self, seed) -> None:
        """Play on from the kept moment, with new chances."""
        self.vector.fork_from(self.store, 0, seat=-1, targets=[0], seeds=[seed])
        self.vector.actions.fill(WAIT)
        self.__dict__.update(self.kept)
        self.__dict__.update(self._minds(seed))
        self.game_seed, self.rng = seed, np.random.default_rng(seed)
        self.take_ups += 1
        if self.take_ups == MOST_TAKE_UPS:
            self.kept = None
        self.start = self.done = False
        self.pending = None
        self.late = self.was_kept = self.taken_up = True
        self.hold_until, self.held = None, False
        self.full = self.full_wait = self.steps = self.chosen = 0
        self.game_index += 1

    def _minds(self, seed) -> dict:
        """Copies of everything the two seats remember."""
        memory, seat_state = zip(*(_clone_seat(*pair) for pair in zip(self.memory, self.seat_state, strict=True)))
        noise = deepcopy(self.noise)
        for side, one in enumerate(noise):
            if one is not None:
                one._rng = random.Random(f"kept-{seed}-{side}")
        return {"memory": list(memory), "seat_state": list(seat_state), "noise": noise,
                "ref": RecurrentPolicyStateV4(self.ref.hidden.clone(), self.ref.cell.clone()),
                "reactions": self.reactions and [r.fork(f"kept-{seed}-{side}") for side, r in enumerate(self.reactions)]}

    def encode(self, side, names):
        v = self.vector
        state = convert_observation(v.observations[0, side], v.schema, names, self.seat_state[side],
                                    self.tower_scales[side], v.masks[0, side][v.schema.first_ability:] if self.buttons else (),
                                    full_view=self.full_view[side])
        if self.noise[side] is not None:
            state = self.noise[side](state)
        adapter = self.memory[side].adapter
        adapter.note_time(state)
        return trim_padding(adapter.encode(state)[0])


def _infer(net, device, rows, *, bf16=False, forced=None, heat=None):
    """Batched inference at one decision tick.

    ``rows`` are ``(match, side, encoded_observation)``; ``side`` may be ``0``,
    ``1`` or ``"ref"`` (the reference-policy recurrent state). ``forced`` is an
    optional per-row list: a 3-element action tensor forces that row, ``None``
    samples it. Mixing sampled and forced rows lets the fixed Everlight
    opponent and the Everlight reference share a single model forward. ``heat`` holds a
    card and tile temperature per row and needs every row to be sampled.
    """
    if not rows:
        return None
    batches = concatenate_padded_tensor_records(tuple(row[2] for row in rows)).to(device)
    states = [m.ref if side == "ref" else m.memory[side].recurrent for m, side, _ in rows]
    hidden = torch.cat([s.hidden for s in states], dim=0)
    cell = torch.cat([s.cell for s in states], dim=0)
    initial = RecurrentPolicyStateV4(hidden=hidden, cell=cell)
    if forced is None:
        with autocast(device, bf16):
            step = first_step(net, batches, initial, heat=heat)
    else:
        sample = [f is None for f in forced]
        if all(sample):
            with autocast(device, bf16):
                step = first_step(net, batches, initial)
        elif not any(sample):
            actions = torch.stack(tuple(f.to(device) for f in forced), dim=0)
            with autocast(device, bf16):
                step = first_step(net, batches, initial, action=actions)
        else:
            padded = [torch.zeros(3, dtype=torch.long, device=device) if f is None else f.to(device)
                      for f in forced]
            actions = torch.stack(padded, dim=0)
            sample_rows = torch.tensor(sample, dtype=torch.bool, device=device)
            with autocast(device, bf16):
                context = net(batches, initial, validate=False)
                step = first_distribution(net, batches, context, action=actions, sample_rows=sample_rows)
    hidden_out, cell_out = step.state.hidden, step.state.cell
    for i, (match, side, _) in enumerate(rows):
        state = RecurrentPolicyStateV4(hidden=hidden_out[i:i + 1].to(device),
                                       cell=cell_out[i:i + 1].to(device))
        if side == "ref":
            match.ref = state
        else:
            match.memory[side].recurrent = state
    return step


def _prefix_step(step, count: int):
    """First ``count`` rows of a step record, enough for ``_commands``."""
    from types import SimpleNamespace
    return SimpleNamespace(action=step.action[:count], grid=step.grid[:count], legal=step.legal[:count])


def _commands(rows, step, stats):
    """Hand each row's sampled action to its battle. ``step`` may be the packed rows themselves."""
    packed = step if isinstance(step, list) else torch.cat(
        (step.action, step.grid[:, None], step.legal[:, None]), 1).cpu().tolist()
    valid, has_legal = [], []
    for (m, side, batch), (gate, c, cell, grid, legal) in zip(rows, packed, strict=True):
        v, adapter = m.vector, m.memory[side].adapter
        proposed, ability = WAIT, 0
        if gate:
            candidates = batch.candidates
            slot = int(candidates.native_hand_slot[0, c])
            ability = int(candidates.ability_vocab_id[0, c])
            x, y = (cell % 18, cell // 18) if grid else (9, 12)
            proposed = (v.schema.first_ability + int(candidates.native_source_entity[0, c]) if ability
                        else encode_play(slot, x, y))
        held = getattr(m, "held", False) and side == m.seat
        if held:
            action = WAIT
        elif ability:  # Offered only while its button works.
            action = proposed if v.masks[0, side][proposed] else WAIT
        else:
            action = project_play(proposed, v.masks[0, side], stats)
        if action == WAIT:
            adapter.remember_wait()
        elif ability:
            adapter.remember_action(int(candidates.visible_card_vocab_id[0, c]),
                                    int(candidates.effective_form[0, c]), -1, ability)
        else:
            actual_cell = (action - 1) % (18 * 32)
            adapter.remember_action(int(candidates.visible_card_vocab_id[0, c]),
                                    int(candidates.effective_form[0, c]), actual_cell)
        v.actions[0, side] = action
        locked = v.schema.field(v.observations[0, side], "play_open_in_ticks") > 0
        valid.append(bool(legal) and not locked and not held and action == proposed)
        has_legal.append(bool(legal))
    return valid, has_legal


def _chosen_card(vector, side, names) -> str:
    """Name of the card the action set for this seat plays, or "ability"."""
    action, schema = int(vector.actions[0, side]), vector.schema
    if action >= schema.first_ability:
        return "ability"
    card = int(schema.field(vector.observations[0, side], "hand_card")[decode_play(action)[0]])
    return names.resolve(card) or f"#{card}"


def _opponent_kind(rng, league, snapshots, guest_share=0.):
    if guest_share and rng.random() < guest_share:
        return "guest"
    kind = rng.choices(OPPONENTS, weights=league, k=1)[0]
    return "everlight" if kind == "snapshot" and not snapshots else kind


def _new_game(match, kind, snapshot, seed, rng, settings, deck_counts, extras):
    """Reset one match: decks, levels and reaction delays for a new battle."""
    levels, reactions = None, None
    target = kind == "target"
    focus = FOCUS_DECKS[settings.get("focus_deck") or "account"] if settings.get("account_deck") else None
    deck_mix = settings.get("deck_mix", DEFAULT_DECK_MIX)
    if focus is None:
        own, other = sample_matchup(rng, deck_mix, deck_counts, MIRROR_CHANCE)
        account = live = False
    else:
        # A share of the battles is at the deck's own levels, where only cards that exist
        # that low can appear; the rest cover every card and level.
        account = target or rng.random() < focus.share
        own, live = focus.cards, False
        if kind == "guest":
            other, live = ACCOUNT_DECK, True
        elif target or (account and rng.random() >= deck_mix[0] / sum(deck_mix)):
            share = extras["conditions"].live_decks
            live = bool(share) and rng.random() < share
            pool = extras["live_pool" if live else "low_pool"] if target or focus.low_arena else DEFAULT_POOL
            other = pool.sample(rng, deck_counts)
        else:
            other = own if account else sample_opponent_deck(rng, own, deck_mix, deck_counts)
    deck_counts.update(own)
    deck_counts.update(other)
    seat = rng.randrange(2)
    conditions = extras["conditions"] if extras else None
    if conditions is not None:
        reactions = conditions.reactions(seed)
        rows = [match.deck_cache(deck) for deck in ((own, other) if seat == 0 else (other, own))]
        if account and conditions.live_levels:
            pair = extras["levels"].sample_account(random.Random(f"levels-{seed}"), focus.levels, rows[1 - seat],
                                                   tower=focus.tower, king=focus.king,
                                                   gaps=focus.gaps or (LIVE_GAPS if live else GAPS))
            levels = pair if seat == 0 else pair[::-1]
        else:
            levels = conditions.levels(extras["levels"], seed, *rows)
    if target:
        own, other, seat = other, own, 1 - seat
    match.reset(kind, snapshot, seat, seed, own, other, settings, levels=levels, reactions=reactions,
                focus=focus)
    match.style = SELF if kind in ("scripted", "guest", "target") else draw(rng, settings.get("opponent_styles"))


def needs_reference(settings, record_policy) -> bool:
    return bool(record_policy and (settings["kl_initial"] > 0 or settings["kl_min"] > 0))


def collect(matches, names, pools, settings, models, paths, rng, actor, iteration, pipe, record_policy,
            deck_counts=None, extras=None, served=False, view=None):
    """Collect each match's quota of learner decisions.

    With reaction delays a chosen card is played 1 to 3 ticks later and the seat neither
    looks nor thinks meanwhile, so a decision lasts until the seat is free again and
    carries the reward of all its ticks. With ``served`` the trainer runs the networks and
    keeps the recurrent states; see inference_server.
    """
    env_of = {id(m): i for i, m in enumerate(matches)}
    device = next(models["current"].parameters()).device
    bf16 = settings["bf16"]
    snapshot_path, snapshots = paths
    quota, extra = divmod(settings["decisions_per_actor"], len(matches))
    limits = [quota + (i < extra) for i in range(len(matches))]
    rows_by_stream = [[] for _ in matches]
    segments = [[] for _ in matches]
    games, fault_decks, timing = [], [], defaultdict(float)
    elixir_at_play_sum, elixir_at_play_count = 0., 0
    if deck_counts is None:
        deck_counts = Counter()
    resolver = {"plain": CleanFeatures, "units": UnitFeatures}[settings.get("critic", "plain")](matches[0].vector)
    mask_stats = MaskStats()
    counts = defaultdict(float)
    active_snapshot = snapshot_path
    need_ref = needs_reference(settings, record_policy) and not settings.get("late_reference")
    max_games = TRAIN_SEED_LIMIT // (settings["actors"] * settings["envs"])
    # Absolute iteration blocks keep the seed namespace disjoint across resume.
    # One environment starts at most one game per decision of its own quota.
    late_share, late_rush = settings.get("late_lead") or (0., 0.)
    late_hold = settings.get("late_hold")
    guest_share = (settings.get("guest") or (None, 0.))[1]
    exploit = settings.get("exploit")
    target_lead_up = exploit and settings.get("anchor_lead_tower_up")
    slowest = extras["conditions"].delays[-1][0] if settings.get("live_delay") else 0
    games_per_rollout = max(limits) * (1 + slowest)
    completed = [0] * len(matches)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for t in count():
        if completed == limits:
            break
        if pipe.poll():
            if pipe.recv() != "stop":
                raise RuntimeError("unexpected actor command during collection")
            return None, active_snapshot
        tick_start = perf_counter()
        active = [(i, m) for i, m in enumerate(matches) if completed[i] < limits[i]]
        groups = defaultdict(list)
        learned, first_rows, new_games = [], [], set()
        keep, take_up = [], []
        for i, m in active:
            if m.done:
                # Without a guest, keep the league draw before the take-up draw for old seeds.
                if exploit:
                    kind = "target"
                else:
                    kind = None if guest_share else _opponent_kind(rng, settings["league"], snapshots)
                if kind == "snapshot" and not served and not any(other.snapshot and not other.done for other in matches):
                    picked = rng.choice(snapshots)
                    if picked != active_snapshot:
                        net = models.get("snapshot")
                        if net is None:
                            net = models["snapshot"] = load_firstlight_model(
                                settings["base"], bundle=m.wrapper.bundle, device=device)
                        # No mmap: Windows keeps memory-mapped checkpoints
                        # locked and blocks later replace/delete.
                        weights = torch.load(picked, map_location="cpu", weights_only=True)
                        net.load_state_dict(weights["model_state_dict"])
                        del weights
                        with autocast(device, bf16):
                            net.refresh_rollout_static_memory()
                        active_snapshot = picked
                episode_id = iteration * games_per_rollout + t
                if episode_id >= max_games:
                    raise RuntimeError("training seed namespace exhausted")
                seed = training_seed(settings["seed"], episode_id * settings["actors"] * len(matches)
                                     + actor * len(matches) + i)
                go_on = bool(m.kept) and rng.random() < late_share
                if go_on:
                    try:
                        m.take_up(seed)
                    except Exception:  # The engine refuses to copy some boards.
                        m.kept, go_on = None, False
                        counts["kept_refused"] += 1
                if go_on:
                    if rng.random() < late_rush and m.kind != "guest":
                        m.style = "rush"
                    take_up.append(i)
                else:
                    if kind is None:
                        kind = _opponent_kind(rng, settings["league"], snapshots, guest_share)
                    _new_game(m, kind, active_snapshot if kind == "snapshot" else None, seed, rng, settings,
                              deck_counts, extras)
                    new_games.update((id(m), side) for side in range(2))
            if late_share and not m.was_kept and m.kind != "scripted" and not busy(m.reactions, m.seat) and m.leads_late():
                m.was_kept = True
                try:
                    m.keep()
                    keep.append(i)
                    counts["kept"] += 1
                except Exception:
                    m.kept = None
                    counts["kept_refused"] += 1
            if late_hold:
                m.hold(rng, *late_hold)
            m.vector.actions.fill(WAIT)
            other = 1 - m.seat
            if not busy(m.reactions, m.seat):
                learner = (m, m.seat, m.encode(m.seat, names))
                if not rows_by_stream[i] or m.taken_up:
                    first_rows.append(m)
                    m.taken_up = False
                learned.append(learner)
                groups["current"].append(learner)
            if busy(m.reactions, other):
                pass
            elif m.kind == "scripted":
                m.vector.actions[0, other] = m.bot(m.vector.observations[0, other], m.vector.masks[0, other], m.rng)
            else:
                obs = m.encode(other, names)
                if m.kind == "target":
                    groups["guest"].append((m, other, lead_tower_up(obs) if target_lead_up else obs))
                else:
                    groups[m.kind].append((m, other, obs))
        timing["encode_and_reset"] += perf_counter() - tick_start
        tick_start = perf_counter()
        initial = {}
        if served:
            rows = [(*row, kind) for kind, group in groups.items() for row in group]
            learner_keys = {(id(m), side) for m, side, _ in learned}
            wanted = {(id(m), m.seat) for m in first_rows} if record_policy else set()
            if rows:
                reply = ask(pipe, rows, envs=env_of, learners=learner_keys, fresh=new_games, want=wanted, keep=keep, take_up=take_up,
                            reference=need_ref)
                valid, has_legal = _commands([row[:3] for row in rows], reply.packed.tolist(), mask_stats)
                keys = [(id(m), side) for m, side, _, _ in rows]
                order = [j for j, key in enumerate(keys) if key in learner_keys]
                learned = [rows[j][:3] for j in order]
                if learned:
                    action = torch.from_numpy(reply.packed[order, :3].copy())
                    numbers = torch.from_numpy(reply.numbers.copy())
                    ref_cpu = None if reply.reference is None else torch.from_numpy(reply.reference.copy())
                    learner_valid = [valid[j] for j in order]
                    learner_legal = [has_legal[j] for j in order]
                wanted_ids = [key[0] for key in keys if key in wanted]
                initial = {key: RecurrentPolicyStateV4(hidden=torch.from_numpy(reply.hidden[j:j + 1].copy()),
                                                       cell=torch.from_numpy(reply.cell[j:j + 1].copy()))
                           for j, key in enumerate(wanted_ids)}
            groups = {}
        if record_policy and first_rows and not served:
            states = [m.memory[m.seat].recurrent for m in first_rows]
            hidden_cpu = torch.cat([s.hidden for s in states], dim=0).to("cpu")
            cell_cpu = torch.cat([s.cell for s in states], dim=0).to("cpu")
            initial = {id(m): RecurrentPolicyStateV4(hidden=hidden_cpu[j:j + 1], cell=cell_cpu[j:j + 1])
                       for j, m in enumerate(first_rows)}
        positions = {id(m): j for j, (m, side, _) in enumerate(learned)}

        # Learner and any "current"-opponent rows share one forward.
        current_group = groups.pop("current", [])
        local = learned and not served
        if current_group:
            step = _infer(models["current"], device, current_group, bf16=bf16)
            valid, has_legal = _commands(current_group, step, mask_stats)
        if local:
            ix = torch.tensor([j for j, (m, side, _) in enumerate(current_group) if side == m.seat],
                              device=device)
            action_gpu = step.action.index_select(0, ix)
            value = torch.stack((step.log_prob, step.gate[:, 1].exp(), step.entropy,
                                 step.candidate.gather(1, step.action[:, 1:2]).squeeze(1)), dim=1)
            numbers = value.index_select(0, ix).cpu()
            learner_valid = [v for v, (m, side, _) in zip(valid, current_group, strict=True) if side == m.seat]
            learner_legal = [v for v, (m, side, _) in zip(has_legal, current_group, strict=True) if side == m.seat]

        everlight_rows = groups.pop("everlight", [])
        for kind, group in groups.items():
            if not group:
                continue
            step_o = _infer(models[kind], device, group, bf16=bf16)
            _commands(group, step_o, mask_stats)

        if not served:
            ref_cpu = None
        if need_ref and local:
            # The fixed Everlight opponent and the Everlight reference share
            # weights: run them as one mixed sample/forced batch.
            n_opp = len(everlight_rows)
            ref_rows = [(m, "ref", obs) for m, _side, obs in learned]
            combined = everlight_rows + ref_rows
            forced = [None] * n_opp + [action_gpu[j] for j in range(len(ref_rows))]
            step_e = _infer(models["everlight"], device, combined, bf16=bf16, forced=forced)
            if n_opp:
                _commands(everlight_rows, _prefix_step(step_e, n_opp), mask_stats)
            if record_policy:
                ref_cpu = torch.cat((step_e.gate[n_opp:], step_e.candidate[n_opp:],
                                     step_e.location[n_opp:]), dim=1).cpu()
        elif everlight_rows:
            step_e = _infer(models["everlight"], device, everlight_rows, bf16=bf16)
            _commands(everlight_rows, step_e, mask_stats)
        if local:
            action = action_gpu.cpu()
        timing["inference"] += perf_counter() - tick_start
        tick_start = perf_counter()
        for i, m in active:
            j = positions.get(id(m))
            vector, side = m.vector, m.seat
            features, phi = resolver(vector, side, vector.info(0), settings)
            rows = rows_by_stream[i]
            schema = vector.schema
            own = vector.observations[0, side]
            elixir = schema.field(own, "elixir")
            if j is not None:
                full = not m.held and elixir >= vector.max_elixir * schema.scales["elixir_scale"]
                wait = vector.actions[0, side] == WAIT
                m.full += int(full)
                m.full_wait += int(full and wait)
                m.steps += int(not m.held)
                m.chosen += int(not wait)
                if not wait and names is not None:
                    counts[f"play:{_chosen_card(vector, side, names)}"] += 1
                counts["held"] += int(m.held)
                counts["full"] += int(full)
                counts["full_wait"] += int(full and wait)
                if full and learner_legal[j]:
                    counts["full_legal"] += 1
                    counts["full_legal_gate_prob_sum"] += float(numbers[j][1])
                logp, gate, entropy, clp = numbers[j].unbind()
                m.pending = Decision(learned[j][2] if record_policy else None, initial.get(id(m)),
                                     action[j], logp, gate, entropy, clp,
                                     ref_cpu[j] if ref_cpu is not None else None, features,
                                     0., False, m.start, learner_valid[j])
                m.start = False
            decision = m.pending
            give(vector, m.reactions)
            # Queued cards can execute on WAIT. Use the pre-cost gauge for the
            # step in which the opposite seat's accepted-play counter advances.
            before_plays = schema.field(vector.observations[0, 1 - side], "enemy_play_count")
            vector.step()
            info = vector.info(0)
            broken = bool(info["fault"] or info["truncated"])
            m.done = broken or bool(vector.dones[0])
            if not broken:
                plays = schema.field(vector.observations[0, 1 - side], "enemy_play_count")
                if plays > before_plays:
                    m.elixir_at_play_sum += float(elixir) * int(plays - before_plays) / schema.scales["elixir_scale"]
            if view and i == 0:
                view.send(m, iteration)
            terminal = None
            if broken:
                # One refused battle must not end an overnight run. It has no result:
                # close the stream with zero reward and keep the row out of the policy loss.
                counts["fault"] += 1
                if m.late:
                    m.kept = None
                if info["fault"]:
                    fault_decks.append({
                        "learner": list(m.own_deck),
                        "opponent": list(m.other_deck),
                        "seed": m.game_seed,
                        "kind": m.kind,
                    })
                if counts["fault"] > max(5, 0.02 * sum(limits)):
                    raise RuntimeError(f"too many crforge faults, last seed={m.game_seed}: {vector.fault(0)}")
                terminal = phi
                after = 0.
                decision.valid = False
            elif m.done:
                winner = info["winner"]
                if winner not in (side, 1 - side, vector.schema.winner_draw):
                    raise RuntimeError(f"unrecognized terminal result {info}")
                won = winner == side
                draw = winner == vector.schema.winner_draw
                terminal = 1. if won else settings["draw_reward"] if draw else -1.
                answers = vector.schema.field(vector.observations[0, side], "enemy_play_count")
                games.append(("late_lead" if m.late else m.kind if m.style == SELF else m.style,
                              "win" if won else "draw" if draw else "loss", plays, m.full, m.full_wait, answers,
                              m.steps, m.chosen))
                # Like plays_per_game, count only completed games, including
                # the inherited prefix when a kept battle is taken up again.
                elixir_at_play_sum += m.elixir_at_play_sum
                elixir_at_play_count += int(plays)
                after = 0.
            else:
                _, after = resolver(vector, side, info, settings)
            decision.reward += shaped_reward(phi, after, settings["gamma"], terminal)
            if busy(m.reactions, side) and not m.done:
                continue
            decision.done = m.done
            m.pending = None
            rows.append(decision)
            completed[i] += 1
            if len(rows) == settings["sequence_length"] or completed[i] == limits[i]:
                segments[i].append(_segment(rows))
                rows.clear()
        timing["sim_features_and_pack"] += perf_counter() - tick_start
    streams = [{"segments": seq, "bootstrap": None if m.done else
                resolver(m.vector, m.seat, m.vector.info(0), settings)[0]}
               for m, seq in zip(matches, segments, strict=True)]
    return {"streams": streams, "games": games, "fault_decks": fault_decks,
            "elixir_at_play_sum": elixir_at_play_sum, "elixir_at_play_count": elixir_at_play_count,
            "timing": dict(timing),
            "decisions": sum(limits), "full_counts": dict(counts), "mask_stats": vars(mask_stats),
            "seconds": perf_counter() - start, "rss_bytes": process_rss(),
            "allocated": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "reserved": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}, active_snapshot


def actor_main(pipe, actor, settings, scratch):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    full_speed()
    torch.set_num_threads(settings["actor_threads"])
    served = settings["actor_device"] == "server"
    device = torch.device("cpu" if served else settings["actor_device"])
    seed = settings["seed"] + 1_000_003 * actor
    torch.manual_seed(seed)
    rng = random.Random(seed)
    try:
        engine = _engine_module()
        config = engine.LadderConfig(decision_ticks=DECISION_TICKS, level=11, tower_level=11)
        bundle = load_catalog_bundle()
        model = load_firstlight_model(settings["base"], bundle=bundle, device=device)
        models = {"current": model}
        if served:
            pass  # The trainer holds every network; this copy only describes the inputs.
        elif settings["league"][1] or settings["league"][2] or settings["kl_initial"] or settings["kl_min"]:
            models["everlight"] = load_firstlight_model(settings["base"], bundle=bundle, device=device)
            with autocast(device, settings["bf16"]):
                models["everlight"].refresh_rollout_static_memory()
        wrapper = BatchedFirstLight(model, bundle, load_catalog(str(ROOT / "configs/cards.yaml")))
        snapshot = None
        with ExitStack() as stack, torch.no_grad():
            def battle():
                # The Python vector API cannot replace the decks of one live
                # slot. Independent 1-wide vectors share this actor's one JVM.
                return stack.enter_context(engine.VectorBattle(
                    1, 1, install=INSTALL, tables=TABLES, config=config, fields=True,
                    jvm_args=("-Xmx1500m", "-XX:ActiveProcessorCount=2"),
                ))

            matches = []
            for _ in range(settings["envs"]):
                v = battle()
                matches.append(Match(v, engine.ScriptedBot().bind(v), wrapper, DeckRowCache(v)))
                if settings.get("late_lead"):
                    matches[-1].store = battle()
            names = NameMap(v.metadata)
            view = LiveView(v) if actor == 0 else None  # The launcher can watch one battle.
            pools = [USER_DECK, *TRAIN_DECKS]
            deck_counts = Counter()
            extras = None
            if settings.get("live_delay") or settings.get("live_levels"):
                sampler, cache = LevelSampler(TABLES), matches[0].deck_cache
                extras = {
                    "conditions": Conditions(settings["live_delay"], settings["live_levels"],
                                             tuple(settings.get("delay_mix") or ()), settings.get("live_decks") or 0.),
                    "levels": sampler,
                    "low_pool": low_arena_pool(sampler.lowest, cache.resolve),
                }
                extras["live_pool"] = LivePool(extras["low_pool"])
            pipe.send(("ready", None))
            while (cmd := pipe.recv()) != "stop":
                iteration, weightfile, snapshots, record_policy = cmd
                # Per-iteration seeding makes the RNG namespace continue across
                # --resume independently of process lifetime.
                iter_seed = settings["seed"] + 1_000_003 * actor + 7_000_013 * iteration
                torch.manual_seed(iter_seed)
                rng = random.Random(iter_seed)
                started = perf_counter()
                if not served:
                    weights = torch.load(weightfile, map_location="cpu", weights_only=True)
                    model.load_state_dict(weights)
                    del weights
                    with autocast(device, settings["bf16"]):
                        model.refresh_rollout_static_memory()
                load_seconds = perf_counter() - started
                result, snapshot = collect(matches, names, pools, settings, models, (snapshot, snapshots),
                                           rng, actor, iteration, pipe, record_policy, deck_counts, extras, served, view)
                if result is None:
                    return
                artifact = Path(scratch) / f"actor-{actor}.pt"
                started = perf_counter()
                atomic_save(result, artifact)
                pipe.send(("result", (str(artifact), load_seconds, perf_counter() - started)))
    except (BrokenPipeError, EOFError):
        return
    except Exception:
        try:
            pipe.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
        raise
    finally:
        pipe.close()
