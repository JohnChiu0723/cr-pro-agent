"""Reconstruct IL_Replay matches and write resumable CPU FirstLight demonstrations."""

from __future__ import annotations

import atexit
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from functools import lru_cache
from hashlib import sha256
import io
import json
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
from random import Random
import re
from time import perf_counter
from types import SimpleNamespace
import zlib

import numpy as np
import pyarrow.parquet as pq
import torch

from cr_agent.policy.firstlight_v4 import tensors
from cr_agent.policy.firstlight_v4.build import load_catalog_bundle, load_checkpoint, model_config_from_mapping
from cr_agent.policy.firstlight_v4.decoding import ShadowCandidateLegality, elixir_multiplier_from_match_scalars
from cr_agent.state.tables import load_catalog
from .duel import DECISION_TICKS, INSTALL, ROOT, TABLES, DeckRowCache, _engine_module
from .live_conditions import Conditions, Levels, WAIT
from .rollout import Match
from .sim_policy import CachedFirstLightAdapter
from .sim_state import SeatState
from .vision_noise import NoiseConfig, VisionNoise


_HOG = {"hog_rider", "skeletons", "cannon", "zap", "fireball", "electro_spirit", "musketeer", "valkyrie"}
_BASE_POLICY = ROOT / "runs/crforge/deck_hog/ppo_v4/block-5.pt"
_SPLITS = ("train", "valid", "held")
_DEAL_SEED = 11
_LEAD = 4
_TICKS_PER_SECOND = 20
_PREFIX_TICKS = 120 * _TICKS_PER_SECOND
_END_TOLERANCE_TICKS = 3 * _TICKS_PER_SECOND
_LOST_AFTER = 40
_LONGEST_DELAY = 3  # decisions, see live_conditions
_WIDTH, _HEIGHT = 18, 32
_CELLS = _WIDTH * _HEIGHT
_SEGMENT = 32
_REPLAY_BATCH = 16  # commit a source in bounded chunks so an interruption loses at most this much
_SHARD_LIMIT = 500_000_000
_SHARD_TARGET = 440_000_000
_VERSION = 5
_WAIT_ACTION = (0, 0, 0)


def _base(card):
    return re.sub(r"-(ev1|hero)$", "", card).replace("-", "_")


def _players(payload):
    battle = payload["battle"]
    return [battle[key]["players"][0] for key in ("team", "opponent")]


def _match_selection(payload):
    battle = payload["battle"]
    if battle["game_mode"] != "Ranked":
        return None, None, (), "not ranked"
    sides = _players(payload)
    if any(side["tower_card"]["card_key"] != "tower-princess" for side in sides):
        return None, None, (), "tower troop"
    decks = [{_base(c["card_key"]) for c in side["deck"]} for side in sides]
    if any("mirror" in deck for deck in decks):
        return None, None, (), "mirror"
    seats = tuple(i for i, deck in enumerate(decks) if "hog_rider" in deck and len(deck & _HOG) >= 5)
    if not seats:
        return None, None, (), "no qualifying deck"
    digest = sha256(json.dumps(payload["events"], sort_keys=True).encode()).hexdigest()
    bucket = int(digest, 16) % 10
    split = "held" if bucket < 4 else "valid" if bucket == 9 else "train"
    if split != "held":
        crowns = [battle[side]["crowns"] for side in ("team", "opponent")]
        seats = tuple(i for i in seats if crowns[i] > crowns[1 - i])
    return digest, split, seats, None if seats else "no qualifying winner"


def _classify(payload, split):
    digest, group, seats, reason = _match_selection(payload)
    return digest, seats if split == group else (), reason if group in (None, split) else "other split"


def _batches(path):
    with pq.ParquetFile(path) as source:
        yield from (batch.column(0) for batch in source.iter_batches(500, columns=["payload_json"]))


def _scan(paths, split, limit):
    """Uniform reservoir of *seats* (not files or matches), in canonical file/row order."""
    rng = Random("human-demo-sampling-v1")
    eligible = Counter(dict.fromkeys(_SPLITS, 0))
    skipped = Counter()
    population = 0
    reservoir = []
    for path in sorted(paths):
        row = 0
        for batch in _batches(path):
            for text in batch.to_pylist():
                try:
                    _, group, seats, reason = _match_selection(json.loads(text))
                except (KeyError, IndexError, TypeError, ValueError):
                    group, seats, reason = None, (), "malformed payload"
                if group is not None:
                    eligible[group] += len(seats)
                if group != split or not seats:
                    skipped[reason or "other split"] += 1
                else:
                    for side in seats:
                        item = (path.name, row, side)
                        population += 1
                        if limit is None or len(reservoir) < limit:
                            reservoir.append(item)
                        elif (slot := rng.randrange(population)) < limit:
                            reservoir[slot] = item
                row += 1
    by_path = defaultdict(lambda: defaultdict(list))
    for name, row, side in sorted(reservoir):
        by_path[name][row].append(side)
    selected = {name: [[row, seats] for row, seats in rows.items()] for name, rows in by_path.items()}
    return selected, dict(eligible), dict(skipped), len(reservoir)


@dataclass(frozen=True)
class ReplayEvent:
    due: int
    card: str | None
    card_id: int = 0
    cell: int = 0


@dataclass(frozen=True)
class Executed:
    tick: int
    native: int
    card: str | None
    card_id: int = 0


@dataclass(frozen=True)
class Frame:
    tick: int
    row: np.ndarray
    mask: np.ndarray


def _target_cell(side, coordinates):
    world = coordinates["native_world_units"]
    x, y = int(world["x"]), int(world["y"])
    x, y = (18000 - x, y) if side == 0 else (x, 32000 - y)
    return min(31, max(0, y // 1000)) * _WIDTH + min(17, max(0, x // 1000))


def _nearest_cell(mask, target):
    cells = np.flatnonzero(mask)
    if not len(cells):
        return None
    distance_sq = (cells % _WIDTH - target % _WIDTH) ** 2 + (cells // _WIDTH - target // _WIDTH) ** 2
    best = distance_sq.argmin()
    return int(cells[best]) if distance_sq[best] <= 4 else None


def _field(vector, side, name):
    return vector.schema.field(vector.observations[0, side], name)


def _trace(vector, pending, sides, replay_ticks, crowns, missed=None):
    """Run both native seats, storing *pre-action* snapshots only for the selected seats."""
    first_ability = vector.schema.first_ability
    frames = {side: [] for side in sides}
    played = {side: [] for side in sides}
    # A mask is permission to give, not proof the play ran. Each seat gives at most
    # one paid command per decision, and the fixed native play delay preserves FIFO.
    inflight = [deque(), deque()]
    placed = [int(_field(vector, 1 - side, "enemy_play_count")) for side in (0, 1)]
    given = []  # (tick, event) of every submitted card
    reasons = []
    paid_loss = False

    def record_missed(reason):
        if missed is not None:
            missed[reason] += 1

    def lose_play(reason):
        nonlocal paid_loss
        paid_loss = True
        record_missed(reason)
        if reason not in reasons:
            reasons.append(reason)

    def miss_ability(side, event):
        record_missed("lost ability")
        if side in played:
            aligned = max(0, -(-event.due // DECISION_TICKS) * DECISION_TICKS)
            played[side].append(Executed(aligned, WAIT, None))

    def before(event):
        # The human had decided by then, up to the longest delay earlier: no wait labels from there on.
        return max(0, event.due - _LONGEST_DELAY * DECISION_TICKS)

    def finish(cutoff, *, native_ended=False):
        # Do not teach waits in a tail whose submitted commands never ran.
        unfinished = [queue[0].tick for queue in inflight if queue]
        if unfinished:
            if native_ended:
                lose_play("unconfirmed play at replay end")
            cutoff = min(cutoff, *unfinished)
        if paid_loss:
            record_missed("lost play")
        if replay_ticks is not None:
            cutoff = min(cutoff, replay_ticks)
        if reasons:
            cutoff = min(cutoff, _PREFIX_TICKS)
        # A play decided before the cut but given after it would leave false waits before the cut.
        waiting = [(float("inf"), event) for queue in pending for event in queue if event.card is not None]
        for tick, event in sorted(given + waiting, key=lambda item: item[0], reverse=True):
            if before(event) < cutoff <= tick:
                cutoff = before(event)
        return (
            {side: [frame for frame in stream if frame.tick < cutoff] for side, stream in frames.items()},
            {side: sorted((item for item in stream if item.tick < cutoff), key=lambda item: item.tick)
             for side, stream in played.items()},
            tuple(reasons),
        )

    while not vector.dones[0]:
        tick = int(_field(vector, 0, "tick"))
        vector.actions.fill(WAIT)
        issued = {}
        if tick % DECISION_TICKS == 0:
            for side, queue in enumerate(pending):
                while queue and queue[0].due <= tick:
                    event = queue[0]
                    expired = tick - event.due > _LOST_AFTER
                    superseded = (len(queue) > 1 and queue[1].due <= tick
                                  and not vector.masks[0, side][first_ability:].any())
                    if event.card is None and (expired or superseded):
                        miss_ability(side, queue.popleft())
                    elif expired:
                        lose_play("play expired")
                        return finish(before(event))
                    else:
                        break
            for side in sides:
                frames[side].append(Frame(tick, vector.observations[0, side].copy(),
                                          vector.masks[0, side].copy()))
            for side, queue in enumerate(pending):
                if not queue or tick < queue[0].due:
                    continue
                event = queue[0]
                mask = vector.masks[0, side]
                if event.card is None:
                    available = np.flatnonzero(mask[first_ability:])
                    native = first_ability + int(available[0]) if len(available) else WAIT
                else:
                    slots = np.flatnonzero(_field(vector, side, "hand_card") == event.card_id)
                    native = WAIT
                    if len(slots):
                        start = 1 + int(slots[0]) * _CELLS
                        cell = _nearest_cell(mask[start:start + _CELLS], event.cell)
                        if cell is not None:
                            native = start + cell
                if native != WAIT:
                    vector.actions[0, side] = native
                    issued[side] = Executed(tick, native, event.card, event.card_id)
        vector.step()
        if vector.dones[0] and vector.fault(0):
            # The failed transition didn't confirm any commands or produce a trustworthy final state.
            reasons.append("engine fault")
            record_missed("engine fault")
            uncertain = [before(event) for queue in pending for event in queue
                         if event.card is not None and event.due <= tick]
            return finish(min(tick, *uncertain) if uncertain else tick)
        refused_at = []
        for side, action in issued.items():
            refused = bool(_field(vector, side, "last_refusal"))
            if action.card is not None:
                if refused:
                    lose_play("play giving refusal")
                    refused_at.append(tick)
                    continue
                inflight[side].append(action)
                given.append((action.tick, pending[side][0]))
            elif refused:
                miss_ability(side, pending[side].popleft())
                continue
            elif side in played:
                played[side].append(action)
            pending[side].popleft()
        for side in (0, 1):
            ran = int(_field(vector, 1 - side, "enemy_play_count"))
            for _ in range(ran - placed[side]):
                if inflight[side]:
                    action = inflight[side].popleft()
                    if side in played:
                        played[side].append(action)
            placed[side] = ran
            if _field(vector, side, "last_run_refusal"):
                lose_play("play run refusal")
                refused_at.append(inflight[side][0].tick if inflight[side] else tick)
        if refused_at:
            return finish(min(refused_at))

    # Schedule and cap against the raw 20 Hz replay clock, not regulation time_ms.
    stop = cutoff = int(_field(vector, 0, "tick"))
    for side, queue in enumerate(pending):
        for event in queue:
            if event.card is None and event.due < stop:
                miss_ability(side, event)
    for reason, blocked in (
        ("play still blocked at replay end", True),
        ("unsubmitted play at replay end", False),
    ):
        uncertain = [before(event) for queue in pending for event in queue
                     if event.card is not None and (event.due < stop) == blocked]
        if uncertain:
            lose_play(reason)
            cutoff = min(cutoff, *uncertain)
    info = vector.info(0)
    if info["truncated"]:
        reasons.append("native replay truncated")
    if (info["crowns_0"], info["crowns_1"]) != crowns:
        reasons.append("crown mismatch")
    if replay_ticks is None:
        reasons.append("missing replay duration")
    elif replay_ticks - stop > _END_TOLERANCE_TICKS + 1e-9:
        reasons.append("ended more than 3 seconds early")
    elif stop - replay_ticks > _END_TOLERANCE_TICKS + 1e-9:
        # Crowns taken after the human game was over say nothing about that game.
        reasons.append("ended more than 3 seconds late")
    return finish(cutoff, native_ended=True)


@dataclass(frozen=True)
class Label:
    tick: int
    obs: tensors.UniversalSemanticBatchV4
    action: tuple[int, int, int]
    valid: bool
    card: str | None = None
    late_lead: bool = False
    late_tied: bool = False


def _late_state(schema, row):
    if (not 145_000 <= schema.field(row, "time_ms") < 180_000 or schema.field(row, "overtime")
            or min(schema.field(row, f"{side}_king_hp") for side in ("own", "enemy")) <= 0):
        return False, False
    own, enemy = (sum(schema.field(row, f"{side}_{lane}_hp") == 0 for lane in ("left", "right"))
                  for side in ("own", "enemy"))
    return enemy - own == 1, enemy == own


def _candidate_for(event, c, frame, schema):
    if event.card is None:
        ability = event.native - schema.first_ability
        rows = c.mask & (c.ability_vocab_id > 0) & (c.native_source_entity == ability)
        cell, native_ok = 0, bool(frame.mask[event.native])
    else:
        cell = (event.native - 1) % _CELLS
        hand = schema.field(frame.row, "hand_card")
        slots = np.flatnonzero(hand == event.card_id)
        if not len(slots):
            return None, cell, False
        slot = int(slots[0])
        rows = c.mask & (c.ability_vocab_id == 0) & (c.native_hand_slot == slot)
        native_ok = bool(frame.mask[1 + slot * _CELLS + cell])
    candidates = rows[0].nonzero().flatten()
    if not len(candidates):
        return None, cell, False
    return int(candidates[0]), cell, native_ok


def _label_rows(match, names, side, frames, played, delays):
    """Relabel sequentially; unlike encoding discarded frames, this preserves noise and memory state."""
    v = match.vector
    schema = v.schema
    adapter = match.memory[side].adapter
    missing_abilities = {event.tick for event in played if event.native == WAIT}
    events = (event for event in played if event.native != WAIT)

    def next_event():
        event = next(events, None)
        delay = next(delays) if event is not None and event.card is not None else 0
        return event, event.tick - delay * DECISION_TICKS if event is not None else 0

    event, begin = next_event()
    busy_until = -1
    for frame in frames:
        tick, row, native_mask = frame.tick, frame.row, frame.mask
        if tick <= busy_until:
            continue
        v.observations[0, side] = row
        v.masks[0, side] = native_mask
        late = _late_state(schema, row)
        obs = match.encode(side, names)
        c = obs.candidates
        # Use the first-command PPO legality mask, plus rollout's native lock check.
        legal = ShadowCandidateLegality(
            c, adapter.config, elixir_multiplier=elixir_multiplier_from_match_scalars(obs.match_scalars)
        ).candidate_mask()[0]
        unlocked = schema.field(row, "play_open_in_ticks") <= 0
        if tick in missing_abilities and (event is None or tick != event.tick):
            adapter.remember_wait()
            yield Label(tick, obs, _WAIT_ACTION, False, None, *late)
            continue
        if event is not None and tick >= begin:
            candidate, cell, native_ok = _candidate_for(event, c, frame, schema)
            scoreable = (
                candidate is not None and native_ok and unlocked and bool(legal[candidate])
                and (int(c.target_mode[0, candidate]) != tensors.TARGET_GRID
                     or bool(c.placement[0, candidate].flatten()[cell]))
            )
            if scoreable or tick == event.tick:
                if candidate is None:
                    adapter.remember_wait()
                    yield Label(tick, obs, _WAIT_ACTION, False, event.card, *late)
                else:
                    ability = int(c.ability_vocab_id[0, candidate])
                    adapter.remember_action(int(c.visible_card_vocab_id[0, candidate]),
                                            int(c.effective_form[0, candidate]), -1 if ability else cell, ability)
                    yield Label(tick, obs, (1, candidate, cell), bool(scoreable and not ability), event.card, *late)
                busy_until = event.tick
                event, begin = next_event()
                continue
        adapter.remember_wait()
        yield Label(tick, obs, _WAIT_ACTION, bool(legal.any()) and unlocked, None, *late)


def _segments(rows):
    chunks = []
    for offset in range(0, len(rows), _SEGMENT):
        block = rows[offset:offset + _SEGMENT]
        obs = tensors.concatenate_padded_tensor_records(tuple(row.obs for row in block))
        start = torch.zeros(len(block), dtype=torch.bool)
        start[0] = offset == 0
        chunks.append(dict(obs=obs, action=torch.tensor([r.action for r in block], dtype=torch.long),
                            valid=torch.tensor([r.valid for r in block], dtype=torch.bool),
                            late_lead=torch.tensor([r.late_lead for r in block], dtype=torch.bool),
                            late_tied=torch.tensor([r.late_tied for r in block], dtype=torch.bool),
                            start=start, cards=[r.card for r in block]))
    return chunks


class _ReplaySkip(Exception):
    """Only fixed aggregate reason strings leave the worker."""


class _Replayer:
    def __init__(self):
        engine = _engine_module()
        self.vector = engine.VectorBattle(
            1, 1, install=INSTALL, tables=TABLES,
            config=engine.LadderConfig(decision_ticks=1, level=11, tower_level=11),
            jvm_args=("-Xmx1500m", "-XX:ActiveProcessorCount=2"),
        )
        atexit.register(self.vector.close)
        self.cache = DeckRowCache(self.vector)
        self.pos = self._deal_order()
        bundle = load_catalog_bundle()
        self.names = dict(bundle.get("name_to_vocab") or {})
        self.raw_ids = tuple(int(c) for c in bundle["raw_card_ids"])
        self.catalog = load_catalog(str(ROOT / "configs/cards.yaml"))
        self.config = model_config_from_mapping(load_checkpoint(_BASE_POLICY)["contract"]["model_config"])
        self.noise = NoiseConfig.measured()

    def _deal_order(self):
        from .decks import FOCUS_DECKS

        v = self.vector
        deck = self.cache(FOCUS_DECKS["hog"].cards)
        v.reset([_DEAL_SEED], deck, deck)
        if v.dones[0]:
            raise RuntimeError("native engine refused reference deck")
        order = []
        for side in range(2):
            cards = list(_field(v, side, "hand_card")) + list(_field(v, side, "queue"))
            indices = {int(card): i for i, card in enumerate(_field(v, side, "deck"))}
            order.append([indices[int(card)] for card in cards])
        return order

    def _setup(self, payload):
        v = self.vector
        events = [deque(), deque()]
        seen = [{}, {}]
        play_count = [0, 0]
        for event in payload["events"]:
            side = int(event["side"] == "opponent")
            due = int(event["replay_tick_20hz"]) - _LEAD
            if event["kind"] == "play_card":
                card = _base(event["card_key"])
                seen[side].setdefault(card, play_count[side])
                play_count[side] += 1
                cid = v.card_id(self.cache.resolve(card))
                events[side].append(ReplayEvent(due, card, cid, _target_cell(side, event["coordinates"])))
            else:
                events[side].append(ReplayEvent(due, None))
        rows, slots, setups = [], [], []
        for side, player in enumerate(_players(payload)):
            info = {_base(c["card_key"]): c for c in player["deck"]}
            if set(seen[side]) - info.keys():
                raise _ReplaySkip("outside deck")
            if len(info) != 8:
                raise _ReplaySkip("deck size")
            deck = [""] * 8
            for i, card in enumerate(sorted(info, key=lambda c: seen[side].get(c, 99))):
                deck[self.pos[side][i]] = card
            rows.append(self.cache(tuple(deck)))
            slots.append([v.schema.slot_evolution * info[c]["card_key"].endswith("-ev1")
                          + v.schema.slot_hero * info[c]["card_key"].endswith("-hero") for c in deck])
            setups.append(Levels(player["tower_card"]["level"], tuple(info[c]["level"] for c in deck)).setup())
        v.reset([_DEAL_SEED], *rows, slots0=slots[0], slots1=slots[1], setup0=setups[0], setup1=setups[1])
        if v.dones[0]:
            raise _ReplaySkip("refused reset")
        return events, any(any(flags) for flags in slots)

    @torch.no_grad()
    def replay(self, payload, digest, sides, split, counts):
        try:
            pending, buttons = self._setup(payload)
        except (IndexError, KeyError, TypeError, ValueError):
            raise _ReplaySkip("unsupported replay setup") from None
        v = self.vector
        duration = payload.get("replay", {}).get("duration", {}).get("timeline_seconds")
        replay_ticks = (duration * _TICKS_PER_SECOND
                        if isinstance(duration, (int, float)) and isfinite(duration) and duration > 0 else None)
        crowns = tuple(payload["battle"][side].get("crowns") for side in ("team", "opponent"))
        frames, played, reasons = _trace(v, pending, sides, replay_ticks, crowns, missed=counts)

        # Equivalent inputs to rollout.Match.encode; replay controls the native simulation
        # independently, so only point Match at the buffered pre-command observations.
        snapshot = SimpleNamespace(schema=v.schema, observations=np.empty_like(v.observations),
                                   masks=np.empty_like(v.masks))
        match = Match(snapshot, None, None, self.cache)
        match.full_view = [True, True]
        match.tower_scales = [(1., 1.)] * 2
        match.buttons = buttons
        match.seat_state = [SeatState(), SeatState()]
        seed = int(digest, 16)
        match.noise = [VisionNoise(seed * 2 + i, self.noise) if i in sides else None for i in range(2)]
        match.memory = [SimpleNamespace(adapter=CachedFirstLightAdapter(
            self.config, self.names, self.raw_ids, self.catalog)) if i in sides else None for i in range(2)]
        reactions = Conditions(live_delay=True, delay_mix=(.22, .77, .01)).reactions(seed)
        for side in sides:
            reaction = reactions[side]
            delays = (reaction.rng.choices(*zip(*reaction.delays))[0] for _ in range(len(played[side])))
            labels = list(_label_rows(match, self.cache.names, side, frames[side], played[side], delays))
            if not labels:
                counts["empty prefix"] += 1
                continue
            yield dict(match_id=digest, side=side, split=split, segments=_segments(labels), truncated=bool(reasons),
                        untrustworthy_reasons=reasons,
                       replay_ticks=frames[side][-1].tick,
                       plays=sum(row.card is not None for row in labels),
                       invalid_plays=sum(row.card is not None and not row.valid for row in labels))


@lru_cache(maxsize=1)
def _replayer():
    torch.set_num_threads(1)
    return _Replayer()


_RECORDS = [tensors.UniversalSemanticBatchV4, tensors.CardSetV4, tensors.TowerSetV4,
            tensors.ActiveEffectSetV4, tensors.BattleGroupSetV4, tensors.EventSetV4, tensors.RelationEdgesV4,
            tensors.PreviousActionV4, tensors.ActionCandidatesV4]


def _atomic(path, write):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json_save(path, data):
    _atomic(path, lambda stream: stream.write(json.dumps(data, indent=2).encode("utf-8")))


def _json_load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pack_game(game):
    return game | {"segments": [seg | {"obs": seg["obs"].to_storage(),
                                       "action": seg["action"].to(torch.int16)} for seg in game["segments"]]}


def _save_shard(path, games):
    _write_shard(path, [_pack_game(game) for game in games])


def _write_shard(path, packed):
    def write(stream):
        raw = io.BytesIO()
        torch.save(packed, raw)
        if raw.tell() > _SHARD_LIMIT:
            raise ValueError("human-demo shard exceeded 500 MB")
        stream.write(zlib.compress(raw.getbuffer(), 1))  # mostly zeros: about 45 times smaller

    _atomic(path, write)


def iter_games(path: Path):
    """Read a completed dataset directory or one trusted-format shard, restoring CPU model input."""
    path = Path(path)
    if path.is_dir():
        summary = _json_load(path / "summary.json")
        for name in summary["shards"]:
            yield from _read_shard(path / name, summary["split"])
    else:
        yield from _read_shard(path)


def _read_shard(path, split=None):
    with torch.serialization.safe_globals(_RECORDS):
        games = torch.load(io.BytesIO(zlib.decompress(path.read_bytes())), map_location="cpu", weights_only=True)
    for game in games:
        if split is not None and game["split"] != split:
            raise ValueError("shard game split differs from dataset summary")
        yield game | {"segments": [seg | {"obs": seg["obs"].to_model_input("cpu"),
                                           "action": seg["action"].long()} for seg in game["segments"]]}


def _tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if isinstance(value, tensors.TensorRecordV4):
        return sum(_tensor_bytes(getattr(value, f.name)) for f in fields(value))
    return 0


def _selected_payloads(path, rows):
    remaining = iter(rows)
    item = next(remaining, None)
    start = 0
    for batch in _batches(path):
        end = start + len(batch)
        while item is not None and item[0] < end:
            yield json.loads(batch[item[0] - start].as_py()), item[1]
            item = next(remaining, None)
        if item is None:
            return
        start = end
    if item is not None:
        raise ValueError("planned dataset row missing")


def _saved_batch(marker, out):
    if marker.exists():
        result = _json_load(marker)
        if all((out / name).is_file() and (out / name).stat().st_size == size
               for name, size in result["shards"]):
            return result
    return None


def _run_source(job):
    path, out, split, rows = job
    chunks = [rows[i:i + _REPLAY_BATCH] for i in range(0, len(rows), _REPLAY_BATCH)]
    prefixes = [f"{path.stem}-{i:04d}" for i in range(len(chunks))]
    markers = [out / f".{prefix}.done.json" for prefix in prefixes]
    done = [_saved_batch(marker, out) for marker in markers]
    missing = [row for result, chunk in zip(done, chunks, strict=True) if result is None for row in chunk]
    payloads = iter(_selected_payloads(path, missing))
    for i, (prefix, marker, chunk) in enumerate(zip(prefixes, markers, chunks, strict=True)):
        if done[i] is None:
            done[i] = _run_batch(prefix, out, split, chunk, payloads)
            _json_save(marker, done[i])
    return done


def _run_batch(prefix, out, split, chunk, payloads):
    begun = perf_counter()
    buffered, shards = [], []
    size = 0
    stats, skips, trust_failures = Counter(), Counter(), Counter()

    def flush():
        name = f"{prefix}-{len(shards):02d}.pt"
        target = out / name
        _write_shard(target, buffered)
        shards.append([name, target.stat().st_size])
        buffered.clear()

    for _ in chunk:
        payload, sides = next(payloads)
        digest, eligible, _ = _classify(payload, split)
        if not set(sides) <= set(eligible):
            raise ValueError("source no longer matches the selection plan")
        try:
            for game in _replayer().replay(payload, digest, sides, split, skips):
                stats["seats"] += 1
                stats["truncated"] += int(game["truncated"])
                reasons = game["untrustworthy_reasons"]
                stats["full_trustworthy_seats"] += int(not reasons)
                trust_failures.update(reasons)
                stats["plays"] += game["plays"]
                stats["invalid_plays"] += game["invalid_plays"]
                late_lead_steps = 0
                for seg in game["segments"]:
                    stats["steps"] += len(seg["cards"])
                    stats["valid_steps"] += int(seg["valid"].sum())
                    lead = seg["late_lead"]
                    late_lead_steps += int(lead.sum())
                    stats["late_lead_valid_steps"] += int((lead & seg["valid"]).sum())
                    stats["late_lead_plays"] += sum(in_lead and card is not None
                                                    for in_lead, card in zip(lead.tolist(), seg["cards"], strict=True))
                stats["late_lead_steps"] += late_lead_steps
                stats["late_lead_seats"] += int(late_lead_steps > 0)
                packed = _pack_game(game)
                estimate = sum(_tensor_bytes(s["obs"]) + _tensor_bytes(s["action"]) + 16_384
                               for s in packed["segments"])
                if buffered and size + estimate > _SHARD_TARGET:
                    flush()
                    size = 0
                buffered.append(packed)
                size += estimate
        except _ReplaySkip as exc:
            skips[str(exc)] += len(sides)
    if buffered:
        flush()
    return {"shards": shards, "stats": dict(stats), "skipped": dict(skips), "untrustworthy_reasons": dict(trust_failures),
            "replay_worker_seconds": perf_counter() - begun}


def convert(args) -> int:
    """CLI implementation; a saved plan binds resumption to the original input and selection."""
    begun = perf_counter()
    data, out = Path(args.data).resolve(), Path(args.out).resolve()
    if out.is_relative_to((ROOT / "models").resolve()):
        raise ValueError("conversion output must not be under models/")
    split, workers, limit = args.split, args.workers, args.limit
    if split not in _SPLITS or workers < 1 or (limit is not None and limit < 0):
        raise ValueError("expected train|valid|held, positive workers and nonnegative limit")
    sources = sorted(data.glob("part-*.parquet")) if data.is_dir() else [data] if data.is_file() else []
    if not sources:
        raise FileNotFoundError("no replay parquet files found")
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / ".plan.json"
    signature = {"version": _VERSION, "split": split, "limit": limit, "data": str(data),
                 "sources": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sources]}
    if plan_path.exists():
        plan = _json_load(plan_path)
        if plan["signature"] != signature:
            raise ValueError("output contains a different dataset selection; use a new output directory")
    else:
        if any(out.iterdir()):
            raise ValueError("output directory is nonempty and has no resumable selection plan")
        selected, eligible, skipped, sampled = _scan(sources, split, limit)
        plan = {"signature": signature, "selected": selected, "eligible": eligible,
                "scan_skipped": skipped, "sampled": sampled, "scan_seconds": perf_counter() - begun}
        _json_save(plan_path, plan)
    jobs = [(path, out, split, plan["selected"][path.name]) for path in sources if path.name in plan["selected"]]
    replay_start = perf_counter()
    if workers == 1 or not jobs:
        results = list(map(_run_source, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_run_source, jobs))
    replay_seconds = perf_counter() - replay_start
    totals = Counter(dict.fromkeys(("seats", "truncated", "steps", "plays", "invalid_plays", "valid_steps",
                                   "full_trustworthy_seats", "late_lead_steps", "late_lead_valid_steps",
                                   "late_lead_plays", "late_lead_seats"), 0))
    skips, trust_failures = Counter(), Counter()
    shards, num_bytes, worker_seconds = [], 0, 0.
    for source in results:
        for batch in source:
            totals.update(batch["stats"])
            skips.update(batch["skipped"])
            trust_failures.update(batch["untrustworthy_reasons"])
            worker_seconds += batch["replay_worker_seconds"]
            for name, size in batch["shards"]:
                shards.append(name)
                num_bytes += size
    elapsed = perf_counter() - begun
    summary_path = out / "summary.json"
    if summary_path.exists():
        previous = _json_load(summary_path)
        if (previous["shards"] == shards and previous["bytes"] == num_bytes
                and previous["replay_worker_seconds"] == worker_seconds):
            return 0
    summary = dict(totals) | {
        "version": _VERSION, "split": split, "eligible": plan["eligible"], "sampled_seats": plan["sampled"],
        "full_trustworthy_fraction": totals["full_trustworthy_seats"] / totals["seats"] if totals["seats"] else 0.,
        "untrustworthy_reasons": dict(trust_failures),
        "elapsed_seconds": elapsed, "scan_seconds": plan["scan_seconds"], "replay_seconds": replay_seconds,
        "replay_worker_seconds": worker_seconds,
        "seats_per_worker_second": totals["seats"] / worker_seconds if worker_seconds else 0.,
        "steps_per_worker_second": totals["steps"] / worker_seconds if worker_seconds else 0.,
        "scan_skipped": plan["scan_skipped"], "skipped": dict(skips), "shards": shards, "bytes": num_bytes,
    }
    _json_save(summary_path, summary)
    return 0
