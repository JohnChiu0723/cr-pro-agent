"""One network process for all collection actors.

Actors simulate and encode on the CPU and send every row of a decision tick in one
request. The trainer answers with whatever requests are waiting as one batch: the
graphics card is several times faster on a few large batches than on many small ones
from competing processes. The recurrent states stay here, one slot per seat.
"""

from __future__ import annotations

import random
import time
from dataclasses import fields, is_dataclass, replace
from multiprocessing import connection
from typing import NamedTuple

import numpy as np
import torch

from cr_agent.estimator.clock import GAMEPLAY_END_S, REGULATION_S
from cr_agent.perception.hp_reader import estimate_tower_abs_hp
from cr_agent.policy.firstlight_v4.config import MATCH_SCALAR_NAMES, TOWER_FEATURE_NAMES
from cr_agent.policy.firstlight_v4.tensors import (
    RecurrentPolicyStateV4,
    _map_tensors,
    concatenate_padded_tensor_records,
)
from .ppo_core import first_distribution
from .styles import MATCH_S, REMAINING, SELF, restyle

LEARNER, CURRENT, EVERLIGHT, SNAPSHOT, GUEST = range(5)
KINDS = {"current": CURRENT, "everlight": EVERLIGHT, "snapshot": SNAPSHOT, "guest": GUEST}
REF_SIDE = 2
LEAD_LATE_S = 145.
_HP, _ACTIVE, _NOW, _FULL = (TOWER_FEATURE_NAMES.index(name) for name in (
    "hitpoints_ratio", "active", "hitpoints_over_5000", "max_hitpoints_over_5000"))
_OVERTIME = MATCH_SCALAR_NAMES.index("overtime_or_sudden_death")


def lead_tower_up(obs):
    """Late in regular time and one side tower ahead, show the fallen enemy tower at full health.

    The live switch of the same name does the same to the live input. A policy that stopped
    playing in those leads can so be the teacher that a new one learns to play them from.
    """
    towers, scalars = obs.towers, obs.match_scalars
    elapsed = GAMEPLAY_END_S - scalars[:, REMAINING] * MATCH_S
    late = (elapsed >= LEAD_LATE_S - 1e-3) & (elapsed < REGULATION_S - 1e-3) & (scalars[:, _OVERTIME] == 0)
    side = towers.mask & (towers.tower_type != 0)
    down = side & (towers.features[..., _HP] <= 0)
    enemy = towers.owner_type == 1
    show = down & enemy & (late & ((down & enemy).sum(1) - (down & ~enemy).sum(1) == 1))[:, None]
    # Two fallen against one: like the live switch, only the first is shown.
    show &= show.long().cumsum(1) == 1
    if not show.any():
        return obs
    full = (towers.features[..., _FULL] * (side & enemy & ~down)).amax(1)
    full = torch.where(full > 0, full, float(estimate_tower_abs_hp(1.0, "princess")) / 5000.)[:, None].expand_as(show)
    features = towers.features.clone()
    for index, value in ((_HP, 1.), (_ACTIVE, 1.), (_NOW, full), (_FULL, full)):
        features[..., index] = torch.where(show, value, features[..., index])
    return replace(obs, towers=replace(towers, features=features))


class Request(NamedTuple):
    obs: object  # one record with NumPy leaves, all rows
    env: np.ndarray
    side: np.ndarray
    kind: np.ndarray
    fresh: np.ndarray  # first decision of a battle: start from an empty memory
    want: np.ndarray  # return the memory before this decision
    style: list  # how each row's side plays, see styles.py
    reference: bool
    keep: np.ndarray  # battles whose memories are set aside as they are before these rows
    take_up: np.ndarray  # battles that go on from the memories set aside


class Reply(NamedTuple):
    packed: np.ndarray  # [rows, 5]: gate, candidate, cell, grid, legal
    numbers: np.ndarray  # [learners, 4]: log prob, play prob, entropy, candidate log prob
    reference: np.ndarray | None  # [learners, logits]
    hidden: np.ndarray
    cell: np.ndarray


def _from_numpy(value):
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    if is_dataclass(value):
        return type(value)(**{f.name: _from_numpy(getattr(value, f.name)) for f in fields(value)})
    return value


def ask(pipe, rows, *, envs, learners, fresh, want, reference, keep=(), take_up=()) -> Reply:
    """Actor side: ``rows`` are ``(match, side, observation, kind)``."""
    obs = concatenate_padded_tensor_records(tuple(row[2] for row in rows))
    ids = [(id(m), side) for m, side, _, _ in rows]
    pipe.send(("infer", Request(
        _map_tensors(obs, lambda x: x.numpy()),
        np.array([envs[id(m)] for m, *_ in rows]), np.array([row[1] for row in rows]),
        np.array([LEARNER if key in learners else KINDS[row[3]] for key, row in zip(ids, rows, strict=True)]),
        np.array([key in fresh for key in ids]), np.array([key in want for key in ids]),
        [SELF if side == m.seat else m.style for m, side, _, _ in rows], reference,
        np.array(keep, dtype=np.int64), np.array(take_up, dtype=np.int64),
    )))
    reply = pipe.recv()
    if reply == "stop":
        raise EOFError("trainer stopped during collection")
    return reply


class PolicyServer:
    def __init__(self, net, reference, settings, device, autocast, load_snapshot, anchor=None, recorder=None, *, guest=None):
        """``reference`` plays the fixed opponent and, without an ``anchor``, is also what the learner is held to."""
        self.net, self.reference, self.anchor, self.device = net, reference, anchor, device
        self.guest = guest
        self.anchor_sees = lead_tower_up if anchor is not None and settings.get("anchor_lead_tower_up") else lambda obs: obs
        self.recorder, self.seen = recorder, None
        self.autocast = lambda: autocast(device, settings["bf16"])
        self.load_snapshot, self.snapshot, self.snapshot_path = load_snapshot, None, None
        self.envs = settings["envs"]
        self.explore = settings.get("explore") or (1., 1.)
        nslots = settings["actors"] * self.envs * 3
        self.references = torch.arange(REF_SIDE, nslots, 3, device=device)  # one per battle, actors in order
        self.reference_before = None
        empty = net.initial_state(nslots, device=device)
        self.hidden, self.cell = empty.hidden, empty.cell
        self.guest_memory = self.guest_kept = None
        if guest is not None:
            empty = guest.initial_state(nslots, device=device)
            self.guest_memory = empty.hidden, empty.cell
        self.kept = None  # the same two tables, made when first needed
        self.rows = self.batches = 0
        self.busy = 0.

    @torch.no_grad()
    def start_iteration(self, seed, snapshots) -> None:
        torch.manual_seed(seed)
        with self.autocast():
            self.net.refresh_rollout_static_memory()
        if snapshots:
            picked = random.Random(seed).choice(snapshots)
            if picked != self.snapshot_path:
                self.snapshot = self.load_snapshot(picked, self.snapshot)
                with self.autocast():
                    self.snapshot.refresh_rollout_static_memory()
                self.snapshot_path = picked
        if self.recorder is not None:
            self.recorder.start()
        self.reference_before = self.hidden[self.references], self.cell[self.references]
        self.rows = self.batches = 0
        self.busy = 0.

    @torch.no_grad()
    def add_reference(self, streams, *, block: int = 1024) -> None:
        """Give every segment of a finished iteration the reference's view of it, as ``answer`` would have.

        During collection the reference sees one tick of a few battles at a time, and every such
        call costs the processor the same as a call with a thousand rows. Nothing in the battle
        waits for its answer, so here it reads whole stretches of all battles at once instead.
        ``streams`` holds one stream per battle, actors in order.
        """
        net, device = self.anchor or self.reference, self.device
        if len(streams) != len(self.references):
            raise ValueError("add_reference needs the stream of every battle")
        alike = {}
        for i, stream in enumerate(streams):
            segments = stream["segments"]
            if any("taken_up" in seg for seg in segments):
                raise ValueError("battles taken up again need the reference during collection")
            alike.setdefault(tuple(len(seg["start"]) for seg in segments), []).append(i)
        # Few enough battles at a time that one segment of each fits in a block.
        groups = [(lengths, members[i:i + width]) for lengths, members in alike.items()
                  for width in [max(1, block // max(lengths, default=1))] for i in range(0, len(members), width)]
        for lengths, members in groups:
            slots = self.references[members]
            state = RecurrentPolicyStateV4(*(table[members] for table in self.reference_before))
            width, first = len(members), 0
            while first < len(lengths):  # As many whole segments as fit in one block.
                last = first + 1
                while last < len(lengths) and sum(lengths[first:last + 1]) * width <= block:
                    last += 1
                parts = [streams[i]["segments"][first:last] for i in members]
                steps = sum(lengths[first:last])
                order = torch.arange(width * steps).view(width, steps).T.flatten()
                obs = concatenate_padded_tensor_records(tuple(
                    seg["obs"] for part in parts for seg in part)).index_select(order).to(device)
                starts, action = (torch.stack([torch.cat([seg[name] for seg in part]) for part in parts], 1).to(device)
                                  for name in ("start", "action"))
                obs = self.anchor_sees(obs)
                with self.autocast():
                    context = net.unroll_core(net.encode_observation(obs, validate=False), state, starts)
                    step = first_distribution(net, obs, context, action=action.flatten(0, 1),
                                              heat=self._heat(torch.ones(len(order), dtype=torch.bool, device=device)))
                state = context.next_state.narrow_batch((steps - 1) * width, width)
                logits = torch.cat((step.gate, step.candidate, step.location), dim=1).float().cpu()
                for part, rows in zip(parts, logits.view(steps, width, -1).unbind(1), strict=True):
                    for seg, own in zip(part, rows.split(lengths[first:last]), strict=True):
                        seg["reference"] = own.clone()
                first = last
            self.hidden[slots], self.cell[slots] = state.hidden.float(), state.cell.float()

    def _heat(self, explores):
        """The learner's choices are opened up; opponents play their networks as they are."""
        if self.explore[0] == self.explore[1] == 1.:
            return None
        return [torch.where(explores, heat, 1.)[:, None] for heat in self.explore]

    def _run(self, net, obs, slots, action=None, sample_rows=None, heat=None, *, memory=None):
        hidden, cell = (self.hidden, self.cell) if memory is None else memory
        state = RecurrentPolicyStateV4(hidden=hidden[slots], cell=cell[slots])
        with self.autocast():
            context = net(obs, state, validate=False)
            step = first_distribution(net, obs, context, action=action, sample_rows=sample_rows, heat=heat)
        hidden[slots], cell[slots] = step.state.hidden.float(), step.state.cell.float()
        self.encoded = context.encoded
        return step

    def _set_aside(self, requests, *, guest_memory=None):
        def slots(name):
            at = np.concatenate([actor * self.envs + getattr(r, name) for actor, r in requests])
            return (torch.from_numpy(at)[:, None] * 3 + torch.arange(3)).flatten().to(self.device)

        keep, take_up = slots("keep"), slots("take_up")

        def transfer(tables, kept):
            if kept is None and len(keep):
                kept = tuple(torch.zeros_like(table) for table in tables)
            for table, saved in zip(tables, kept or ()):
                table[take_up] = saved[take_up]
                saved[keep] = table[keep]
            return kept

        self.kept = transfer((self.hidden, self.cell), self.kept)
        if guest_memory is not None:
            self.guest_kept = transfer(guest_memory, self.guest_kept)

    @torch.no_grad()
    def answer(self, requests: list[tuple[int, Request]]) -> list[Reply]:
        """Reply to several actors' requests, run as one batch."""
        started = time.perf_counter()
        device = self.device
        obs = concatenate_padded_tensor_records(tuple(
            _from_numpy(r.obs) for _, r in requests)).to(device)

        def joined(name):
            return torch.from_numpy(np.concatenate([getattr(r, name) for _, r in requests]))

        kind = joined("kind")

        def rows_of(*kinds):
            return torch.nonzero(sum(kind == k for k in kinds)).flatten().to(device)

        guests = rows_of(GUEST)
        base = torch.from_numpy(np.concatenate([actor * self.envs + r.env for actor, r in requests])) * 3
        slots, refs = (base + joined("side")).to(device), (base + REF_SIDE).to(device)
        fresh, want = joined("fresh").to(device), joined("want").to(device)
        for table in (self.hidden, self.cell):
            table[slots[fresh]] = 0.
            table[refs[fresh & (kind == LEARNER).to(device)]] = 0.
        if len(guests):
            guest_slots = slots[guests]
            reset = guest_slots[fresh[guests]]
            for table in self.guest_memory:
                table[reset] = 0.
        self._set_aside(requests, guest_memory=self.guest_memory)
        before = torch.stack((self.hidden[slots[want]], self.cell[slots[want]])).cpu().numpy()

        packed = torch.zeros((len(kind), 5), dtype=torch.long, device=device)

        styles = [name for _, r in requests for name in r.style]
        styled = any(name != SELF for name in styles)

        def record(rows, step, count=None):
            if styled:
                names = [styles[i] for i in rows.tolist()]
                step = restyle(step, obs.match_scalars.index_select(0, rows), names)
            packed[rows] = torch.cat((step.action, step.grid[:, None], step.legal[:, None]), 1)[:count]

        numbers = logits = None
        current, learners = rows_of(LEARNER, CURRENT), rows_of(LEARNER)
        if len(current):
            learns = (kind == LEARNER).to(device)[current]
            seen = obs.index_select(current)
            step = self._run(self.net, seen, slots[current], heat=self._heat(learns))
            if self.recorder is not None:
                self.seen = seen, self.encoded, step, learns, torch.div(slots[learners], 3, rounding_mode="floor")
            record(current, step)
            value = torch.stack((step.log_prob, step.gate[:, 1].exp(), step.entropy,
                                 step.candidate.gather(1, step.action[:, 1:2]).squeeze(1)), dim=1)
            numbers = value[learns].float().cpu().numpy()
        rows = rows_of(SNAPSHOT)
        if len(rows):
            record(rows, self._run(self.snapshot, obs.index_select(rows), slots[rows]))
        rows = rows_of(EVERLIGHT)
        reference = requests[0][1].reference
        if self.anchor is not None and len(rows):
            record(rows, self._run(self.reference, obs.index_select(rows), slots[rows]))
            rows = rows[:0]
        # Without an anchor the fixed opponent and the reference are the same network: one mixed batch.
        if len(rows) or (reference and len(learners)):
            opponents = len(rows)
            joint = torch.cat((rows, learners)) if reference else rows
            where = torch.cat((slots[rows], refs[learners])) if reference else slots[rows]
            sample = torch.arange(len(joint), device=device) < opponents
            step = self._run(self.anchor or self.reference, self.anchor_sees(obs.index_select(joint)), where, packed[joint, :3], sample,
                             heat=self._heat(~sample))
            record(rows, step, opponents)
            if reference:
                logits = torch.cat((step.gate, step.candidate, step.location), dim=1)[opponents:].float().cpu().numpy()
        if len(guests):
            record(guests, self._run(self.guest, obs.index_select(guests), guest_slots, memory=self.guest_memory))
        packed = packed.cpu().numpy()
        replies, at, learner_at, want_at = [], 0, 0, 0
        for _, r in requests:
            n, k, w = len(r.kind), int((r.kind == LEARNER).sum()), int(r.want.sum())
            replies.append(Reply(
                packed[at:at + n], None if numbers is None else numbers[learner_at:learner_at + k],
                None if logits is None else logits[learner_at:learner_at + k],
                before[0, want_at:want_at + w], before[1, want_at:want_at + w]))
            at, learner_at, want_at = at + n, learner_at + k, want_at + w
        self.rows += len(kind)
        self.batches += 1
        self.busy += time.perf_counter() - started
        return replies

    def serve(self, actors, timeout: float) -> dict[int, tuple]:
        """Answer requests until every actor has sent its result; same return as ``_recv_results``."""
        deadline = time.monotonic() + timeout
        received = {}
        by_conn = {a.conn: a for a in actors}
        while len(received) < len(actors):
            if time.monotonic() > deadline:
                raise TimeoutError("actor collection timed out")
            waiting = []
            for conn in connection.wait([a.conn for a in actors if a.idx not in received], timeout=1.):
                actor = by_conn[conn]
                try:
                    name, value = conn.recv()
                except EOFError:
                    raise RuntimeError(f"actor {actor.idx} exited during collection") from None
                if name == "infer":
                    waiting.append((actor, value))
                elif name == "result":
                    received[actor.idx] = value
                elif name == "error":
                    raise RuntimeError(f"actor {actor.idx} failed during collection:\n{value}")
                else:
                    raise RuntimeError(f"actor {actor.idx} sent unexpected message {name!r}")
            if waiting:
                replies = self.answer([(actor.idx, request) for actor, request in waiting])
                for (actor, _), reply in zip(waiting, replies, strict=True):
                    actor.conn.send(reply)
                if self.seen is not None:  # The actors already play on.
                    self.recorder.add(*self.seen)
                    self.seen = None
            else:
                for a in actors:
                    if a.idx not in received and a.proc.exitcode is not None and not a.conn.poll():
                        raise RuntimeError(f"actor {a.idx} process exited with code {a.proc.exitcode}")
        return received
