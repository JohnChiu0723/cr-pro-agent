"""Bounded game ordering and per-stream positions for recurrent demo replay."""

from dataclasses import dataclass
from itertools import islice
from random import Random

TBPTT = 32
SHUFFLE_SHARDS = 8


class ShuffledGames:
    """Shuffle shard names, then independently shuffle games in each shard window.

    Checkpoints keep window/offset and stable (shard, game) references, not
    observations. At most one window plus the active games are retained.
    """

    def __init__(self, names, read_shard, seed, epoch, position=(0, 0)):
        self.read_shard = read_shard
        self.seed, self.epoch = seed, epoch
        self.shards = sorted(names)
        Random(f"demo/shards/{seed}/{epoch}").shuffle(self.shards)
        self.window, self.offset = position
        self.buffer = None

    @property
    def position(self):
        return self.window, self.offset

    def __iter__(self):
        return self

    def __next__(self):
        while (start := self.window * SHUFFLE_SHARDS) < len(self.shards):
            if self.buffer is None:
                self.buffer = [
                    ((shard, index), game)
                    for shard in self.shards[start:start + SHUFFLE_SHARDS]
                    for index, game in enumerate(self.read_shard(shard))
                ]
                Random(f"demo/games/{self.seed}/{self.epoch}/{self.window}").shuffle(self.buffer)
                self.buffer[:self.offset] = [None] * self.offset
            if self.offset < len(self.buffer):
                item = self.buffer[self.offset]
                self.buffer[self.offset] = None
                self.offset += 1
                return item
            self.buffer = None
            self.window += 1
            self.offset = 0
        raise StopIteration

    def restore(self, refs):
        wanted = {}
        for shard, index in refs:
            wanted.setdefault(shard, set()).add(index)
        games = {}
        for shard, indexes in wanted.items():
            for index, game in enumerate(islice(self.read_shard(shard), max(indexes) + 1)):
                if index in indexes:
                    games[shard, index] = game
        return games


@dataclass
class _ActiveGame:
    ref: object
    game: dict
    segment: int
    offset: int

    @property
    def current(self):
        return self.game["segments"][self.segment]


@dataclass(frozen=True)
class Part:
    slot: int
    match_id: object
    segment: dict
    first: int
    last: int
    reset: bool

    @property
    def length(self):
        return self.last - self.first


class GameStreams:
    """One next segment per live slot, with optional exact real-step budget."""

    def __init__(self, games, width, positions=None):
        self.games = iter(games)
        if positions is None:
            self.slots = [None] * width
        else:
            restored = games.restore(pos[0] for pos in positions if pos is not None)
            self.slots = [
                None if pos is None else _ActiveGame(pos[0], restored[pos[0]], pos[1], pos[2])
                for pos in positions
            ]
        self.exhausted = False

    def positions(self):
        return [None if slot is None else (slot.ref, slot.segment, slot.offset) for slot in self.slots]

    def take(self, budget=None):
        for i, slot in enumerate(self.slots):
            if slot is not None or self.exhausted:
                continue
            for ref, game in self.games:
                if game["segments"]:
                    self.slots[i] = _ActiveGame(ref, game, 0, 0)
                    break
            else:
                self.exhausted = True

        remaining = []
        for slot in self.slots:
            if slot is None:
                remaining.append(0)
                continue
            length = len(slot.current["action"])
            if not 1 <= length <= TBPTT:
                raise ValueError(f"expected a 1–{TBPTT}-step demonstration segment, got {length}")
            remaining.append(length - slot.offset)
        if budget is None or sum(remaining) <= budget:
            lengths = remaining
        else:
            # Take a prefix in time-major order at a quarter/limit boundary.
            lengths = [0] * len(remaining)
            for t in range(max(remaining)):
                for i, length in enumerate(remaining):
                    if t < length:
                        lengths[i] += 1
                        budget -= 1
                    if budget == 0:
                        break
                if budget == 0:
                    break

        result = []
        for i, (slot, length) in enumerate(zip(self.slots, lengths, strict=True)):
            if not length:
                continue
            last = slot.offset + length
            result.append(Part(i, slot.game["match_id"], slot.current, slot.offset, last,
                               slot.segment == 0 and slot.offset == 0))
            if length < remaining[i]:
                slot.offset = last
            elif slot.segment + 1 < len(slot.game["segments"]):
                slot.segment += 1
                slot.offset = 0
            else:
                self.slots[i] = None
        return result
