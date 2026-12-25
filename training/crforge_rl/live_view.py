"""Show one training battle in the launcher while it is being played.

The launcher asks for it by keeping ``runs/ui/live-view.json`` fresh. Only then does the first
actor send its first battle, one datagram per tick, to that port on this computer. Nothing is
waited for or written to disk, and the battle, its random numbers and the rewards are only read.
"""

import json
import socket
from time import monotonic, time

from .duel import ROOT
from .sim_state import NameMap, SeatState, convert_observation
from .styles import SELF


REQUEST = ROOT / "runs/ui/live-view.json"
FRESH = 12.0  # seconds after the last request until sending stops
CHECK = 1.0  # seconds between two looks at the request
FAULTS = 1000  # pictures lost before the view gives up


class LiveView:
    def __init__(self, vector, request=REQUEST):
        self.request, self.names, self.schema = request, NameMap(vector.metadata), vector.schema
        self.address, self.checked, self.game, self.faults = None, -CHECK, None, 0
        self.socket = None

    def wanted(self):
        now = monotonic()
        if now - self.checked >= CHECK:
            self.checked = now
            try:
                if abs(time() - self.request.stat().st_mtime) > FRESH:
                    self.address = None
                elif self.address is None:
                    ask = json.loads(self.request.read_text(encoding="utf-8"))
                    self.address, self.key, self.game = ("127.0.0.1", int(ask["port"])), str(ask["key"]), None
            except (OSError, ValueError, KeyError, TypeError):
                self.address = None
        return self.address is not None

    def send(self, match, iteration):
        """Send the battle as it stands. A fault here costs one picture, never the training."""
        if self.faults >= FAULTS:
            return
        try:
            if self.wanted():
                data = json.dumps(self.frame(match, iteration), ensure_ascii=False, separators=(",", ":"))
                if self.socket is None:
                    self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    self.socket.setblocking(False)
                self.socket.sendto(data.encode("utf-8"), self.address)
        except OSError:
            pass  # the launcher has just closed, or its buffer is full: skip this tick
        except Exception as exc:
            self.faults += 1
            if self.faults in (1, FAULTS):
                print(f"[live view] {'off' if self.faults == FAULTS else 'one picture lost'}: {exc!r}", flush=True)

    def frame(self, match, iteration):
        """The battle seen from the learner's side of the river: the learner is side 0."""
        vector, schema = match.vector, self.schema
        read, order = schema.field, (match.seat, 1 - match.seat)
        obs = [vector.observations[0, seat] for seat in order]
        game = (match.game_seed, match.game_index)
        if game != self.game:  # also when the view is opened in the middle of a battle
            self.game, self.memory = game, (SeatState(), SeatState())
            self.plays = [int(read(obs[1 - side], "enemy_play_count")) for side in (0, 1)]
        states = [convert_observation(obs[side], schema, self.names, self.memory[side]) for side in (0, 1)]
        tick, info = int(read(obs[0], "tick")), vector.info(0)
        events = []
        for side in (0, 1):
            other = obs[1 - side]
            count = int(read(other, "enemy_play_count"))
            new, self.plays[side] = min(max(0, count - self.plays[side]), schema.enemy_play_rows), count
            columns = [read(other, f"enemy_play_{name}")[:new] for name in ("card", "ticks", "x", "y")]
            for card, age, x, y in reversed(list(zip(*columns))):
                known = x >= 0 and y >= 0
                x, y = float(x) / 1000, float(y) / 1000
                events.append(dict(side=side, card=self.names.resolve(int(card)), tick=tick - int(age),
                                   x=round(x if side else 18 - x, 2) if known else None,
                                   y=round(y if side else 32 - y, 2) if known else None))
        result = None
        if match.done:
            winner = info["winner"]
            result = ("fault" if info["fault"] else "truncated" if info["truncated"]
                      else order.index(winner) if winner in order else "draw")
        return dict(
            key=self.key, game=f"{match.game_seed}-{match.game_index}", iteration=iteration, tick=tick,
            seconds=round(states[0].elapsed_s, 2), rival=match.kind if match.style == SELF else match.style,
            sides=[dict(elixir=s.own_elixir, hand=[c.name for c in s.hand],
                        next=s.next_card.name if s.next_card else None) for s in states],
            towers=[dict(side=side, lane=lane, hp=int(read(obs[side], f"own_{lane}_hp")),
                         max=int(read(obs[side], f"own_{lane}_max_hp")))
                    for side in (0, 1) for lane in ("left", "right", "king")],
            crowns=[int(info[f"crowns_{seat}"]) for seat in order], events=events, result=result,
            units=[dict(id=u.track_id, name=u.name, side=int(u.side == "enemy"), x=round(float(u.x), 2),
                        y=round(float(u.y), 2), hp=None if u.hp_ratio is None else round(float(u.hp_ratio), 3), air=bool(u.air),
                        building=u.category == "building") for u in states[0].units])
