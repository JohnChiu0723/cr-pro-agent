"""Record a throttled CPU-only self-play demonstration, never a training game."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import shutil
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]


def contestants(root, assets, read):
    """Blue plays the user's deck with the adopted version; red is the model this training started from.

    Without an adopted deck version both sides use the starting model and random decks. Only
    round-N/policy.pt is opened: the trainer replaces its other checkpoints in place.
    """
    from start import DECK_TRAIN_OUT, TRAIN_BASE, TRAIN_OUT

    def adopted(folder):
        # In fixture mode the copied state.json is authoritative.
        try:
            state = json.loads(read(root / folder / "state.json"))
            number = state["best_round"]
        except (OSError, ValueError, KeyError, TypeError):
            return None, None, None
        path = assets / folder / f"round-{number}/policy.pt"
        return (path, number, state.get("deck")) if type(number) is int and path.is_file() else (None, None, None)

    general, _, _ = adopted(TRAIN_OUT)
    general = general or assets / TRAIN_BASE
    path, number, deck = adopted(DECK_TRAIN_OUT)
    if path is None or not deck:
        return [(general, "起始模型", None)] * 2
    return [(path, f"第 {number} 版", tuple(deck)), (general, "起始模型", None)]


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40 if args.gentle else 0x4000)  # IDLE or BELOW_NORMAL
    sys.path[:0] = [str(CODE_ROOT), str(CODE_ROOT / "src")]
    import torch

    torch.set_num_threads(2)
    from cr_agent.state.tables import load_catalog
    from launcher_data import read_shared
    from training.crforge_rl import decks, duel
    from training.crforge_rl.sim_policy import BatchedFirstLight, decode_play
    from training.crforge_rl.sim_state import SeatState, convert_observation

    root, assets = args.root.resolve(), args.assets_root.resolve()
    duel.EXTERNAL = assets / "external"
    duel.INSTALL = duel.EXTERNAL / "crforge/env/build/install/env"
    duel.TABLES = duel.EXTERNAL / "crforge-cache/tables/17.456.261213"
    replay = root / "runs/ui/spectate"
    replay.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(str(root / "configs/cards.yaml"))
    rng = random.Random()
    policies = {}
    state_path = root / "runs/crforge/account/state.json"
    state_key = None
    sides = None
    completed = 0
    with duel.open_engine(1) as vector:
        schema = vector.schema
        cache = duel.DeckRowCache(vector)
        read = schema.field
        while args.games == 0 or completed < args.games:
            try:
                st = state_path.stat()
                updated = (st.st_mtime_ns, st.st_size)
            except OSError:
                updated = None
            if sides is None or updated != state_key:
                sides = contestants(root, assets, read_shared)
                state_key = updated
                policies = {path: policies.get(path) or BatchedFirstLight.load(
                    str(path), device="cpu", catalog=catalog, temperature=1.0,
                    bundle_path=str(assets / "models/firstlight/catalog_bundle.pt"),
                    decision_ticks=duel.DECISION_TICKS) for path, _, _ in sides}
            players = [policies[path] for path, _, _ in sides]
            models = [name for _, name, _ in sides]
            selected = [cache(deck or tuple(decks.sample_deck(rng))) for _, _, deck in sides]
            vector.reset([rng.randrange(1, 2**31)], [selected[0]], [selected[1]])
            memories = [SeatState(), SeatState()]
            for seat in (0, 1):
                players[seat].reset(seat)
            game_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(5)
            dest = replay / game_id
            dest.mkdir()
            previous = sorted(p for p in replay.iterdir() if p.is_dir() and not p.is_symlink()
                              and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{10}", p.name))
            for old in previous[:-5]:
                if old != dest:
                    shutil.rmtree(old)
            print(f"示範對局 {game_id}｜{models[0]} 對 {models[1]}｜CPU", flush=True)
            play_counts = [0, 0]
            pending = [deque(maxlen=24), deque(maxlen=24)]
            with (dest / "frames.jsonl").open("x", encoding="utf-8", buffering=1) as output:
                while True:
                    started = time.perf_counter()
                    obs = vector.observations[0]
                    states = [convert_observation(obs[i], schema, cache.names, memories[i]) for i in (0, 1)]
                    tick = int(read(obs[0], "tick"))
                    info = vector.info(0)
                    towers = []
                    for seat in (0, 1):
                        for lane in ("left", "right", "king"):
                            towers.append(dict(side=seat, lane=lane, hp=int(read(obs[seat], f"own_{lane}_hp")),
                                               max=int(read(obs[seat], f"own_{lane}_max_hp")), level=11))
                    events = []
                    for seat in (0, 1):
                        other = obs[1 - seat]
                        count = int(read(other, "enemy_play_count"))
                        delta = min(max(0, count - play_counts[seat]), schema.enemy_play_rows)
                        cards = read(other, "enemy_play_card")[:delta]
                        ages = read(other, "enemy_play_ticks")[:delta]
                        xs = read(other, "enemy_play_x")[:delta]
                        ys = read(other, "enemy_play_y")[:delta]
                        for age, raw_card, px, py in reversed(list(zip(ages, cards, xs, ys))):
                            name = cache.names.resolve(int(raw_card))
                            at = tick - int(age)
                            waiting = [e for e in pending[seat] if e["tick"] <= at and (name is None or e["card"] == name)]
                            placement = waiting[0] if waiting else {}
                            if waiting:
                                pending[seat].remove(placement)
                            name = name or placement.get("card")
                            item = catalog.get(name)
                            x = (18 - px / 1000 if seat == 0 else px / 1000) if px >= 0 else placement.get("x")
                            y = (32 - py / 1000 if seat == 0 else py / 1000) if py >= 0 else placement.get("y")
                            events.append(dict(side=seat, card=name, x=x, y=y,
                                               spell=bool(item and item.kind == "spell"), tick=at))
                        play_counts[seat] = count
                    frame = dict(tick=tick, seconds=round(states[0].elapsed_s, 2), models=models,
                                 sides=[dict(elixir=s.own_elixir, hand=[c.name for c in s.hand],
                                             next=s.next_card.name if s.next_card else None) for s in states],
                                 towers=towers, crowns=[info["crowns_0"], info["crowns_1"]], events=events,
                                 units=[dict(id=u.track_id, name=u.name, side=int(u.side == "enemy"),
                                             x=round(u.x, 3), y=round(u.y, 3), hp=u.hp_ratio, air=u.air,
                                             building=u.category == "building") for u in states[0].units])
                    skip = dest / "next"
                    if skip.exists():
                        frame["result"] = "skipped"
                    elif vector.dones[0]:
                        frame["result"] = ("fault" if vector.fault(0) else "truncated" if info["truncated"]
                                           else "draw" if info["winner"] == schema.winner_draw else int(info["winner"]))
                    output.write(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if "result" in frame:
                        break
                    masks = vector.masks[0]
                    actions = {}
                    for player in dict.fromkeys(players):
                        seats = [i for i in (0, 1) if players[i] is player]
                        actions |= player.act({i: (states[i], masks[i]) for i in seats}, ticks=dict.fromkeys(seats, tick))
                    for seat in (0, 1):
                        action = int(actions[seat])
                        if not 0 <= action < schema.actions or not masks[seat][action]:
                            action = schema.wait
                        if 0 < action < schema.first_ability:
                            slot, x, y = decode_play(action)
                            pending[seat].append(dict(tick=tick, card=states[seat].hand[slot].name,
                                                      x=x + .5 if seat == 0 else 17.5 - x,
                                                      y=y + .5 if seat == 0 else 31.5 - y))
                        vector.actions[0, seat] = action
                    vector.step()
                    speed = args.speed
                    try:
                        chosen = int((replay / "speed").read_text(encoding="ascii"))
                        if chosen in (1, 2, 4):
                            speed = chosen
                    except (OSError, ValueError):
                        pass
                    span = duel.DECISION_TICKS * schema.scales["ms_per_tick"] / 1000 / speed
                    time.sleep(max(0, span - (time.perf_counter() - started)))
            completed += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--assets-root", type=Path, default=CODE_ROOT)
    parser.add_argument("--speed", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--games", type=int, default=0)
    parser.add_argument("--gentle", action="store_true", help="only use processor time nothing else wants")
    args = parser.parse_args()
    if args.games < 0:
        parser.error("--games must not be negative")
    try:
        run(args)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
