"""Fit corrections of when, which and where to play to many recorded iterations of one policy.

Each correction is linear in what the network already sees (``firstlight_v4.advice``).
Its weights are the natural policy gradient step for all recorded decisions together:
a ridge regression of how well a decision turned out on how much each feature spoke for
it. The report shows, for iterations that were left out of the fit, how much better the
corrected choices would have done. With ``--out`` the correction is added to the policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cr_agent.policy.firstlight_v4.advice import Advice, tilt, width
from cr_agent.policy.firstlight_v4.build import load_checkpoint
from cr_agent.policy.firstlight_v4.tensors import GATE_ACT

from .pool import NEVER, unpack_features
from .ppo_core import CRITICS, atomic_save

LAMS = (.95, .97, .99, 1.)
PARTS = ("when", "which", "where")
RIDGE = {"when": 3000., "which": 300., "where": 1000.}
FIT_LAM = {"when": .97, "which": .95, "where": .95}
PLAYS = 20.  # Of the account's deck in a usual battle, to express gains per battle.
GRID = {"when": [(s, limit) for s in (20., 40., 80., 160.) for limit in (1., 2., 4.)],
        "which": [(s, limit) for s in (40., 80., 160., 320.) for limit in (4., 8.)],
        "where": [(s, limit) for s in (40., 80., 160., 320.) for limit in (4., 8.)]}
MAX_RATIO = 8.


def advantages(record: dict, critic, gamma: float, lams=LAMS) -> torch.Tensor:
    """[lams, decisions] generalized advantage estimates."""
    device = next(critic.parameters()).device
    lengths, whole = record["lengths"], record["decisions"]
    streams, steps = len(lengths), int(lengths.max())
    with torch.no_grad():
        values = torch.cat([critic(part.to(device)) for part in unpack_features(record["features"]).split(4096)]).cpu()
        after = critic(record["bootstrap"].to(device)).cpu() * record["open"]
    inside = torch.arange(steps)[None] < lengths[:, None]

    def table(x):
        out = torch.zeros(streams, steps, dtype=torch.float64)
        out[inside] = x.double()
        return out

    value = torch.cat((table(values), torch.zeros(streams, 1).double()), 1)
    value[torch.arange(streams), lengths] = after.double()
    going = 1. - table(whole["done"])
    delta = table(whole["reward"]) + gamma * value[:, 1:] * going - value[:, :-1]
    decay = gamma * torch.tensor(lams, dtype=torch.float64)[:, None]
    result, carry = torch.zeros(len(lams), streams, steps, dtype=torch.float64), torch.zeros(len(lams), streams).double()
    for t in reversed(range(steps)):
        carry = (delta[:, t] + decay * going[:, t] * carry) * inside[:, t]
        result[:, :, t] = carry
    return result[:, inside]


def against_average(options, logp, chosen):
    """[N, K] features of the chosen option minus their average under ``logp``."""
    picked = options.gather(1, chosen[:, None, None].expand(-1, 1, options.shape[2]))[:, 0]
    return picked - (logp.softmax(1)[:, :, None] * options).sum(1)


class Round:
    """The rows of one recorded iteration that a fit uses."""

    def __init__(self, record: dict, critic, gamma: float, device):
        views, whole = record["views"], record["decisions"]
        ok = whole["valid"][views["row"].long()]
        played = views["action"][:, 0] == GATE_ACT
        plays = ok[played]
        self.advantage = advantages(record, critic, gamma)[:, views["row"].long()][:, ok].to(device)
        self.played = played[ok].to(device)
        self.chance = views["chance"][ok].double().to(device)
        self.moments = torch.cat((views["facts"], views["scene"]), 1)[ok].to(device)
        action = views["action"][played][plays].long()
        rows = views["row"][played][plays].long()
        card_logp = whole["candidate_logp"][rows]
        tile_logp = whole["logp"][rows] - whole["gate"][rows].log() - card_logp
        self.card = action[:, 1].to(device)
        tiles = views["tile"][plays].long()
        self.tile = (tiles == action[:, 2:3]).float().argmax(1).to(device)
        self.card_logp, self.tile_logp = (views[k][plays].to(device) for k in ("card_logp", "tile_logp"))
        self.card_memory, self.tile_memory = (views[k][plays].to(device) for k in ("card_memory", "tile_memory"))
        self.card_taken, self.tile_taken = card_logp.double().to(device), tile_logp.double().to(device)


class Fit:
    def __init__(self, rounds: list[Round], heat, folds: int = 10):
        self.rounds, self.heat = rounds, dict(which=heat[0], where=heat[1])
        self.folds = [i % min(folds, len(rounds)) for i in range(len(rounds))]
        self.plays = sum(int(r.played.sum()) for r in rounds)
        self.scale = {part: self._spread(part) for part in PARTS}
        sums = [{part: self._sums(r, part) for part in PARTS} for r in rounds]
        self.sums = {part: [tuple(sum(s[part][k] for s, f in zip(sums, self.folds) if f == fold) for k in range(2))
                            for fold in range(max(self.folds) + 1)] for part in PARTS}

    def _spread(self, part):
        picked = []
        for r in self.rounds:
            x = {"when": r.moments, "which": r.card_memory[r.card_logp > NEVER / 2],
                 "where": r.tile_memory[r.tile_logp > NEVER / 2]}[part]
            picked.append(x[::max(1, len(x) * len(self.rounds) // 200_000)].float())
        x = torch.cat(picked)
        return x.mean(0), x.std(0).clamp_min(1e-2)

    def features(self, r, part):
        mean, scale = self.scale[part]
        x = {"when": r.moments, "which": r.card_memory, "where": r.tile_memory}[part]
        x = ((x.float() - mean) / scale).clamp(-6., 6.)
        return torch.cat((x.new_ones(len(x), 1), x), 1).double() if part == "when" else x.double()

    def _sums(self, r, part):
        """Curvature and gradient of one round."""
        x = self.features(r, part)
        if part == "when":
            z, gain = x * (r.played.double() - r.chance)[:, None], r.advantage
        else:
            logp, chosen = (r.card_logp, r.card) if part == "which" else (r.tile_logp, r.tile)
            z, gain = against_average(x, logp.double(), chosen), r.advantage[:, r.played]
        return z.T @ z, z.T @ gain[LAMS.index(FIT_LAM[part])]

    def solve(self, part, without=None):
        kept = [s for fold, s in enumerate(self.sums[part]) if fold != without]
        curvature, gradient = (sum(s[k] for s in kept) for k in range(2))
        return torch.linalg.solve(curvature + RIDGE[part] * torch.eye(len(gradient)).to(curvature), gradient)

    def judge(self, part, grid):
        """Gain per battle of each (strength, limit) on the folds left out of its fit: rows of a table."""
        total = {point: [torch.zeros(len(LAMS), 2).double(), 0., 0.] for point in grid}
        weights = [self.solve(part, fold) for fold in range(max(self.folds) + 1)] if max(self.folds) else [self.solve(part)]
        for r, fold in zip(self.rounds, self.folds):
            score = self.features(r, part) @ weights[fold]
            for (strength, limit), sums in total.items():
                if part == "when":
                    p, gain = r.chance, r.advantage
                    q = torch.sigmoid(p.logit() + (strength * score).clamp(-limit, limit))
                    change = torch.where(r.played, q / p, (1 - q) / (1 - p)) - 1.
                    moved, shown = q * (q / p).log() + (1 - q) * ((1 - q) / (1 - p)).log(), (q - p).sum()
                else:
                    logp, chosen, taken = ((r.card_logp, r.card, r.card_taken) if part == "which"
                                           else (r.tile_logp, r.tile, r.tile_taken))
                    gain = r.advantage[:, r.played]
                    old = (logp * self.heat[part]).log_softmax(1)  # As the policy plays without exploring.
                    new = tilt(old, (strength * score).float(), limit)
                    after, before = ((x.gather(1, chosen[:, None])[:, 0].double() - taken).exp().clamp(max=MAX_RATIO)
                                     for x in (new, old))
                    change = after - before - (after.mean() - before.mean())
                    moved = (new.exp() * (new - old).clamp(-50, 50)).sum(1)
                    shown = (new.argmax(1) != old.argmax(1)).sum()
                worth = change * gain
                sums[0] += torch.stack((worth.sum(1), (worth ** 2).sum(1)), 1).cpu()
                sums[1] += float(moved.sum())
                sums[2] += float(shown)
        per = PLAYS / self.plays
        return [(point, [(float(s[0]) * per, float(s[1]) ** .5 * per) for s in sums], moved * per, shown * per)
                for point, (sums, moved, shown) in total.items()]

    def advice(self, deck, strengths, limits) -> Advice:
        first = self.rounds[0]
        result = Advice(deck, first.moments.shape[1] - width(len(deck)), first.card_memory.shape[2],
                        first.tile_memory.shape[2], limits)
        for part, strength in zip(PARTS, strengths):
            weight = self.solve(part)
            bias, weight = (weight[0], weight[1:]) if part == "when" else (weight.new_zeros(()), weight)
            mean, scale = self.scale[part]
            getattr(result, part).load_state_dict({
                "mean": mean, "scale": scale, "strength": torch.tensor(float(strength)),
                "weight": weight.float(), "bias": bias.float()})
        return result


def add_to_policy(policy: Path, advice: Advice, target: Path) -> None:
    """Write ``policy`` with one more correction behind those it already has."""
    payload = load_checkpoint(policy)
    contract = dict(payload["contract"])
    earlier = list(contract["play_adapter"].get("advice", ()))
    contract["play_adapter"] = dict(contract["play_adapter"], advice=[*earlier, dict(advice.settings)])
    state = dict(payload["model_state_dict"])
    state |= {f"play_adapter.advice.{len(earlier)}.{k}": v.detach().cpu() for k, v in advice.state_dict().items()}
    atomic_save(dict(payload, contract=contract, model_state_dict=state), target)


def report(fit: Fit, grid=None) -> str:
    lines = [f"{len(fit.rounds)} iterations, {fit.plays} plays; gain per battle on iterations left out, at lambda "
             + " / ".join(map(str, LAMS))]
    for part in PARTS:
        for (strength, limit), gains, moved, shown in fit.judge(part, (grid or GRID)[part]):
            what = f"plays {PLAYS:.0f} -> {PLAYS + shown:.1f}" if part == "when" else f"other favourite {shown / PLAYS:.1%}"
            lines.append(f"{part:6}{strength:5.0f} within {limit:.0f}"
                         + "".join(f"  {mean:+.3f}+-{error:.3f}" for mean, error in gains) + f"  KL {moved:6.2f}  {what}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=Path, nargs="+", required=True, help="files or folders written with --pool")
    parser.add_argument("--critic", type=Path, required=True, help="training checkpoint with the critic to judge with")
    parser.add_argument("--policy", type=Path, help="the policy that played, to be corrected")
    parser.add_argument("--out", type=Path, help="corrected policy; without it only the report is made")
    parser.add_argument("--strengths", type=float, nargs=3, metavar=tuple(p.upper() for p in PARTS))
    parser.add_argument("--limits", type=float, nargs=3, default=(2., 8., 8.), metavar=tuple(p.upper() for p in PARTS),
                        help="largest change of the log odds")
    parser.add_argument("--quiet", action="store_true", help="no report")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.out and not (args.policy and args.strengths):
        parser.error("--out needs --policy and --strengths")
    files = sorted((f for path in args.rounds for f in (path.glob("round-*.pt") if path.is_dir() else [path])),
                   key=lambda f: int(f.stem.split("-")[1]))
    if len(files) < 2:
        parser.error("at least two recorded iterations are needed")
    saved = torch.load(args.critic, map_location="cpu", weights_only=True)
    settings, device = saved["settings"], torch.device(args.device)
    critic = CRITICS[settings["critic"]]().to(device)
    critic.load_state_dict(saved["critic"])
    rounds, players, decks = [], set(), set()
    for path in files:
        record = torch.load(path, map_location="cpu", weights_only=True)
        players.add(record["policy"])
        decks.add(tuple(record["deck"]))
        rounds.append(Round(record, critic, settings["gamma"], device))
    if len(players) != 1 or len(decks) != 1:
        parser.error(f"the iterations were played by different policies or decks: {sorted(players)}")
    fit = Fit(rounds, settings.get("explore") or (1., 1.))
    if not args.quiet:
        print(report(fit), flush=True)
    if args.out:
        add_to_policy(args.policy, fit.advice(decks.pop(), args.strengths, args.limits), args.out)
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
