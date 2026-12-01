"""行為克隆：盤面連續特徵，加上殘差多層感知器與時序注意力。

torch 只在 build_net / BCPolicy 的方法裡載入。特徵函式維持純 Python。
"""

from __future__ import annotations

from cr_agent.state.schemas import TOWER_ORDER, GameState, play_action, wait_action

MAX_UNITS = 32
# x, y, hp, side, card_id, is_evo, air, building, spell
UNIT_DIM = 9
LEGACY_UNIT_DIM = 8
GLOBAL_DIM = 7
CYCLE_LEN = 8
HISTORY = 8
ARCH = "residual_temporal_v1"


def featurize(state: GameState, card_index: dict[str, int]) -> dict:
    units = list(state.units)
    if len(units) > MAX_UNITS:
        units = sorted(units, key=lambda unit: unit.y)[:MAX_UNITS]
    scale = _card_scale(card_index)
    flat: list[float] = []
    mask: list[float] = []
    unit_ids: list[int] = []
    for unit in units:
        side = 1.0 if unit.side == "ally" else -1.0 if unit.side == "enemy" else 0.0
        hp = -1.0 if unit.hp_ratio is None else float(unit.hp_ratio)
        evolved = 1.0 if unit.evolved or unit.category == "evolution" else 0.0
        card_id = _card_id(unit.name, card_index)
        flat.extend(
            (
                unit.x / 18.0,
                unit.y / 32.0,
                hp,
                side,
                card_id / scale,
                evolved,
                1.0 if unit.air else 0.0,
                1.0 if unit.category == "building" else 0.0,
                1.0 if unit.category == "spell_projectile" else 0.0,
            )
        )
        mask.append(1.0)
        unit_ids.append(card_id)
    while len(mask) < MAX_UNITS:
        flat.extend([0.0] * UNIT_DIM)
        mask.append(0.0)
        unit_ids.append(0)
    elixir = state.opponent_elixir
    globals_ = [
        state.own_elixir / 10.0,
        elixir.low / 10.0,
        elixir.high / 10.0,
        elixir.leaked / 10.0,
        state.phase / 3.0,
        1.0 if state.overtime else 0.0,
        state.elapsed_s / 300.0,
    ]
    towers: list[float] = []
    for key in TOWER_ORDER:
        tower = state.towers.get(key)
        if tower is None or tower.hp_ratio is None:
            towers.append(-1.0)
        else:
            towers.append(float(tower.hp_ratio))
    hand_ids = [_card_id(slot.name, card_index) for slot in state.hand]
    hand_ready = [1.0 if slot.ready else 0.0 for slot in state.hand]
    hand_evo = [1.0 if slot.evolution_ready else 0.0 for slot in state.hand]
    next_id = _card_id(None if state.next_card is None else state.next_card.name, card_index)
    recent = list(state.opponent_cycle.play_log)[-CYCLE_LEN:]
    cycle_ids = [0] * (CYCLE_LEN - len(recent)) + [_card_id(name, card_index) for name in recent]
    return {
        "units": flat,
        "mask": mask,
        "unit_ids": unit_ids,
        "globals": globals_,
        "towers": towers,
        "hand_ids": hand_ids,
        "hand_ready": hand_ready,
        "hand_evo": hand_evo,
        "next_id": next_id,
        "cycle_ids": cycle_ids,
    }


def _card_scale(card_index: dict[str, int]) -> float:
    if not card_index:
        return 1.0
    return float(max(1, max(int(value) for value in card_index.values())))


def _card_id(name: str | None, card_index: dict[str, int]) -> int:
    if not name:
        return 0
    return int(card_index.get(name, 0))


def _pad_float(values, length: int, fill: float = 0.0) -> list[float]:
    row = [float(item) for item in list(values)[:length]]
    if len(row) < length:
        row.extend([fill] * (length - len(row)))
    return row


def _pad_int(values, length: int) -> list[int]:
    row = [int(item) for item in list(values)[:length]]
    if len(row) < length:
        row.extend([0] * (length - len(row)))
    return row


def coerce_unit_flat(flat) -> list[float]:
    """舊樣本是 8 維單位向量。card_id 插在 side 後面，其餘欄位保持原順序。"""
    values = [float(item) for item in flat]
    legacy = MAX_UNITS * LEGACY_UNIT_DIM
    target = MAX_UNITS * UNIT_DIM
    if len(values) == legacy and LEGACY_UNIT_DIM != UNIT_DIM:
        rebuilt: list[float] = []
        for index in range(MAX_UNITS):
            chunk = values[index * LEGACY_UNIT_DIM : (index + 1) * LEGACY_UNIT_DIM]
            rebuilt.extend(chunk[:4] + [0.0] + chunk[4:])
        values = rebuilt
    if len(values) < target:
        values.extend([0.0] * (target - len(values)))
    return values[:target]


def collate_features(rows: list[dict]) -> dict:
    import torch

    units, masks, globals_, towers = [], [], [], []
    hand_ids, hand_ready, hand_evo, next_ids = [], [], [], []
    unit_ids, cycle_ids = [], []
    for features in rows:
        units.append(coerce_unit_flat(features["units"]))
        masks.append(_pad_float(features["mask"], MAX_UNITS))
        globals_.append(_pad_float(features["globals"], GLOBAL_DIM))
        towers.append(_pad_float(features.get("towers") or [], len(TOWER_ORDER), fill=-1.0))
        hand_ids.append(_pad_int(features.get("hand_ids") or [], 4))
        hand_ready.append(_pad_float(features.get("hand_ready") or [], 4))
        hand_evo.append(_pad_float(features.get("hand_evo") or [], 4))
        next_ids.append(int(features.get("next_id") or 0))
        unit_ids.append(_pad_int(features.get("unit_ids") or [], MAX_UNITS))
        cycle_ids.append(_pad_int(features.get("cycle_ids") or [], CYCLE_LEN))
    count = len(rows)
    return {
        "units": torch.tensor(units, dtype=torch.float32).view(count, MAX_UNITS, UNIT_DIM),
        "mask": torch.tensor(masks, dtype=torch.float32),
        "globals": torch.tensor(globals_, dtype=torch.float32),
        "towers": torch.tensor(towers, dtype=torch.float32),
        "hand_ids": torch.tensor(hand_ids, dtype=torch.long),
        "hand_ready": torch.tensor(hand_ready, dtype=torch.float32),
        "hand_evo": torch.tensor(hand_evo, dtype=torch.float32),
        "next_id": torch.tensor(next_ids, dtype=torch.long),
        "unit_ids": torch.tensor(unit_ids, dtype=torch.long),
        "cycle_ids": torch.tensor(cycle_ids, dtype=torch.long),
    }


def build_net(num_cards: int):
    import torch
    from torch import nn

    cards = max(1, int(num_cards))

    class ResidualBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)
            self.drop = nn.Dropout(0.1)

        def forward(self, x):
            hidden = self.fc2(self.drop(torch.nn.functional.gelu(self.fc1(self.norm(x)))))
            return x + hidden

    class CRNet(nn.Module):
        """單位自注意力後做殘差 MLP，再沿最近幾幀做時序注意力。

        輸出 wait/play、card_slot 0..3，以及連續落點。
        """

        def __init__(self) -> None:
            super().__init__()
            self.num_cards = cards
            hidden = 128
            emb = 16
            self.unit_proj = nn.Linear(UNIT_DIM, hidden)
            self.unit_card_emb = nn.Embedding(cards + 1, emb)
            self.unit_fuse = nn.Linear(hidden + emb, hidden)
            self.unit_attn = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            self.unit_norm = nn.LayerNorm(hidden)
            self.card_emb = nn.Embedding(cards + 1, emb)
            fused = hidden + GLOBAL_DIM + len(TOWER_ORDER) + 8 + 5 * emb + CYCLE_LEN * emb
            self.fuse = nn.Linear(fused, hidden)
            self.trunk = nn.Sequential(
                ResidualBlock(hidden),
                ResidualBlock(hidden),
                ResidualBlock(hidden),
            )
            self.temporal = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            self.temporal_norm = nn.LayerNorm(hidden)
            self.action = nn.Linear(hidden, 2)
            self.slot = nn.Linear(hidden, 4)
            self.xy = nn.Linear(hidden, 2)

        def _ids(self, values):
            return values.clamp(0, self.num_cards)

        def _encode(
            self,
            units,
            mask,
            unit_ids,
            globals_,
            towers,
            hand_ids,
            hand_ready,
            hand_evo,
            next_id,
            cycle_ids,
        ):
            token = self.unit_fuse(
                torch.cat([self.unit_proj(units), self.unit_card_emb(self._ids(unit_ids))], dim=-1)
            )
            pad = mask <= 0
            empty = pad.all(dim=-1)
            if bool(empty.any()):
                pad = pad.clone()
                pad[empty, 0] = False
            attended, _ = self.unit_attn(token, token, token, key_padding_mask=pad, need_weights=False)
            token = self.unit_norm(token + attended)
            weight = mask.unsqueeze(-1)
            pooled = (token * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)
            card_ids = self._ids(torch.cat([hand_ids, next_id.unsqueeze(1)], dim=1))
            embedded = self.card_emb(card_ids).flatten(1)
            cycle = self.card_emb(self._ids(cycle_ids)).flatten(1)
            flags = torch.cat([hand_ready, hand_evo], dim=1)
            fused = torch.cat([pooled, globals_, towers, flags, embedded, cycle], dim=1)
            return self.trunk(self.fuse(fused))

        def forward(self, batch: dict):
            units = batch["units"]
            if units.dim() == 3:
                batch = {
                    key: value.unsqueeze(1) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                units = batch["units"]
            batch_size, steps = units.shape[0], units.shape[1]
            encoded = self._encode(
                units.reshape(batch_size * steps, units.shape[2], units.shape[3]),
                batch["mask"].reshape(batch_size * steps, -1),
                batch["unit_ids"].reshape(batch_size * steps, -1),
                batch["globals"].reshape(batch_size * steps, -1),
                batch["towers"].reshape(batch_size * steps, -1),
                batch["hand_ids"].reshape(batch_size * steps, -1),
                batch["hand_ready"].reshape(batch_size * steps, -1),
                batch["hand_evo"].reshape(batch_size * steps, -1),
                batch["next_id"].reshape(batch_size * steps),
                batch["cycle_ids"].reshape(batch_size * steps, -1),
            ).view(batch_size, steps, -1)
            mixed, _ = self.temporal(encoded, encoded, encoded, need_weights=False)
            hidden = self.temporal_norm(encoded + mixed)[:, -1]
            return self.action(hidden), self.slot(hidden), self.xy(hidden)

    return CRNet()


class BCPolicy:
    def __init__(self, net, card_index: dict[str, int], *, history: int = HISTORY) -> None:
        self.net = net
        self.card_index = dict(card_index)
        self.history = max(1, int(history))
        self._memory: list[dict] = []
        self._last_t = -1.0

    def to(self, device):
        self.net.to(device)
        return self

    def save(self, path: str) -> None:
        import torch
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {key: value.detach().cpu().clone() for key, value in self.net.state_dict().items()},
                "card_index": self.card_index,
                "num_cards": int(getattr(self.net, "num_cards", 1)),
                "arch": ARCH,
                "unit_dim": UNIT_DIM,
            },
            target,
        )

    @classmethod
    def load(cls, path: str, device: str | None = None):
        import torch

        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location="cpu")
        net = build_net(int(blob["num_cards"]))
        net.load_state_dict(blob["state_dict"])
        policy = cls(net, dict(blob.get("card_index") or {}))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        policy.to(device)
        policy.net.eval()
        return policy

    def choose(self, state: GameState):
        import torch

        if state.screen != "battle" or state.elapsed_s + 1e-3 < self._last_t:
            self._memory.clear()
        self._last_t = state.elapsed_s
        self._memory.append(featurize(state, self.card_index))
        self._memory = self._memory[-self.history :]
        device = next(self.net.parameters()).device
        batch = {
            key: value.unsqueeze(0).to(device)
            for key, value in collate_features(self._memory).items()
        }
        self.net.eval()
        with torch.no_grad():
            action_logits, slot_logits, xy = self.net(batch)
        play_prob = float(torch.softmax(action_logits[0], dim=0)[1].item())
        if play_prob < 0.5:
            return wait_action()
        slot = int(torch.argmax(slot_logits[0]).item())
        slot = max(0, min(3, slot))
        point = torch.sigmoid(xy[0])
        return play_action(
            slot,
            float(point[0].item()) * 18.0,
            float(point[1].item()) * 32.0,
            reason="bc",
        )
