"""把離線引擎的上帝視角收成實機看得到的殘缺視覺。

對手沒出過的牌改成 V4 Unknown。聖水用區間中位數再抖動。
場上單位加上 YOLO 式的漏框與座標、血量雜訊。Everlight 的 20 tick
出牌延遲仍由環境執行；在途倒數欄清成 0，跟實機推論契約一致。
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass

from cr_agent.policy.firstlight_v4.catalogs import UNKNOWN_CARD_VOCAB_ID
from cr_agent.policy.firstlight_v4.config import (
    CHILD_FEATURE_NAMES,
    GROUP_FEATURE_NAMES,
    MATCH_SCALAR_NAMES,
    PENDING_TICKS_REMAINING_FEATURE_INDEX,
)
from cr_agent.policy.firstlight_v4.tensors import CardSetV4


BOARD_W = 18.0
BOARD_H = 32.0
UNKNOWN_FRACTION_INDEX = 15
ELIXIR_UPPER_INDEX = MATCH_SCALAR_NAMES.index("enemy_elixir_upper_over_10")
ELIXIR_UNCERTAINTY_INDEX = MATCH_SCALAR_NAMES.index("enemy_elixir_uncertainty_over_10")
GROUP_HP_INDEX = GROUP_FEATURE_NAMES.index("mean_hitpoints_ratio")
CHILD_HP_INDEX = CHILD_FEATURE_NAMES.index("hitpoints_ratio")


def clone_tree(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if is_dataclass(value):
        return type(value)(**{item.name: clone_tree(getattr(value, item.name)) for item in fields(value)})
    return value


class VisionObservationDegrader:
    execution_delay_ticks = 20

    def __init__(
        self,
        *,
        p_drop: float = 0.05,
        coord_sigma: float = 0.35,
        hp_sigma: float = 0.05,
        elixir_jitter: float = 0.35,
        elixir_noise: str = "uniform",
        enemy_owner: int = 1,
        seed: int | None = None,
    ) -> None:
        import torch

        self.p_drop = float(p_drop)
        self.coord_sigma = float(coord_sigma)
        self.hp_sigma = float(hp_sigma)
        self.elixir_jitter = float(elixir_jitter)
        self.elixir_noise = elixir_noise
        self.enemy_owner = int(enemy_owner)
        self.revealed: set[int] = set()
        self._generator = torch.Generator()
        if seed is None:
            self._generator.seed()
        else:
            self._generator.manual_seed(int(seed))

    def reset(self) -> None:
        self.revealed.clear()

    def observe_opponent_play(self, vocab_id: int) -> None:
        vocab = int(vocab_id)
        if vocab >= 2:
            self.revealed.add(vocab)

    def degrade(self, batch, *, enemy_elixir: tuple[float, float] | None = None):
        cloned = clone_tree(batch)
        self._absorb_public_units(getattr(cloned, "groups", None))
        cloned.opponent_cards = self._hide_unrevealed(cloned.opponent_cards)
        low, high = self._elixir_interval(cloned, enemy_elixir)
        cloned.match_scalars = self._write_elixir(cloned.match_scalars, low, high)
        if getattr(cloned, "groups", None) is not None:
            before_pos = cloned.groups.position.detach().clone()
            before_mask = cloned.groups.mask.detach().clone()
            self._noise_groups(cloned.groups)
            dropped = before_mask & ~cloned.groups.mask
            planes = getattr(cloned, "explicit_spatial_planes", None)
            if planes is not None:
                cloned.explicit_spatial_planes = self._clear_cells(planes, before_pos, dropped)
        cloned.own_cards.runtime_features = self._zero_pending(cloned.own_cards.runtime_features)
        cloned.opponent_cards.runtime_features = self._zero_pending(cloned.opponent_cards.runtime_features)
        return cloned

    def pending_countdown_cleared(self, batch) -> bool:
        import torch

        runtime = batch.own_cards.runtime_features
        if int(runtime.shape[-1]) <= PENDING_TICKS_REMAINING_FEATURE_INDEX:
            return True
        column = runtime[..., PENDING_TICKS_REMAINING_FEATURE_INDEX]
        return not bool(torch.any(column != 0).item())

    def _absorb_public_units(self, groups) -> None:
        if groups is None:
            return
        mask = groups.mask
        owners = groups.owner_type
        sources = groups.source_card_vocab_id
        for row in range(int(mask.shape[0])):
            for index in range(int(mask.shape[1])):
                if not bool(mask[row, index]):
                    continue
                if int(owners[row, index]) != self.enemy_owner:
                    continue
                vocab = int(sources[row, index])
                if vocab >= 2:
                    self.revealed.add(vocab)

    def _hide_unrevealed(self, cards: CardSetV4) -> CardSetV4:
        import torch

        vocab = cards.card_vocab_id
        batch, width = int(vocab.shape[0]), int(vocab.shape[1])
        feature_width = int(cards.runtime_features.shape[-1])
        slots = 8 if width >= 9 else width
        ids = []
        forms = []
        roles = []
        features = []
        mask_rows = []
        for row in range(batch):
            found: dict[int, int] = {}
            for index in range(width):
                if width >= 9 and index == width - 1:
                    continue
                if not bool(cards.mask[row, index]):
                    continue
                token = int(vocab[row, index])
                if token < 2 or token not in self.revealed or token in found:
                    continue
                found[token] = index
            visible = sorted(found)
            unknown_count = max(0, slots - len(visible))
            row_ids = [0] * width
            row_forms = [0] * width
            row_roles = [[False, False] for _ in range(width)]
            row_features = [[0.0] * feature_width for _ in range(width)]
            row_mask = [False] * width
            for slot, token in enumerate(visible[:slots]):
                source = found[token]
                row_ids[slot] = token
                row_forms[slot] = int(cards.runtime_form[row, source])
                row_roles[slot] = [bool(bit) for bit in cards.role_bits[row, source].tolist()]
                row_features[slot] = cards.runtime_features[row, source].detach().float().tolist()
                row_mask[slot] = True
            if width >= 9:
                row_ids[-1] = UNKNOWN_CARD_VOCAB_ID if unknown_count else 0
                row_mask[-1] = unknown_count > 0
                if unknown_count and UNKNOWN_FRACTION_INDEX < feature_width:
                    row_features[-1][UNKNOWN_FRACTION_INDEX] = unknown_count / 8.0
            ids.append(row_ids)
            forms.append(row_forms)
            roles.append(row_roles)
            features.append(row_features)
            mask_rows.append(row_mask)
        device = vocab.device
        return CardSetV4(
            card_vocab_id=torch.tensor(ids, dtype=torch.long, device=device),
            runtime_form=torch.tensor(forms, dtype=torch.long, device=device),
            role_bits=torch.tensor(roles, dtype=torch.bool, device=device),
            runtime_features=torch.tensor(features, dtype=cards.runtime_features.dtype, device=device),
            mask=torch.tensor(mask_rows, dtype=torch.bool, device=device),
        )

    def _elixir_interval(self, batch, enemy_elixir: tuple[float, float] | None) -> tuple[float, float]:
        if enemy_elixir is not None:
            return float(enemy_elixir[0]), float(enemy_elixir[1])
        scalars = batch.match_scalars
        upper = float(scalars[0, ELIXIR_UPPER_INDEX]) * 10.0
        span = float(scalars[0, ELIXIR_UNCERTAINTY_INDEX]) * 10.0
        return max(0.0, upper - span), upper

    def _write_elixir(self, scalars, low: float, high: float):
        import torch

        written = scalars.clone()
        median = (float(low) + float(high)) / 2.0
        for row in range(int(written.shape[0])):
            point = min(10.0, max(0.0, median + self._elixir_noise()))
            if int(written.shape[-1]) > ELIXIR_UPPER_INDEX:
                written[row, ELIXIR_UPPER_INDEX] = point / 10.0
            if int(written.shape[-1]) > ELIXIR_UNCERTAINTY_INDEX:
                written[row, ELIXIR_UNCERTAINTY_INDEX] = 0.0
        return written

    def _elixir_noise(self) -> float:
        import torch

        span = float(self.elixir_jitter)
        if self.elixir_noise == "gaussian":
            noise = float(torch.randn((), generator=self._generator).item()) * span
            return max(-span, min(span, noise))
        return float((torch.rand((), generator=self._generator).item() * 2.0 - 1.0) * span)

    def _noise_groups(self, groups) -> None:
        import torch

        mask = groups.mask
        device = mask.device
        pos = groups.position
        active = mask.unsqueeze(-1).to(dtype=pos.dtype)
        delta = torch.randn(pos.shape, generator=self._generator) * self.coord_sigma
        delta = delta.to(device=device, dtype=pos.dtype) * active
        updated = pos + delta
        updated[..., 0].clamp_(0.0, BOARD_W - 1e-4)
        updated[..., 1].clamp_(0.0, BOARD_H - 1e-4)
        roll = torch.rand(mask.shape, generator=self._generator).to(device)
        dropped = mask & (roll < self.p_drop)
        kept = mask & ~dropped
        groups.position = updated * kept.unsqueeze(-1).to(updated.dtype)
        features = groups.features.clone()
        if int(features.shape[-1]) > GROUP_HP_INDEX:
            hp = torch.randn(mask.shape, generator=self._generator).to(device=device, dtype=features.dtype)
            hp = hp * self.hp_sigma * mask.to(features.dtype)
            features[..., GROUP_HP_INDEX] = (features[..., GROUP_HP_INDEX] + hp).clamp(0.0, 1.0)
        groups.features = features * kept.unsqueeze(-1).to(features.dtype)
        shift = torch.cat((delta, delta), dim=-1)
        groups.extent = (groups.extent + shift) * kept.unsqueeze(-1).to(groups.extent.dtype)
        groups.mask = kept
        owners = groups.owner_type.clone()
        groups.owner_type = torch.where(kept, owners, torch.full_like(owners, 2))
        sources = groups.source_card_vocab_id.clone()
        groups.source_card_vocab_id = torch.where(kept, sources, torch.zeros_like(sources))
        index = groups.child_group_index.clamp(0, max(int(mask.shape[1]) - 1, 0)).long()
        child_delta = delta.gather(1, index.unsqueeze(-1).expand(-1, -1, 2))
        child_pos = groups.child_position + child_delta * groups.child_mask.unsqueeze(-1).to(groups.child_position.dtype)
        child_pos[..., 0].clamp_(0.0, BOARD_W - 1e-4)
        child_pos[..., 1].clamp_(0.0, BOARD_H - 1e-4)
        group_kept = kept.gather(1, index)
        child_kept = groups.child_mask & group_kept
        groups.child_position = child_pos * child_kept.unsqueeze(-1).to(child_pos.dtype)
        child_features = groups.child_features.clone()
        if int(child_features.shape[-1]) > CHILD_HP_INDEX:
            child_hp = torch.randn(groups.child_mask.shape, generator=self._generator)
            child_hp = child_hp.to(device=device, dtype=child_features.dtype) * self.hp_sigma
            child_hp = child_hp * groups.child_mask.to(child_features.dtype)
            child_features[..., CHILD_HP_INDEX] = (child_features[..., CHILD_HP_INDEX] + child_hp).clamp(0.0, 1.0)
        groups.child_features = child_features * child_kept.unsqueeze(-1).to(child_features.dtype)
        child_shift = torch.cat((child_delta, child_delta), dim=-1)
        groups.child_extent = (groups.child_extent + child_shift) * child_kept.unsqueeze(-1).to(groups.child_extent.dtype)
        groups.child_mask = child_kept

    def _clear_cells(self, planes, positions, dropped):
        cleared = planes.clone()
        height = int(cleared.shape[-2])
        width = int(cleared.shape[-1])
        xs = positions[..., 0].detach().to("cpu")
        ys = positions[..., 1].detach().to("cpu")
        flags = dropped.detach().to("cpu")
        for row in range(int(flags.shape[0])):
            for index in range(int(flags.shape[1])):
                if not bool(flags[row, index]):
                    continue
                x = int(min(width - 1, max(0, float(xs[row, index]))))
                y = int(min(height - 1, max(0, float(ys[row, index]))))
                cleared[row, :, y, x] = 0
        return cleared

    @staticmethod
    def _zero_pending(runtime):
        if int(runtime.shape[-1]) <= PENDING_TICKS_REMAINING_FEATURE_INDEX:
            return runtime
        cleared = runtime.clone()
        cleared[..., PENDING_TICKS_REMAINING_FEATURE_INDEX] = 0
        return cleared
