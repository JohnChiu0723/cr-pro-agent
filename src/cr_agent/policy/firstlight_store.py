"""把 FirstLight V4 觀測寫進 npz，並在讀回來時還原成可訓練的批次。

出牌標註落在聖水已經扣掉的那一幀，這張牌當下往往已經不在合法手牌裡。
讀取時如果前一幀該槽還亮著，就把落點移回去，監督信號才對得上可出的牌。
"""

from __future__ import annotations

import io
import math
from pathlib import Path

from cr_agent.policy.firstlight_adapter import opponent_elixir_point
from cr_agent.policy.firstlight_v4.catalogs import UNKNOWN_CARD_VOCAB_ID
from cr_agent.policy.firstlight_v4.tensors import (
    GATE_ACT,
    GATE_WAIT,
    ActionSequenceV4,
)


BOARD_WIDTH = 18
BOARD_HEIGHT = 32


def legal_mask_from_plan(plan: list[dict]) -> object:
    import numpy as np

    mask = np.zeros((4, BOARD_HEIGHT, BOARD_WIDTH), dtype=np.bool_)
    legal = np.zeros(4, dtype=np.bool_)
    for item in plan:
        slot = int(item.get("slot", -1))
        if not 0 <= slot < 4:
            continue
        legal[slot] = bool(item.get("legal"))
        rows = item.get("placement_rows")
        if rows is None:
            continue
        mask[slot] = np.asarray(rows, dtype=np.bool_)
    return mask, legal


def unknown_opponent_mask(batch) -> object:
    import numpy as np

    vocab = batch.opponent_cards.card_vocab_id[0].detach().cpu().numpy()
    mask = batch.opponent_cards.mask[0].detach().cpu().numpy().astype(bool)
    return np.asarray((vocab == UNKNOWN_CARD_VOCAB_ID) & mask, dtype=np.bool_)


def batch_to_bytes(batch) -> bytes:
    import torch

    stored = batch.detach().to_storage("cpu", float_dtype=torch.float32)
    buffer = io.BytesIO()
    torch.save(stored, buffer)
    return buffer.getvalue()


def batch_from_bytes(blob: bytes):
    import torch

    buffer = io.BytesIO(blob)
    try:
        return torch.load(buffer, map_location="cpu", weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")


def tile_to_cell(x: float, y: float, *, width: int = BOARD_WIDTH, height: int = BOARD_HEIGHT) -> int:
    cell_x = min(width - 1, max(0, int(math.floor(float(x)))))
    cell_y = min(height - 1, max(0, int(math.floor(float(y)))))
    return cell_y * width + cell_x


def snap_to_placement(grid, x: float, y: float) -> int | None:
    import torch

    if grid is None:
        return None
    height, width = int(grid.shape[0]), int(grid.shape[1])
    cell_x = min(width - 1, max(0, int(math.floor(float(x)))))
    cell_y = min(height - 1, max(0, int(math.floor(float(y)))))
    if bool(grid[cell_y, cell_x]):
        return cell_y * width + cell_x
    present = grid.to(dtype=torch.bool) if hasattr(grid, "to") else grid
    ys, xs = torch.where(present)
    if int(ys.numel()) == 0:
        return None
    distance = (xs - cell_x) ** 2 + (ys - cell_y) ** 2
    best = int(torch.argmin(distance).item())
    return int(ys[best].item()) * width + int(xs[best].item())


def action_from_batch(batch, kind: str, slot: int, x: float, y: float, *, micro: int = 2):
    """把手牌槽和落點收成 V4 動作。這個槽不合法時回傳 None。"""

    import torch

    steps = max(1, int(micro))
    if kind != "play":
        return _wait_action(steps)
    mask = batch.candidates.mask[0]
    slots = batch.candidates.native_hand_slot[0]
    chosen = None
    count = int(mask.shape[0])
    for index in range(count):
        if not bool(mask[index].item()):
            continue
        if int(slots[index].item()) == int(slot):
            chosen = index
            break
    if chosen is None:
        return None
    cell = snap_to_placement(batch.candidates.placement[0, chosen], x, y)
    if cell is None:
        return None
    uid = int(batch.candidates.uid[0, chosen].item())
    candidate_index = [-1] * steps
    candidate_uid = [-1] * steps
    target_cell = [-1] * steps
    delay = [-1] * steps
    candidate_index[0] = int(chosen)
    candidate_uid[0] = uid
    target_cell[0] = int(cell)
    delay[0] = 0
    return ActionSequenceV4(
        gate=torch.tensor([GATE_ACT], dtype=torch.long),
        micro_action_count=torch.tensor([1], dtype=torch.long),
        candidate_index=torch.tensor([candidate_index], dtype=torch.long),
        candidate_uid=torch.tensor([candidate_uid], dtype=torch.long),
        target_cell=torch.tensor([target_cell], dtype=torch.long),
        delay_offset_bin=torch.tensor([delay], dtype=torch.long),
    )


def _wait_action(steps: int):
    import torch

    blank = [-1] * steps
    return ActionSequenceV4(
        gate=torch.tensor([GATE_WAIT], dtype=torch.long),
        micro_action_count=torch.tensor([0], dtype=torch.long),
        candidate_index=torch.tensor([blank], dtype=torch.long),
        candidate_uid=torch.tensor([list(blank)], dtype=torch.long),
        target_cell=torch.tensor([list(blank)], dtype=torch.long),
        delay_offset_bin=torch.tensor([list(blank)], dtype=torch.long),
    )


def _remember(adapter, batch, command) -> None:
    if getattr(command, "kind", "wait") != "play":
        adapter.remember_wait()
        return
    sequence = action_from_batch(
        batch,
        "play",
        int(command.card_slot),
        float(command.target_x),
        float(command.target_y),
    )
    if sequence is None:
        adapter.remember_wait()
        return
    index = int(sequence.candidate_index[0, 0].item())
    vocab = int(batch.candidates.effective_card_vocab_id[0, index].item())
    form = int(batch.candidates.effective_form[0, index].item())
    cell = int(sequence.target_cell[0, 0].item())
    adapter.remember_action(vocab, form, cell)


def encode_labeled_match(adapter, frames: list[dict], commands: list) -> list[dict]:
    """依時間重播標註過的對局，每幀留一份 V4 觀測、未知手牌遮罩與合法落點。"""

    adapter.reset()
    rows: list[dict] = []
    for frame, command in zip(frames, commands):
        state = frame.get("state")
        if state is None or getattr(state, "screen", "battle") != "battle":
            adapter.reset()
            continue
        if adapter.needs_reset(state):
            adapter.reset()
        adapter.note_time(state)
        batch, plan = adapter.encode(state)
        legal_tiles, slot_legal = legal_mask_from_plan(plan)
        kind = "play" if getattr(command, "kind", "wait") == "play" else "wait"
        slot = int(command.card_slot) if kind == "play" and command.card_slot is not None else 4
        x = float(command.target_x) if kind == "play" else 0.0
        y = float(command.target_y) if kind == "play" else 0.0
        rows.append(
            {
                "batch": batch.detach(),
                "kind": kind,
                "slot": slot,
                "x": x,
                "y": y,
                "time_s": float(frame.get("time_s", getattr(state, "elapsed_s", 0.0))),
                "elixir_median": float(opponent_elixir_point(state)),
                "legal_tile_mask": legal_tiles,
                "slot_legal": slot_legal,
                "unknown_opponent_mask": unknown_opponent_mask(batch),
            }
        )
        _remember(adapter, batch, command)
    return rows


def align_plays(rows: list[dict]) -> list[dict]:
    """把打在冷卻幀上的出牌，移回前一幀還亮著的同一槽。"""

    aligned = [dict(row) for row in rows]
    for index in range(1, len(aligned)):
        row = aligned[index]
        if row.get("kind") != "play":
            continue
        slot = int(row.get("slot", 4))
        if not 0 <= slot < 4:
            continue
        legal_now = row.get("slot_legal")
        if legal_now is not None and bool(legal_now[slot]):
            continue
        previous = aligned[index - 1]
        legal_before = previous.get("slot_legal")
        if previous.get("kind") != "wait" or legal_before is None or not bool(legal_before[slot]):
            continue
        previous["kind"] = "play"
        previous["slot"] = slot
        previous["x"] = float(row["x"])
        previous["y"] = float(row["y"])
        row["kind"] = "wait"
        row["slot"] = 4
        row["x"] = 0.0
        row["y"] = 0.0
    return aligned


def write_vision_npz(path: str | Path, rows: list[dict]) -> Path:
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        np.savez_compressed(
            target,
            batch_bytes=np.zeros(0, dtype=np.uint8),
            batch_lengths=np.zeros(0, dtype=np.int64),
            kind=np.zeros(0, dtype=np.int64),
            slot=np.zeros(0, dtype=np.int64),
            x=np.zeros(0, dtype=np.float32),
            y=np.zeros(0, dtype=np.float32),
            time_s=np.zeros(0, dtype=np.float32),
            elixir_median=np.zeros(0, dtype=np.float32),
            legal_tile_mask=np.zeros((0, 4, BOARD_HEIGHT, BOARD_WIDTH), dtype=np.bool_),
            slot_legal=np.zeros((0, 4), dtype=np.bool_),
            unknown_opponent_mask=np.zeros((0, 9), dtype=np.bool_),
        )
        return target
    blobs = [np.frombuffer(batch_to_bytes(row["batch"]), dtype=np.uint8).copy() for row in rows]
    packed = np.concatenate(blobs)
    lengths = np.array([int(blob.shape[0]) for blob in blobs], dtype=np.int64)
    kind = np.array([1 if row["kind"] == "play" else 0 for row in rows], dtype=np.int64)
    np.savez_compressed(
        target,
        batch_bytes=packed,
        batch_lengths=lengths,
        kind=kind,
        slot=np.asarray([int(row["slot"]) for row in rows], dtype=np.int64),
        x=np.asarray([float(row["x"]) for row in rows], dtype=np.float32),
        y=np.asarray([float(row["y"]) for row in rows], dtype=np.float32),
        time_s=np.asarray([float(row["time_s"]) for row in rows], dtype=np.float32),
        elixir_median=np.asarray([float(row["elixir_median"]) for row in rows], dtype=np.float32),
        legal_tile_mask=np.stack([np.asarray(row["legal_tile_mask"], dtype=np.bool_) for row in rows]),
        slot_legal=np.stack([np.asarray(row["slot_legal"], dtype=np.bool_) for row in rows]),
        unknown_opponent_mask=np.stack([np.asarray(row["unknown_opponent_mask"], dtype=np.bool_) for row in rows]),
    )
    return target


def _rows_from_payload(payload) -> list[dict]:
    import numpy as np

    lengths = np.asarray(payload["batch_lengths"], dtype=np.int64)
    packed = np.asarray(payload["batch_bytes"], dtype=np.uint8)
    kinds = np.asarray(payload["kind"], dtype=np.int64)
    slots = np.asarray(payload["slot"], dtype=np.int64)
    xs = np.asarray(payload["x"], dtype=np.float32)
    ys = np.asarray(payload["y"], dtype=np.float32)
    times = np.asarray(payload["time_s"], dtype=np.float32)
    medians = np.asarray(payload["elixir_median"], dtype=np.float32)
    legal = np.asarray(payload["legal_tile_mask"])
    slot_legal = np.asarray(payload["slot_legal"])
    unknown = np.asarray(payload["unknown_opponent_mask"])
    rows = []
    cursor = 0
    for index, length in enumerate(lengths.tolist()):
        blob = packed[cursor : cursor + int(length)].tobytes()
        cursor += int(length)
        rows.append(
            {
                "batch": batch_from_bytes(blob),
                "kind": "play" if int(kinds[index]) == 1 else "wait",
                "slot": int(slots[index]),
                "x": float(xs[index]),
                "y": float(ys[index]),
                "time_s": float(times[index]),
                "elixir_median": float(medians[index]),
                "legal_tile_mask": legal[index],
                "slot_legal": slot_legal[index],
                "unknown_opponent_mask": unknown[index],
            }
        )
    return rows


def read_vision_npz(path: str | Path, *, align: bool = True) -> list[dict]:
    import numpy as np

    payload = np.load(path, allow_pickle=False)
    try:
        rows = _rows_from_payload(payload)
    finally:
        payload.close()
    if align:
        rows = align_plays(rows)
    samples = []
    for row in rows:
        action = action_from_batch(row["batch"], row["kind"], int(row["slot"]), float(row["x"]), float(row["y"]))
        if action is None:
            continue
        samples.append(
            {
                "batch": row["batch"],
                "action": action,
                "kind": row["kind"],
                "slot": int(row["slot"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "time_s": float(row["time_s"]),
                "elixir_median": float(row["elixir_median"]),
                "legal_tile_mask": row["legal_tile_mask"],
                "unknown_opponent_mask": row["unknown_opponent_mask"],
            }
        )
    return samples


def load_vision_dataset(path: str | Path) -> list[dict]:
    folder = Path(path)
    if folder.is_file():
        return read_vision_npz(folder)
    if not folder.exists():
        return []
    rows: list[dict] = []
    for item in sorted(folder.glob("*.npz")):
        rows.extend(read_vision_npz(item))
    return rows
