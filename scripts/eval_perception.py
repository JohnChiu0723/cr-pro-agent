"""對照手標與 sidecar 預測，算手牌、單位、聖水塔血、畫面狀態。

預測來自 run_live 逐幀寫下的 jsonl，跟 overlay 檔名相同。
overlay 只給人看，不再用模板比對把字和框解回來。
單位只在標註裡有 units 的幀計分；null 表示這幀沒標單位。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
UNIT_MATCH_TILES = 2.0
UNIT_MATCH_IOU = 0.30


def _same_name(left, right) -> bool:
    if left in (None, "", "?") and right in (None, "", "?"):
        return True
    return left == right


def _screen_hit(truth: str, pred: str) -> bool:
    if truth == "battle":
        return pred == "battle"
    return pred == "non_battle"


def _iou_xywh(left, right) -> float:
    lx, ly, lw, lh = (float(v) for v in left)
    rx, ry, rw, rh = (float(v) for v in right)
    ix1 = max(lx, rx)
    iy1 = max(ly, ry)
    ix2 = min(lx + lw, rx + rw)
    iy2 = min(ly + lh, ry + rh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = lw * lh + rw * rh - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


def _match_units(truth: list[dict], pred: list[dict]) -> tuple[int, int, int]:
    """有框就用 IoU。沒有框的舊標註才退回競技場距離。"""

    used = set()
    hits = 0
    boxed = any(unit.get("bbox") for unit in truth)
    for unit in truth:
        best = None
        best_score = UNIT_MATCH_IOU if boxed and unit.get("bbox") else None
        best_distance = UNIT_MATCH_TILES
        for index, other in enumerate(pred):
            if index in used or other.get("side") != unit.get("side"):
                continue
            if boxed and unit.get("bbox") and other.get("bbox"):
                overlap = _iou_xywh(unit["bbox"], other["bbox"])
                if best_score is None or overlap >= best_score:
                    best_score = overlap
                    best = index
                continue
            if boxed and unit.get("bbox"):
                continue
            distance = ((float(other["x"]) - float(unit["x"])) ** 2 + (float(other["y"]) - float(unit["y"])) ** 2) ** 0.5
            if distance <= best_distance:
                best_distance = distance
                best = index
        if best is not None:
            used.add(best)
            hits += 1
    return hits, len(pred) - hits, len(truth) - hits


def evaluate(labels: list[dict], predictions: list[dict]) -> dict:
    hand_slots = 0
    hand_name = 0
    hand_ready = 0
    hand_both = 0
    elixir_errors = []
    tower_errors = []
    tower_missing = 0
    tower_scored = 0
    screen_hit = 0
    screen_total = 0
    end_as_battle = 0
    end_total = 0
    unit_hit = 0
    unit_fp = 0
    unit_fn = 0
    unit_frames = 0
    for truth, pred in zip(labels, predictions):
        screen_total += 1
        if _screen_hit(truth["screen"], pred["screen"]):
            screen_hit += 1
        if truth["screen"] == "end":
            end_total += 1
            if pred["screen"] == "battle":
                end_as_battle += 1
        for index, slot in enumerate(truth["hand"]):
            hand_slots += 1
            predicted = pred["hand"][index]
            name_ok = _same_name(slot.get("name"), predicted.get("name"))
            ready_ok = bool(slot.get("ready")) == bool(predicted.get("ready"))
            hand_name += int(name_ok)
            hand_ready += int(ready_ok)
            hand_both += int(name_ok and ready_ok)
        if truth.get("elixir") is not None and pred.get("elixir") is not None:
            elixir_errors.append(abs(float(truth["elixir"]) - float(pred["elixir"])))
        for name, hp in (truth.get("towers") or {}).items():
            if hp is None:
                continue
            tower_scored += 1
            predicted = (pred.get("towers") or {}).get(name)
            if predicted is None:
                tower_missing += 1
            else:
                tower_errors.append(abs(float(hp) - float(predicted)))
        if truth.get("units") is not None:
            unit_frames += 1
            hits, false_pos, false_neg = _match_units(truth["units"], pred.get("units") or [])
            unit_hit += hits
            unit_fp += false_pos
            unit_fn += false_neg
    precision = None if unit_hit + unit_fp == 0 else unit_hit / (unit_hit + unit_fp)
    recall = None if unit_hit + unit_fn == 0 else unit_hit / (unit_hit + unit_fn)
    return {
        "frames": len(labels),
        "hand_slot_accuracy": None if hand_slots == 0 else hand_both / hand_slots,
        "hand_name_accuracy": None if hand_slots == 0 else hand_name / hand_slots,
        "hand_ready_accuracy": None if hand_slots == 0 else hand_ready / hand_slots,
        "hand_slots": hand_slots,
        "elixir_mae": None if not elixir_errors else sum(elixir_errors) / len(elixir_errors),
        "elixir_frames": len(elixir_errors),
        "tower_mae": None if not tower_errors else sum(tower_errors) / len(tower_errors),
        "tower_scored": tower_scored,
        "tower_pred_missing": tower_missing,
        "screen_accuracy": None if screen_total == 0 else screen_hit / screen_total,
        "end_frames": end_total,
        "end_marked_battle": end_as_battle,
        "unit_frames": unit_frames,
        "unit_precision": precision,
        "unit_recall": recall,
        "unit_false_boxes": unit_fp,
        "unit_missed": unit_fn,
        "unit_match_tiles": UNIT_MATCH_TILES,
        "unit_match_iou": UNIT_MATCH_IOU,
    }


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_sidecar(folder: Path, frame_name: str) -> dict:
    path = folder / f"{Path(frame_name).stem}.jsonl"
    if not path.is_file():
        raise SystemExit(f"找不到 {path.name}。先讓 run_live 寫 sidecar，或加上 --replay。")
    rows = load_jsonl(path)
    if not rows:
        raise SystemExit(f"{path.name} 是空的")
    return rows[-1]


def _replay(overlay: Path, arena: str, cards: str) -> None:
    spec = importlib.util.spec_from_file_location("run_live", ROOT / "scripts" / "run_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    count = module.replay_overlay_dir(overlay, arena, cards)
    print(f"已重寫 {count} 幀 sidecar", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="手標對 sidecar 預測的感知基準")
    parser.add_argument("--labels", default=str(ROOT / "data" / "perception_labels" / "live_b.jsonl"))
    parser.add_argument("--overlay-dir", default=str(ROOT / "runs" / "live_b" / "overlay"))
    parser.add_argument("--cards", default=str(ROOT / "configs" / "cards.yaml"))
    parser.add_argument("--arena", default=str(ROOT / "configs" / "arena_calibration.yaml"))
    parser.add_argument("--out", default=str(ROOT / "runs" / "live_b" / "perception_eval.json"))
    parser.add_argument("--replay", action="store_true", help="用目前的感知再跑一輪畫面，覆寫 sidecar。")
    args = parser.parse_args()
    overlay = Path(args.overlay_dir)
    if args.replay:
        _replay(overlay, args.arena, args.cards)
    labels = load_jsonl(Path(args.labels))
    predictions = [load_sidecar(overlay, row["frame"]) for row in labels]
    summary = evaluate(labels, predictions)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
