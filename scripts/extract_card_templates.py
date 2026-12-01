"""依手牌 ROI 把截圖裡的 4 張手牌和下一張裁成尚未命名的模板。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cr_agent.perception.capture import ImageOrVideoSource
from cr_agent.perception.hp_reader import crop
from cr_agent.state.tables import load_arena


def extract(image_path: str, config_path: str, out_dir: str) -> list[Path]:
    import cv2
    import numpy as np

    source = ImageOrVideoSource(image_path)
    frame = source.grab()
    source.close()
    if frame is None or frame.image is None:
        raise RuntimeError(f"讀不到畫面：{image_path}")
    arena = load_arena(config_path)
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    regions = [(f"unlabeled_slot_{index}", roi) for index, roi in enumerate(arena.hand_rois)]
    if arena.next_roi is not None:
        regions.append(("unlabeled_slot_next", arena.next_roi))
    for name, roi in regions:
        patch = np.asarray(crop(frame.image, roi), dtype=np.uint8)
        if patch.size == 0:
            continue
        path = folder / f"{name}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"寫不了模板：{path}")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="從截圖裁出手牌圖示")
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/arena_calibration.yaml")
    parser.add_argument("--out", default="assets/cards")
    args = parser.parse_args()
    if not Path(args.image).is_file():
        print(f"找不到截圖：{args.image}")
        return 2
    written = extract(args.image, args.config, args.out)
    for path in written:
        print(path.as_posix())
    print("把 unlabeled_slot_*.png 改名成卡牌名稱，例如 fireball.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
