"""在 RTX 4070 上訓練 YOLOv11s。

訓練完先把 best.pt 複製成 models/detector.pt，再嘗試匯出 onnx 與 TensorRT engine。
TensorRT 匯出失敗只印警告，detector.pt 留著，實機仍可直接做 FP16 推論。
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "yolo_dataset" / "data.yaml"
DEFAULT_ENGINE = ROOT / "models" / "detector.engine"

ULTRALYTICS_HINT = "尚未安裝 ultralytics。py -3.12 -m pip install ultralytics"


# Roboflow、KataCR 常見的另一種寫法。正規化後再對卡表。
_ZH_PREFIX = (
    ("我方", "ally"),
    ("友方", "ally"),
    ("己方", "ally"),
    ("敵方", "enemy"),
    ("敵軍", "enemy"),
    ("對方", "enemy"),
)
_ZH = {
    "騎士": "knight",
    "弓箭手": "archers",
    "火球": "fireball",
    "滾木": "the_log",
    "木頭": "the_log",
    "骷髏": "skeletons",
    "骷髏海": "skeleton_army",
    "野豬騎士": "hog_rider",
    "野豬": "hog_rider",
    "火槍兵": "musketeer",
    "炸彈人": "bomber",
    "巨人": "giant",
    "王子": "prince",
    "飛龍寶寶": "baby_dragon",
    "雷電法術": "zap",
    "電擊": "zap",
    "箭雨": "arrows",
    "萬箭齊發": "arrows",
    "迷你皮卡": "mini_pekka",
    "皮卡超人": "pekka",
    "超級騎士": "mega_knight",
    "聖水收集器": "elixir_collector",
    "加農炮": "cannon",
    "砲塔": "cannon",
    "墓碑": "tombstone",
    "哥布林": "goblins",
    "哥布林桶": "goblin_barrel",
    "冰精靈": "ice_spirit",
    "冰凍法術": "freeze",
    "火箭": "rocket",
    "公主": "princess",
    "公主塔": "tower_princess",
}
_EXTRA = {
    "log": "the_log",
    "thelog": "the_log",
    "hog": "hog_rider",
    "hogrider": "hog_rider",
    "hog_riders": "hog_rider",
    "elixir_pump": "elixir_collector",
    "pump": "elixir_collector",
    "collector": "elixir_collector",
    "skarmy": "skeleton_army",
    "skeleton": "skeletons",
    "ebarbs": "elite_barbarians",
    "elite_barbarian": "elite_barbarians",
    "royal_hog": "royal_hogs",
    "xbow": "x_bow",
    "minipekka": "mini_pekka",
    "fire_ball": "fireball",
    "wall_breaker": "wall_breakers",
    "ewiz": "electro_wizard",
    "e_wiz": "electro_wizard",
    "babydragon": "baby_dragon",
}


def class_names_from_mapping(data: dict, source: Path | None = None) -> list[str]:
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    if isinstance(names, list):
        return [str(item) for item in names]
    where = source or "data.yaml"
    raise ValueError(f"{where} 沒有 names")


def load_class_names(path: Path) -> list[str]:
    return class_names_from_mapping(_read_yaml(path), path)


def _read_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("讀取 data.yaml 需要 PyYAML：py -3.12 -m pip install pyyaml") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} 不是對照表")
    return data


def _snake(text: str) -> str:
    cleaned = text.lower().replace(".", "")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return re.sub(r"_+", "_", cleaned)


def canonical_class_name(raw: str) -> str:
    """Hog Rider、hog-rider、ally-skeletons-evo、敵方火槍兵都收成卡表能對上的名字。

    敵我前綴與進化標記留著，偵測器才分得出落在哪一邊。
    """
    from cr_agent.state.tables import resolve_card_name

    text = str(raw).strip()
    side = ""
    evo = False
    for prefix, label in _ZH_PREFIX:
        if text.startswith(prefix):
            side = label
            text = text[len(prefix) :].strip(" _-")
            break
    if text.startswith("進化"):
        evo = True
        text = text[2:].strip(" _-")
    elif text.endswith("進化"):
        evo = True
        text = text[:-2].strip(" _-")
    if text in _ZH:
        body = _ZH[text]
    else:
        snake = _snake(text)
        if not side:
            for prefix, label in (
                ("ally_", "ally"),
                ("enemy_", "enemy"),
                ("friendly_", "ally"),
                ("opponent_", "enemy"),
                ("own_", "ally"),
            ):
                if snake.startswith(prefix):
                    side = label
                    snake = snake[len(prefix) :]
                    break
        for prefix in ("evolved_", "evolution_", "evo_"):
            if snake.startswith(prefix):
                evo = True
                snake = snake[len(prefix) :]
                break
        for suffix in ("_evolved", "_evolution", "_evo"):
            if snake.endswith(suffix):
                evo = True
                snake = snake[: -len(suffix)]
                break
        body = _EXTRA.get(snake, snake)
        body = resolve_card_name(body)
        body = _EXTRA.get(body, body)
    parts: list[str] = []
    if side:
        parts.append(side)
    if evo:
        parts.append("evo")
    parts.append(body or "unknown")
    return "_".join(parts)


def _rename_split(data: dict) -> None:
    if "val" not in data:
        if "valid" in data:
            data["val"] = data.pop("valid")
        elif "validation" in data:
            data["val"] = data.pop("validation")


def _absolute_split(base: Path, value):
    if isinstance(value, list):
        return [_absolute_split(base, item) for item in value]
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    return str((base / path).resolve())


def _pin_paths(data: dict, source: Path) -> None:
    root = source.parent.resolve()
    if data.get("path"):
        root_path = Path(str(data["path"]))
        if not root_path.is_absolute():
            root_path = (source.parent / root_path).resolve()
        data["path"] = str(root_path)
        root = root_path
    for key in ("train", "val", "test"):
        if data.get(key):
            data[key] = _absolute_split(root, data[key])


def materialize_normalized_yaml(source: Path, dest: Path | None = None, cards: Path | None = None) -> Path:
    """寫一份類別已正規化的 data.yaml。原檔不動。Roboflow 的 valid 會改成 val。"""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("讀取 data.yaml 需要 PyYAML：py -3.12 -m pip install pyyaml") from exc
    if cards is not None and Path(cards).is_file():
        from cr_agent.state.tables import load_catalog

        load_catalog(str(cards))
    data = _read_yaml(source)
    normalized = [canonical_class_name(name) for name in class_names_from_mapping(data, source)]
    data["names"] = {index: name for index, name in enumerate(normalized)}
    data["nc"] = len(normalized)
    _rename_split(data)
    target = dest or source.with_suffix(".canonical.yaml")
    if target.parent.resolve() != source.parent.resolve():
        _pin_paths(data, source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def validate_names(path: Path, catalog_path: Path) -> list[str]:
    from cr_agent.state.tables import load_catalog

    catalog = load_catalog(str(catalog_path))
    missing = []
    for raw in load_class_names(path):
        if catalog.get(canonical_class_name(raw)) is None:
            missing.append(str(raw))
    return missing


def ensure_layout() -> None:
    dataset = ROOT / "data" / "yolo_dataset"
    (dataset / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dataset / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (dataset / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(parents=True, exist_ok=True)


def best_weights(model) -> Path:
    trainer = getattr(model, "trainer", None)
    candidates: list[Path] = []
    if trainer is not None:
        best = getattr(trainer, "best", None)
        if best:
            candidates.append(Path(str(best)))
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir:
            candidates.append(Path(str(save_dir)) / "weights" / "best.pt")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("訓練結束但找不到 best.pt")


def publish_detector(
    best_pt: Path,
    *,
    models_dir: Path,
    imgsz: int,
    device: str,
    builder=None,
) -> Path:
    """先落地 detector.pt，再試 onnx 與 engine。匯出失敗不拿掉 pt。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "detector.pt"
    source_pt = Path(best_pt)
    if source_pt.resolve() != target.resolve():
        shutil.copy2(source_pt, target)
    if builder is None:
        try:
            from ultralytics import YOLO
        except ImportError:
            print(ULTRALYTICS_HINT)
            print(f"警告：無法匯出，已保留 {target}")
            return target
        builder = YOLO
    try:
        model = builder(str(target))
    except (Exception, SystemExit) as exc:
        print(f"警告：無法載入 {target} 進行匯出，已保留權重。{exc}")
        return target
    for fmt, filename in (("onnx", "detector.onnx"), ("engine", "detector.engine")):
        try:
            exported = model.export(format=fmt, half=True, device=device, imgsz=imgsz)
        except (Exception, SystemExit) as exc:
            print(f"警告：匯出 {filename} 失敗，已保留 {target}。{exc}")
            continue
        produced = Path(str(exported))
        dest = models_dir / filename
        if produced.is_file() and produced.resolve() != dest.resolve():
            shutil.copy2(produced, dest)
        elif not dest.is_file():
            print(f"警告：匯出 {filename} 沒有產生檔案，已保留 {target}")
    print(f"偵測權重 {target}")
    return target


def train(
    data_path: Path,
    *,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    engine_path: Path,
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError:
        print(ULTRALYTICS_HINT)
        raise SystemExit(2)
    model = YOLO("yolo11s.pt")
    model.train(data=str(data_path), epochs=epochs, batch=batch, imgsz=imgsz, device=device)
    return publish_detector(
        best_weights(model),
        models_dir=engine_path.parent,
        imgsz=imgsz,
        device=device,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="訓練 YOLO，寫出 detector.pt，並嘗試匯出 onnx / engine")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--cards", default=str(ROOT / "configs" / "cards.yaml"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--engine", default=str(DEFAULT_ENGINE))
    args = parser.parse_args()
    ensure_layout()
    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"找不到 {data_path}")
        print("請放 Roboflow、KataCR，或 scripts/generate_synth_yolo.py 產生的 data.yaml。")
        return 2
    cards = Path(args.cards)
    missing = validate_names(data_path, cards)
    if missing:
        print("這些類別對不到卡表（正規化之後仍然沒有）：")
        for name in missing:
            print(f"  {name}")
        return 2
    normalized = materialize_normalized_yaml(data_path, cards=cards)
    raw_names = load_class_names(data_path)
    canon_names = load_class_names(normalized)
    renamed = [
        f"{old} → {new}"
        for old, new in zip(raw_names, canon_names)
        if old != new
    ]
    if renamed:
        print(f"類別已正規化，訓練用 {normalized}")
        for line in renamed:
            print(f"  {line}")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        print(ULTRALYTICS_HINT)
        return 2
    train(
        normalized,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        engine_path=Path(args.engine),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
