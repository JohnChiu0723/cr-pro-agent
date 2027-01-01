"""偵測介面。權重可以是 engine、onnx 或 pt，都交給 ultralytics 在 GPU 上跑。"""

from __future__ import annotations

from dataclasses import dataclass

from cr_agent.perception.hp_reader import hp_ratio
from cr_agent.state.schemas import UnitState


@dataclass(frozen=True)
class ClassSpec:
    name: str
    category: str
    side: str | None = None
    air: bool = False


@dataclass(frozen=True)
class Detection:
    name: str
    category: str
    side: str | None
    confidence: float
    foot_x_norm: float
    foot_y_norm: float
    bbox: tuple[float, float, float, float]
    air: bool = False
    evolved: bool = False


# 實機預設。手牌與聖水條在這個門檻以下常被看成士兵。
DEFAULT_CONFIDENCE = 0.50
# 信心在這個數字和門檻之間的框另外放在 faint：頭上有等級牌、確定那裡有單位時才拿來用。
FAINT_CONFIDENCE = 0.10
# 每次重走 ultralytics predict() 在這台 4070 上大約 20ms。固定 720×1280 的 FP16 forward
# 收成 CUDA graph 之後，imgsz 640 的整段 detect 實測平均約 6ms。
LIVE_IMGSZ = 640
# 720×1280 上，y <= 65 是頂部標題列，y >= 1015 是手牌與聖水。
BATTLEFIELD_TOP_MAX_Y = 65
BATTLEFIELD_BOTTOM_MIN_Y = 1015
# 純競技場。左右是 arena_roi，上緣在獎盃數字下面，下緣在手牌藍托盤前面。
# 偵測完再把框映回整張 720×1280，後面的競技場座標不用改。
ARENA_CROP_XYXY = (58, 100, 662, 1032)
# 塔的位置與血量由 hp_reader 固定座標追蹤，YOLO 不再把它們當場上單位。
DEFENSE_TOWER_NAMES = frozenset(
    {
        "tower_princess",
        "princess_tower",
        "cannoneer",
        "dagger_duchess",
    }
)


DEFAULT_CLASSES: tuple[ClassSpec, ...] = (
    ClassSpec("hog_rider", "unit"),
    ClassSpec("musketeer", "unit"),
    ClassSpec("cannon", "building"),
    ClassSpec("ice_golem", "unit"),
    ClassSpec("ice_spirit", "unit"),
    ClassSpec("skeletons", "unit"),
    ClassSpec("evo_skeletons", "evolution"),
    ClassSpec("knight", "unit"),
    ClassSpec("bats", "unit", air=True),
    ClassSpec("fireball", "spell_projectile", air=True),
    ClassSpec("log", "spell_projectile"),
    ClassSpec("rocket", "spell_projectile", air=True),
    ClassSpec("zap", "spell_projectile", air=True),
    ClassSpec("arrows", "spell_projectile", air=True),
    ClassSpec("princess", "tower_troop"),
    ClassSpec("cannoneer", "tower_troop"),
    ClassSpec("dagger_duchess", "tower_troop"),
)


def _split_name(raw: str, evolved: bool) -> tuple[str, str | None, bool]:
    """enemy_evo_skeletons → (skeletons, enemy, True)。沒有前綴就保持原名。"""
    side = None
    name = raw
    if name.startswith("ally_"):
        side = "ally"
        name = name[5:]
    elif name.startswith("enemy_"):
        side = "enemy"
        name = name[6:]
    if name.startswith("evo_"):
        evolved = True
        name = name[4:]
    elif name.endswith("_evo"):
        evolved = True
        name = name[:-4]
    return name, side, evolved


def is_defense_tower(name: str, category: str | None = None) -> bool:
    """公主塔、加農砲塔、匕首公爵夫人。血量另走固定座標，不進單位清單。"""
    base, _side, _evolved = _split_name(name, False)
    if category == "tower_troop":
        return True
    return base in DEFENSE_TOWER_NAMES or name in DEFENSE_TOWER_NAMES


def mask_non_battlefield(image):
    """塗黑頂部標題列與底部手牌、聖水。推論座標仍相對整張 720×1280。"""
    import numpy as np

    array = np.array(image, copy=True)
    if array.size == 0 or array.ndim < 2:
        return array
    height = int(array.shape[0])
    top = min(height, BATTLEFIELD_TOP_MAX_Y + 1)
    if top > 0:
        array[:top] = 0
    if height > BATTLEFIELD_BOTTOM_MIN_Y:
        array[BATTLEFIELD_BOTTOM_MIN_Y:] = 0
    return np.ascontiguousarray(array)


def decode_yolo(
    rows: list[tuple[float, float, float, float, float, int]],
    classes: list[ClassSpec] | tuple[ClassSpec, ...],
    *,
    threshold: float = 0.25,
    side: str | None = None,
) -> list[Detection]:
    """每一列是歸一化的 (cx, cy, w, h, conf, class_id)。

    地面單位用腳底（框的下緣中點），飛行物、法術和塔部隊用框心。
    座標保持浮點，不收成整數格。
    """
    found: list[Detection] = []
    for cx, cy, width, height, confidence, class_id in rows:
        if confidence < threshold or class_id < 0 or class_id >= len(classes):
            continue
        spec = classes[class_id]
        name, inferred_side, evolved = _split_name(spec.name, spec.category == "evolution")
        if is_defense_tower(name, spec.category):
            continue
        uses_center = spec.air or spec.category in ("spell_projectile", "tower_troop")
        foot_y = cy if uses_center else cy + height / 2.0
        left = cx - width / 2.0
        top = cy - height / 2.0
        found.append(
            Detection(
                name=name,
                category=spec.category,
                side=side if side is not None else (spec.side or inferred_side),
                confidence=float(confidence),
                foot_x_norm=float(cx),
                foot_y_norm=float(foot_y),
                bbox=(float(left), float(top), float(width), float(height)),
                air=spec.air or spec.category == "spell_projectile",
                evolved=evolved,
            )
        )
    return found


def _box_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    """歸一化 (x, y, w, h)。不同類別疊在同一隻單位上時，只留信心較高的框。"""

    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    ix1 = max(lx, rx)
    iy1 = max(ly, ry)
    ix2 = min(lx + lw, rx + rw)
    iy2 = min(ly + lh, ry + rh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = lw * lh + rw * rh - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


def suppress_overlaps(found: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    ordered = sorted(found, key=lambda item: item.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if any(_box_iou(det.bbox, other.bbox) >= iou_threshold for other in kept):
            continue
        kept.append(det)
    return kept


class Detector:
    def detect(self, frame) -> list[Detection]:
        return []


class MockDetector(Detector):
    def __init__(self, scripted: list[list[Detection]] | None = None) -> None:
        self._scripted = list(scripted or [])

    def detect(self, frame) -> list[Detection]:
        if not self._scripted:
            return []
        return list(self._scripted.pop(0))


def gpu_inference(device=0, half: bool = True) -> tuple[object, bool]:
    """CUDA 可用時維持呼叫端指定的裝置與 FP16，否則退回 CPU。"""
    if not half:
        return device, False
    try:
        import torch

        if torch.cuda.is_available():
            return device, True
    except Exception:
        pass
    return "cpu", False


def onnx_cuda_available() -> bool:
    """CPU 版 onnxruntime 沒有 CUDAExecutionProvider，那種權重會把整條迴圈拖離 GPU。"""
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def preferred_weight_names() -> tuple[str, ...]:
    names = ["detector.engine", "detector.pt"]
    if onnx_cuda_available():
        names.append("detector.onnx")
    return tuple(names)


def _ordered_names(names) -> list[str]:
    if names is None:
        return [spec.name for spec in DEFAULT_CLASSES]
    if isinstance(names, dict):
        keys = sorted(names, key=lambda item: int(item))
        return [str(names[key]) for key in keys]
    return [str(item) for item in names]


def names_read_as(names, read_as: dict[str, str]):
    """某一版權重把甲固定叫成乙時，照權重旁的對照表換回來，類別編號不變。"""
    ordered = _ordered_names(names)
    if unknown := (set(read_as) | set(read_as.values())) - set(ordered):
        raise ValueError(f"對照表裡有權重沒有的名字：{sorted(unknown)}")
    return [read_as.get(name, name) for name in ordered]


def specs_from_names(names) -> list[ClassSpec]:
    known = {spec.name: spec for spec in DEFAULT_CLASSES}
    specs: list[ClassSpec] = []
    ordered = _ordered_names(names)
    # 公主塔另有一類的權重，「公主」就是那張三費的牌，不是塔。
    princess_is_card = any(_split_name(raw, False)[0] == "tower_princess" for raw in ordered)
    for raw in ordered:
        base, side, evolved = _split_name(raw, False)
        template = None if base == "princess" and princess_is_card else known.get(base)
        if evolved:
            category = "evolution"
        elif base in DEFENSE_TOWER_NAMES or raw in DEFENSE_TOWER_NAMES:
            category = "tower_troop"
        elif template is not None:
            category = template.category
        else:
            category = "unit"
        air = False if template is None else template.air
        specs.append(ClassSpec(raw, category, side=side, air=air))
    return specs


def _as_floats(value) -> list[float]:
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return [float(item) for item in array]


class YOLODetector(Detector):
    """ultralytics 載入 engine、onnx 或 pt。.pt 固定在 cuda:0 做 FP16。"""

    def __init__(
        self,
        weights_path: str,
        classes: tuple[ClassSpec, ...] = DEFAULT_CLASSES,
        *,
        threshold: float = DEFAULT_CONFIDENCE,
        device: int | str = 0,
        half: bool = True,
        imgsz: int | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.engine_path = weights_path
        self.classes = classes
        self.threshold = threshold
        self.faint: list[Detection] = []
        self.device = device
        self.half = half
        # 沒指定就用權重訓練時的尺寸，讀不到才用 LIVE_IMGSZ。
        self.imgsz = LIVE_IMGSZ if imgsz is None else int(imgsz)
        self._imgsz_fixed = imgsz is not None
        self._model = None
        self._read_as: dict[str, str] = {}
        self._graphs_enabled = False
        self._graph = None
        self._graph_key = None
        self._static_in = None
        self._static_out = None
        self._cpu_session = None  # False 代表試過、用不了

    def inference_settings(self) -> tuple[object, bool]:
        # .pt 強制 RTX 上的 PyTorch CUDA FP16，避免落到 CPU onnx。
        if str(self.weights_path).lower().endswith(".pt"):
            return gpu_inference("cuda:0", True)
        if self.device == "cpu":
            return "cpu", False
        return gpu_inference(self.device, self.half)

    def load(self) -> None:
        import os

        if self._model is not None:
            return
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(f"找不到偵測權重：{self.weights_path}")
        beside = os.path.splitext(self.weights_path)[0] + ".read_as.json"
        if os.path.isfile(beside):
            import json

            with open(beside, encoding="utf-8") as file:
                self._read_as = json.load(file)
        from ultralytics import YOLO

        model = YOLO(self.weights_path)
        if str(self.weights_path).lower().endswith(".pt"):
            self.device = "cuda:0"
            self.half = True
            try:
                model.fuse()
            except Exception:
                pass
        if not self._imgsz_fixed:
            trained = (getattr(model, "overrides", None) or {}).get("imgsz")
            if isinstance(trained, int) and trained > 0:
                self.imgsz = trained
        self._model = model
        self._warm_predictor()

    def _warm_predictor(self) -> None:
        """第一次 predict 會建 predictor，順便把 self.imgsz 的 cuDNN kernel 暖好。"""
        import numpy as np

        try:
            import torch

            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        blank = np.zeros((1280, 720, 3), dtype=np.uint8)
        self._graphs_enabled = False
        self.detect(blank)
        self.detect(blank)
        self.detect(blank)
        self._graphs_enabled = True
        self.detect(blank)
        self.detect(blank)

    def _rgb_to_bgr(self, array):
        import cv2
        import numpy as np

        if array.ndim == 2:
            rgb = np.stack([array, array, array], axis=-1)
        else:
            rgb = array[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)

    def _arena_view(self, bgr):
        """720×1280 才裁純競技場。比較小的圖維持原樣，給測試和暖機以外的呼叫。"""
        import numpy as np

        height, width = bgr.shape[:2]
        x0, y0, x1, y1 = ARENA_CROP_XYXY
        if height < y1 or width < x1:
            return bgr, None
        return np.ascontiguousarray(bgr[y0:y1, x0:x1]), (x0, y0, x1 - x0, y1 - y0)

    def _remap_to_frame(self, det, origin, full_w: int, full_h: int):
        if origin is None:
            return det
        x0, y0, crop_w, crop_h = origin
        left, top, width, height = det.bbox
        return Detection(
            name=det.name,
            category=det.category,
            side=det.side,
            confidence=det.confidence,
            foot_x_norm=(x0 + det.foot_x_norm * crop_w) / full_w,
            foot_y_norm=(y0 + det.foot_y_norm * crop_h) / full_h,
            bbox=(
                (x0 + left * crop_w) / full_w,
                (y0 + top * crop_h) / full_h,
                width * crop_w / full_w,
                height * crop_h / full_h,
            ),
            air=det.air,
            evolved=det.evolved,
        )

    def _bgr_for_model(self, array):
        import cv2
        import numpy as np

        if array.ndim == 2:
            rgb = np.stack([array, array, array], axis=-1)
        else:
            rgb = array[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        height = int(bgr.shape[0])
        top = min(height, BATTLEFIELD_TOP_MAX_Y + 1)
        if top > 0:
            bgr[:top] = 0
        if height > BATTLEFIELD_BOTTOM_MIN_Y:
            bgr[BATTLEFIELD_BOTTOM_MIN_Y:] = 0
        return bgr

    def _call_predict(self, bgr):
        device, half = self.inference_settings()
        kwargs = {
            "source": bgr,
            "conf": min(self.threshold, FAINT_CONFIDENCE),
            "verbose": False,
            "device": device,
            "half": half,
            "imgsz": self.imgsz,
            "agnostic_nms": True,
        }
        try:
            return self._model.predict(**kwargs)
        except Exception:
            if not kwargs["half"]:
                raise
            kwargs["half"] = False
            return self._model.predict(**kwargs)

    def _predictor_ready(self, predictor) -> bool:
        return (
            predictor is not None
            and getattr(predictor, "model", None) is not None
            and hasattr(predictor, "preprocess")
            and hasattr(predictor, "inference")
            and hasattr(predictor, "postprocess")
        )

    def _reuse_predict(self, predictor, bgr):
        predictor.args.imgsz = self.imgsz
        predictor.imgsz = [self.imgsz, self.imgsz]
        predictor.args.conf = min(self.threshold, FAINT_CONFIDENCE)
        predictor.args.agnostic_nms = True
        predictor.batch = (["frame"], [bgr], [""])
        tensor = predictor.preprocess([bgr])
        preds = self._forward(predictor, tensor)
        return predictor.postprocess(preds, tensor, [bgr])

    def _forward(self, predictor, tensor):
        if not getattr(tensor, "is_cuda", False):
            return self._forward_on_cpu(predictor, tensor)
        if not self._graphs_enabled:
            return predictor.inference(tensor)
        key = (tuple(int(v) for v in tensor.shape), str(tensor.dtype), str(tensor.device))
        if self._graph_key != key:
            self._capture_graph(predictor, tensor)
            if self._graph_key != key:
                return predictor.inference(tensor)
        try:
            self._static_in.copy_(tensor)
            self._graph.replay()
        except Exception as exc:
            # replay 丟出 allocator 錯誤時，這一幀和之後都改走一般推論。
            self._graphs_enabled = False
            self._reuse_error = exc
            return predictor.inference(tensor)
        return self._static_out

    def _forward_on_cpu(self, predictor, tensor):
        import os

        weights = str(self.weights_path)
        if self._cpu_session is None:
            self._cpu_session = False
            if weights.lower().endswith(".pt") and os.path.isfile(weights):
                try:
                    from cr_agent.perception.cpu_onnx import CpuSession

                    self._cpu_session = CpuSession(weights, tuple(tensor.shape))
                except Exception as exc:
                    # 少了套件或轉檔失敗時照舊用 PyTorch，只是比較慢。
                    self._reuse_error = exc
                    print(f"偵測模型沒辦法改用 ONNX Runtime，照舊用 PyTorch：{exc}", flush=True)
        if self._cpu_session and self._cpu_session.shape == tuple(tensor.shape):
            return self._cpu_session(tensor)
        return predictor.inference(tensor)

    def _capture_graph(self, predictor, tensor) -> None:
        import torch

        static_in = tensor.detach().clone()
        model = predictor.model
        try:
            for _ in range(3):
                model(static_in)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = model(static_in)
        except Exception as exc:
            self._graphs_enabled = False
            self._reuse_error = exc
            return
        self._graph = graph
        self._static_in = static_in
        self._static_out = static_out
        self._graph_key = (tuple(int(v) for v in tensor.shape), str(tensor.dtype), str(tensor.device))

    def _rows_from_boxes(self, boxes) -> list[tuple[float, float, float, float, float, int]]:
        if boxes is None:
            return []
        xywh = getattr(boxes, "xywhn", None)
        if xywh is not None and not isinstance(boxes, (list, tuple)):
            import numpy as np

            conf = boxes.conf
            cls = boxes.cls
            if hasattr(xywh, "detach"):
                import torch

                packed = torch.cat(
                    (xywh.detach(), conf.detach().reshape(-1, 1), cls.detach().reshape(-1, 1)),
                    dim=1,
                )
                packed = packed.float().cpu().numpy()
            else:
                xywh = np.asarray(xywh, dtype=np.float64)
                conf = np.asarray(conf, dtype=np.float64).reshape(-1, 1)
                cls = np.asarray(cls, dtype=np.float64).reshape(-1, 1)
                packed = np.concatenate((xywh, conf, cls), axis=1)
            rows = []
            for row in packed:
                if len(row) < 6:
                    continue
                rows.append((float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(round(float(row[5])))))
            return rows
        rows = []
        for box in boxes:
            xywh = _as_floats(box.xywhn)
            if len(xywh) < 4:
                continue
            confidence = _as_floats(box.conf)[0]
            class_id = int(round(_as_floats(box.cls)[0]))
            rows.append((xywh[0], xywh[1], xywh[2], xywh[3], confidence, class_id))
        return rows

    def detect(self, frame) -> list[Detection]:
        if self._model is None:
            self.load()
        self.faint = []
        image = getattr(frame, "image", frame)
        if image is None:
            return []
        import numpy as np

        array = np.asarray(image)
        if array.size == 0 or array.ndim < 2:
            return []
        bgr = self._rgb_to_bgr(array)
        view, origin = self._arena_view(bgr)
        predictor = getattr(self._model, "predictor", None)
        if self._predictor_ready(predictor):
            try:
                results = self._reuse_predict(predictor, view)
            except Exception as exc:
                self._reuse_error = exc
                results = self._call_predict(view)
        else:
            results = self._call_predict(view)
        if not results:
            return []
        result = results[0]
        names = getattr(self._model, "names", None) or getattr(result, "names", None)
        if names and self._read_as:
            names = names_read_as(names, self._read_as)
        specs = specs_from_names(names) if names else list(self.classes)
        rows = self._rows_from_boxes(getattr(result, "boxes", None))
        found = suppress_overlaps(decode_yolo(rows, specs, threshold=min(self.threshold, FAINT_CONFIDENCE)))
        full_h, full_w = bgr.shape[:2]
        found = [self._remap_to_frame(det, origin, full_w, full_h) for det in found]
        self.faint = [det for det in found if det.confidence < self.threshold]
        return [det for det in found if det.confidence >= self.threshold]


class TensorRTDetector(YOLODetector):
    """舊名稱。engine、onnx、pt 都走 ultralytics，不再自己綁 TensorRT。"""


class SupplementedDetector(Detector):
    """原模型照舊認它學過的卡，補充模型只負責原模型沒學過的卡。

    兩者框到同一個東西時留信心高的：原模型遇到沒學過的單位會硬認成長得像的卡，
    補充模型偶爾也會把騎士這類舊單位看成新卡。
    """

    def __init__(self, base: YOLODetector, extra: YOLODetector) -> None:
        self.base, self.extra = base, extra
        self.new_names: frozenset[str] = frozenset()
        self._pool = None

    @property
    def imgsz(self) -> int:
        return self.base.imgsz

    def load(self) -> None:
        self.base.load()
        self.extra.load()
        known, wider = ({_split_name(raw, False)[0] for raw in _ordered_names(d._model.names)}
                        for d in (self.base, self.extra))
        self.new_names = frozenset(wider - known)
        if not self.new_names:
            raise ValueError(f"補充權重沒有新的卡：{self.extra.weights_path}")
        if self.base.inference_settings()[0] == "cpu":
            # 用處理器時兩個模型各約 120 ms，同時跑才不會把反應拖慢一倍。
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(1, thread_name_prefix="extra-detector")

    def detect(self, frame) -> list[Detection]:
        if not self.new_names:
            self.load()
        if self._pool is None:
            extra, found = self.extra.detect(frame), self.base.detect(frame)
        else:
            pending = self._pool.submit(self.extra.detect, frame)
            found = self.base.detect(frame)
            extra = pending.result()
        self.faint = sorted(
            [*getattr(self.base, "faint", ()),
             *(d for d in getattr(self.extra, "faint", ()) if d.name in self.new_names)],
            key=lambda d: d.confidence, reverse=True,
        )
        added = [d for d in extra if d.name in self.new_names]
        added = [new for new in added
                 if all(d.confidence < new.confidence for d in found if _covered(d.bbox, new.bbox))]
        return added + [d for d in found if not any(_covered(d.bbox, new.bbox) for new in added)]


def _covered(a, b) -> bool:
    """較小的框有六成以上落在另一個框裡。大小差很多的重複框，IoU 看不出來。"""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return width > 0 and height > 0 and width * height >= 0.6 * min(a[2] * a[3], b[2] * b[3])


BAR_FOOT_OFFSET_PX = 16.0
# 血條框原本四邊各外擴 4px。等級徽章在血條左下方，再往左、往下各 28px 才蓋得住。
TOWER_MASK_PAD_PX = 4
TOWER_BADGE_LEFT_PX = 28
TOWER_BADGE_DOWN_PX = 28


class ColorBlobUnitDetector(Detector):
    """沒有權重時，用血條顏色找場上單位。紅是敵方，藍是我方，六座塔的血條排除。"""

    def __init__(self, calibration=None, *, offset_px: float = BAR_FOOT_OFFSET_PX) -> None:
        self.calibration = calibration
        self.offset_px = float(offset_px)

    def detect(self, frame) -> list[Detection]:
        units = self.detect_units(frame)
        image = getattr(frame, "image", frame)
        try:
            import numpy as np

            array = np.asarray(image)
            height, width = array.shape[:2]
        except (TypeError, ValueError, AttributeError):
            return []
        if width <= 0 or height <= 0:
            return []
        found: list[Detection] = []
        for unit in units:
            if self.calibration is not None:
                px, py = self.calibration.arena_to_screen(unit.x, unit.y)
            else:
                px = unit.x / 18.0 * width
                py = (1.0 - unit.y / 32.0) * height
            found.append(
                Detection(
                    name=unit.name,
                    category=unit.category,
                    side=unit.side,
                    confidence=0.5,
                    foot_x_norm=float(px) / width,
                    foot_y_norm=float(py) / height,
                    bbox=(
                        max(0.0, float(px) / width - 0.02),
                        max(0.0, float(py) / height - 0.03),
                        0.04,
                        0.03,
                    ),
                    air=unit.air,
                    evolved=unit.evolved,
                )
            )
        return found

    def detect_units(self, frame) -> list[UnitState]:
        image = getattr(frame, "image", frame)
        try:
            import cv2
            import numpy as np
        except ImportError:
            return []
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] < 3 or array.size == 0:
            return []
        rgb = np.ascontiguousarray(array[:, :, :3])
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        height, width = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        red = ((hue <= 10) | (hue >= 170)) & (sat >= 90) & (val >= 90)
        blue = (hue >= 95) & (hue <= 135) & (sat >= 80) & (val >= 80)
        dark = val <= 80
        arena = _arena_mask(height, width, self.calibration)
        towers = _tower_mask(height, width, self.calibration)
        units: list[UnitState] = []
        for fill, side in ((red, "enemy"), (blue, "ally")):
            units.extend(
                self._bars(rgb, fill & arena & ~towers, dark & arena & ~towers, side, width, height)
            )
        return units

    def _bars(self, rgb, fill, dark, side: str, width: int, height: int) -> list[UnitState]:
        import cv2
        import numpy as np

        fill_u8 = fill.astype(np.uint8)
        if int(fill_u8.sum()) < 8:
            return []
        # 只從有顏色的血條連通塊出發，再往右吃掉同一列的深色槽，避免把整片暗背景算進去。
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(fill_u8, connectivity=8)
        found: list[UnitState] = []
        for index in range(1, count):
            left, top, box_w, box_h, area = (int(v) for v in stats[index])
            if box_w < 8 or box_w > 56 or box_h < 2 or box_h > 10 or area < 8:
                continue
            if box_w < box_h * 2:
                continue
            bottom = min(height, top + box_h)
            right = min(width, left + box_w)
            extended = 0
            while right < width and extended < box_w:
                if float(dark[top:bottom, right].mean()) < 0.45:
                    break
                right += 1
                extended += 1
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            if _point_in_towers(center_x, center_y, self.calibration):
                continue
            patch = rgb[top:bottom, left:right]
            ratio = hp_ratio(patch)
            if ratio is None:
                filled = int(fill[top:bottom, left:right].sum())
                total = max(1, (right - left) * (bottom - top))
                ratio = filled / total
            foot_x = center_x
            foot_y = bottom + self.offset_px
            x, y = _to_arena(foot_x, foot_y, width, height, self.calibration)
            found.append(
                UnitState(
                    name="unknown",
                    category="unit",
                    side=side,
                    x=x,
                    y=y,
                    hp_ratio=float(ratio),
                )
            )
        return found


def detector_weight_candidates(hint: str | None = None, search_roots=None) -> list:
    """同一個目錄裡先 engine，再 pt。onnx 僅在 CUDAExecutionProvider 可用時才列入。"""
    from pathlib import Path

    roots: list[Path] = []
    explicit = None
    if hint:
        hint_path = Path(hint)
        if hint_path.is_file():
            explicit = hint_path
        roots.append(hint_path.parent if hint_path.suffix else hint_path)
    if search_roots is not None:
        roots.extend(Path(item) for item in search_roots)
    else:
        roots.append(Path.cwd() / "models")
        roots.append(Path(__file__).resolve().parents[3] / "models")
    ordered = []
    seen_roots: set[str] = set()
    seen_files: set[str] = set()

    def add(path: Path) -> None:
        if path.suffix.lower() == ".onnx" and not onnx_cuda_available():
            return
        if not path.is_file():
            return
        key = str(path.resolve())
        if key in seen_files:
            return
        seen_files.add(key)
        ordered.append(path)

    names = preferred_weight_names()
    for root in roots:
        key = str(root)
        if key in seen_roots:
            continue
        seen_roots.add(key)
        for name in names:
            add(root / name)
    if explicit is not None:
        add(explicit)
    return ordered


def resolve_detector_weights(hint: str | None = None, search_roots=None):
    """依序找 detector.engine、detector.pt，CUDA 版 onnx 排在最後。"""
    found = detector_weight_candidates(hint, search_roots=search_roots)
    return found[0] if found else None


def _detector_for_weights(path) -> YOLODetector:
    text = str(path)
    suffix = text.lower()
    if suffix.endswith(".pt") or suffix.endswith(".onnx"):
        return YOLODetector(text, threshold=DEFAULT_CONFIDENCE, device="cuda:0", half=True)
    return YOLODetector(text, threshold=DEFAULT_CONFIDENCE)


def select_detector(
    engine_path: str = "models/detector.engine",
    calibration=None,
    search_roots=None,
) -> Detector:
    """有 engine、CUDA 版 onnx 或 pt 就用 ultralytics 載入，否則退回血條顏色偵測。"""
    errors: list[str] = []
    for path in detector_weight_candidates(engine_path, search_roots=search_roots):
        try:
            detector = _detector_for_weights(path)
            detector.load()
            return detector
        except Exception as exc:
            print(f"警告：無法載入 {path.name}。{exc}")
            errors.append(f"{path.name}: {exc}")
    if errors:
        print("警告：沒有可用的偵測權重，改用血條顏色偵測。")
    return ColorBlobUnitDetector(calibration)


def _arena_mask(height: int, width: int, calibration):
    import numpy as np

    mask = np.zeros((height, width), dtype=bool)
    if calibration is None or calibration.roi is None:
        mask[:, :] = True
        return mask
    left, top, right, bottom = (int(v) for v in calibration.roi)
    left = max(0, min(width, left))
    right = max(0, min(width, right))
    top = max(0, min(height, top))
    bottom = max(0, min(height, bottom))
    mask[top:bottom, left:right] = True
    return mask


def _tower_mask(height: int, width: int, calibration):
    import numpy as np

    mask = np.zeros((height, width), dtype=bool)
    if calibration is None:
        return mask
    for roi in getattr(calibration, "tower_rois", {}).values():
        left, top, right, bottom = (int(v) for v in roi)
        left = max(0, left - TOWER_MASK_PAD_PX - TOWER_BADGE_LEFT_PX)
        top = max(0, top - TOWER_MASK_PAD_PX)
        right = min(width, right + TOWER_MASK_PAD_PX)
        bottom = min(height, bottom + TOWER_MASK_PAD_PX + TOWER_BADGE_DOWN_PX)
        mask[top:bottom, left:right] = True
    return mask


def _point_in_towers(x: float, y: float, calibration, pad: float = TOWER_MASK_PAD_PX) -> bool:
    if calibration is None:
        return False
    for roi in getattr(calibration, "tower_rois", {}).values():
        left, top, right, bottom = roi
        if (
            left - pad - TOWER_BADGE_LEFT_PX <= x <= right + pad
            and top - pad <= y <= bottom + pad + TOWER_BADGE_DOWN_PX
        ):
            return True
    return False


def _to_arena(px: float, py: float, width: int, height: int, calibration) -> tuple[float, float]:
    if calibration is not None:
        x, y = calibration.screen_to_arena(px, py)
    else:
        x = px / max(width, 1) * 18.0
        y = (1.0 - py / max(height, 1)) * 32.0
    return min(18.0, max(0.0, x)), min(32.0, max(0.0, y))
