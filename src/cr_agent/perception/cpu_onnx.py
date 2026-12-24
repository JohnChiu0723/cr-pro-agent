"""用處理器跑偵測模型時改走 ONNX Runtime。

權重和輸出不變，只是換一套計算程式。i7-14700K 上兩個模型同時跑、各 4 個執行緒：
PyTorch 每張約 230 ms，這裡約 120 ms，用掉的處理器時間不到一半。
轉好的檔案放在 runs/cpu_onnx，檔名帶權重的雜湊值，換權重就會重新轉。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

CACHE = Path(__file__).resolve().parents[3] / "runs" / "cpu_onnx"
MAX_THREADS = 8


def exported(weights: str | Path, height: int, width: int) -> Path:
    """這份權重、這個輸入大小的 ONNX 檔；沒有就轉一份。"""
    weights = Path(weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:12]
    target = CACHE / f"{weights.stem}-{digest}-{height}x{width}.onnx"
    if target.is_file():
        return target
    from ultralytics import YOLO

    CACHE.mkdir(parents=True, exist_ok=True)
    # 轉檔會寫在權重旁邊並蓋掉同名的 .onnx，所以在暫存資料夾裡轉。
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        copy = shutil.copy(weights, folder)
        made = YOLO(copy).export(
            format="onnx", imgsz=[height, width], half=False, dynamic=False, simplify=True, device="cpu", verbose=False,
        )
        os.replace(made, target)
    return target


class CpuSession:
    def __init__(self, weights: str | Path, shape: tuple[int, ...]) -> None:
        import onnxruntime as ort
        import torch

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(MAX_THREADS, torch.get_num_threads())
        options.inter_op_num_threads = 1
        # 預設會讓執行緒空轉等下一張圖，處理器時間多一倍，只快一成。
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.shape = tuple(int(size) for size in shape)
        self._session = ort.InferenceSession(
            str(exported(weights, *self.shape[2:])), options, providers=["CPUExecutionProvider"],
        )
        self._input = self._session.get_inputs()[0].name

    def __call__(self, tensor):
        import torch

        return torch.from_numpy(self._session.run(None, {self._input: tensor.float().numpy()})[0])
