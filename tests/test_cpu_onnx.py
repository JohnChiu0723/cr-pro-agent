"""用處理器時偵測模型改走 ONNX Runtime；用不了的時候照舊走 PyTorch。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cr_agent.perception import cpu_onnx
from cr_agent.perception.detector import YOLODetector

PREDICTOR = SimpleNamespace(inference=lambda tensor: "pytorch")


class Session:
    def __init__(self, weights, shape):
        self.shape = shape

    def __call__(self, tensor):
        return "onnx"


def detector(tmp_path, name="detector.pt"):
    (tmp_path / name).write_bytes(b"weights")
    return YOLODetector(str(tmp_path / name))


def test_the_processor_uses_onnx_for_the_shape_it_was_made_for(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_onnx, "CpuSession", Session)
    yolo = detector(tmp_path)
    assert yolo._forward(PREDICTOR, torch.zeros(1, 3, 64, 32)) == "onnx"
    assert yolo._forward(PREDICTOR, torch.zeros(1, 3, 32, 32)) == "pytorch"


def test_pytorch_still_works_when_onnx_cannot(tmp_path, monkeypatch, capsys):
    def broken(weights, shape):
        raise ImportError("沒有 onnxruntime")

    monkeypatch.setattr(cpu_onnx, "CpuSession", broken)
    yolo = detector(tmp_path)
    assert [yolo._forward(PREDICTOR, torch.zeros(1, 3, 64, 32)) for _ in range(2)] == ["pytorch"] * 2
    assert capsys.readouterr().out.count("照舊用 PyTorch") == 1


def test_only_pt_weights_are_converted(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_onnx, "CpuSession", Session)
    assert detector(tmp_path, "detector.onnx")._forward(PREDICTOR, torch.zeros(1, 3, 64, 32)) == "pytorch"


def test_new_weights_are_converted_again_and_nothing_beside_them_changes(tmp_path, monkeypatch):
    made = []

    class YOLO:
        def __init__(self, path):
            self.path = path

        def export(self, **options):
            made.append(options["imgsz"])
            target = self.path.replace(".pt", ".onnx")
            with open(target, "wb") as file:
                file.write(b"onnx")
            return target

    monkeypatch.setitem(__import__("sys").modules, "ultralytics", SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(cpu_onnx, "CACHE", tmp_path / "cache")
    weights, official = tmp_path / "detector.pt", tmp_path / "detector.onnx"
    weights.write_bytes(b"one")
    official.write_bytes(b"official")
    first = cpu_onnx.exported(weights, 64, 32)
    assert cpu_onnx.exported(weights, 64, 32) == first and made == [[64, 32]]
    weights.write_bytes(b"two")
    assert cpu_onnx.exported(weights, 64, 32) != first and len(made) == 2
    assert official.read_bytes() == b"official"
    assert sorted(path.suffix for path in (tmp_path / "cache").iterdir()) == [".onnx", ".onnx"]


def test_the_session_returns_what_the_network_returns(tmp_path, monkeypatch):
    class Doubles(torch.nn.Module):
        def forward(self, x):
            return x * 2

    path = tmp_path / "double.onnx"
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch.onnx.export(Doubles(), torch.zeros(1, 3, 8, 4), str(path))
    monkeypatch.setattr(cpu_onnx, "exported", lambda weights, height, width: path)
    tensor = torch.rand(1, 3, 8, 4)
    np.testing.assert_allclose(cpu_onnx.CpuSession("x.pt", tensor.shape)(tensor).numpy(), tensor.numpy() * 2)
