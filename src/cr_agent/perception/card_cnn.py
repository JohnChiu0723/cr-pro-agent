"""手牌槽 CNN。四層深度可分離卷積，一次看四張手牌加下一張。"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from cr_agent.perception.hud_reader import CardClassifier


IMAGE_SIZE = 64
EMPTY_LABELS = frozenset({"empty", "blank", "none", "unknown"})


def accept_card(name: str | None, confidence: float, min_confidence: float) -> str | None:
    """空槽類別，或最高分低於門檻，都當成沒认出。"""

    if name is None or name in EMPTY_LABELS:
        return None
    if float(confidence) < float(min_confidence):
        return None
    return name


def _torch():
    import torch
    from torch import nn

    return torch, nn


class CardSlotCNN:
    """4 層 depthwise separable conv。輸入 [B,3,64,64]，輸出 [B,類別數]。"""

    def __init__(self, num_classes: int) -> None:
        torch, nn = _torch()
        if int(num_classes) < 1:
            raise ValueError("至少要一個類別")

        class _Block(nn.Module):
            def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
                super().__init__()
                self.depth = nn.Conv2d(
                    in_channels,
                    in_channels,
                    3,
                    stride=stride,
                    padding=1,
                    groups=in_channels,
                    bias=False,
                )
                self.point = nn.Conv2d(in_channels, out_channels, 1, bias=False)
                self.norm = nn.BatchNorm2d(out_channels)
                self.act = nn.ReLU(inplace=True)

            def forward(self, x):
                return self.act(self.norm(self.point(self.depth(x))))

        class _Net(nn.Module):
            def __init__(self, classes: int) -> None:
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                )
                self.features = nn.Sequential(
                    _Block(32, 64, 2),
                    _Block(64, 96, 2),
                    _Block(96, 128, 2),
                    _Block(128, 160, 1),
                )
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.head = nn.Linear(160, classes)

            def forward(self, x):
                x = self.features(self.stem(x))
                return self.head(self.pool(x).flatten(1))

        self.num_classes = int(num_classes)
        self.net = _Net(self.num_classes)

    def forward(self, images):
        return self.net(images)

    def __call__(self, images):
        return self.forward(images)

    def parameters(self):
        return self.net.parameters()

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, state, strict: bool = True):
        return self.net.load_state_dict(state, strict=strict)

    def to(self, device):
        self.net.to(device)
        return self

    def eval(self):
        self.net.eval()
        return self

    def train(self, mode: bool = True):
        self.net.train(mode)
        return self


def image_to_tensor(image, size: int = IMAGE_SIZE):
    """RGB 圖收成 [1,3,size,size]，像素落到 0–1。空圖回 None。"""

    import numpy as np

    torch, _nn = _torch()
    if image is None:
        return None
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack((array, array, array), axis=-1)
    if array.ndim != 3 or array.shape[0] < 2 or array.shape[1] < 2 or array.shape[2] < 3:
        return None
    array = np.ascontiguousarray(array[..., :3])
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float()
    if float(tensor.detach().max()) > 1.5:
        tensor = tensor / 255.0
    if int(tensor.shape[-2]) != int(size) or int(tensor.shape[-1]) != int(size):
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(int(size), int(size)),
            mode="bilinear",
            align_corners=False,
        )
    return tensor


class CardSlotCNNClassifier(CardClassifier):
    def __init__(self, weights: str | Path, meta: str | Path) -> None:
        torch, _nn = _torch()
        payload = json.loads(Path(meta).read_text(encoding="utf-8"))
        classes = [str(name) for name in payload["classes"]]
        if not classes:
            raise ValueError("card_cnn_meta 沒有類別")
        self.classes = classes
        self.image_size = int(payload.get("image_size", IMAGE_SIZE))
        self.min_confidence = float(payload.get("min_confidence", 0.0))
        self.net = CardSlotCNN(len(classes))
        try:
            blob = torch.load(Path(weights), map_location="cpu", weights_only=True)
        except (TypeError, RuntimeError, ValueError, pickle.UnpicklingError):
            try:
                blob = torch.load(Path(weights), map_location="cpu", weights_only=False)
            except TypeError:
                blob = torch.load(Path(weights), map_location="cpu")
        state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        self.net.load_state_dict(state)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)
        self.net.eval()

    def identify(self, image) -> str | None:
        names = self.identify_many((image,))
        return names[0]

    def identify_many(self, images) -> list[str | None]:
        torch, _nn = _torch()
        tensors = []
        slots: list[int | None] = []
        for image in images:
            tensor = image_to_tensor(image, self.image_size)
            if tensor is None:
                slots.append(None)
                continue
            slots.append(len(tensors))
            tensors.append(tensor)
        names: list[str | None] = [None] * len(slots)
        if not tensors:
            return names
        batch = torch.cat(tensors, dim=0).to(self.device)
        with torch.inference_mode():
            scores = self.net(batch)
            probabilities = torch.softmax(scores, dim=-1)
            confidence, chosen = probabilities.max(dim=-1)
            chosen = chosen.detach().cpu().tolist()
            confidence = confidence.detach().cpu().tolist()
        for index, slot in enumerate(slots):
            if slot is None:
                continue
            names[index] = accept_card(
                self.classes[int(chosen[slot])],
                float(confidence[slot]),
                self.min_confidence,
            )
        return names
