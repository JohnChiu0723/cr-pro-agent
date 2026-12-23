"""對戰外的畫面導覽：認得的頁面才點，不認得就不動作。

商店有真錢商品，所以這裡沒有「隨便點一下」的後備動作。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[3] / "assets" / "nav"

# 每頁的特徵區塊 (x0, y0, x1, y1)，720×1280。模板檔名為 <頁>_<序號>.png。
PAGE_PATCHES = {
    "lobby": ((320, 950, 410, 1000), (640, 110, 672, 160)),
    "menu": ((330, 392, 520, 440), (330, 575, 520, 625)),
    "camp_dialog": ((195, 575, 460, 620), (450, 705, 575, 775)),
    "result": ((315, 1130, 405, 1185),),
}
ACCOUNT_PATCH = (20, 255, 130, 288)
# 平均絕對差（0-255）。用絕對差而不是正規化相關，變暗的背景頁才不會被當成大廳。
MAX_DIFF = 18.0
SEARCH = 4

TAPS = {
    "battle_button": (363, 985),
    "menu_button": (655, 135),
    "camp_item": (430, 418),
    "dialog_ok": (490, 740),
    "result_ok": (360, 1158),
}


def patch_diff(image, template, box) -> float:
    """在 ±SEARCH 像素內找最小的平均絕對差。"""
    import cv2

    x0, y0, x1, y1 = box
    area = image[max(0, y0 - SEARCH):y1 + SEARCH, max(0, x0 - SEARCH):x1 + SEARCH]
    if area.shape[0] < template.shape[0] or area.shape[1] < template.shape[1]:
        return float("inf")
    squared = cv2.matchTemplate(area, template, cv2.TM_SQDIFF)
    _, _, (x, y), _ = cv2.minMaxLoc(squared)
    found = area[y:y + template.shape[0], x:x + template.shape[1]]
    return float(np.abs(found.astype(np.int16) - template.astype(np.int16)).mean())


class PageReader:
    def __init__(self, folder: Path = ASSETS) -> None:
        self.templates = {
            page: [_load(folder / f"{page}_{i}.png") for i in range(len(boxes))]
            for page, boxes in PAGE_PATCHES.items()
        }
        self.account = _load(folder / "account.png")

    def scores(self, image_rgb) -> dict[str, float]:
        return {
            page: max(patch_diff(image_rgb, t, box) for t, box in zip(self.templates[page], boxes))
            for page, boxes in PAGE_PATCHES.items()
        }

    def page(self, image_rgb) -> str:
        page, diff = min(self.scores(image_rgb).items(), key=lambda item: item[1])
        return page if diff <= MAX_DIFF else "unknown"

    def is_expected_account(self, image_rgb) -> bool:
        return patch_diff(image_rgb, self.account, ACCOUNT_PATCH) <= MAX_DIFF


def _load(path: Path):
    import cv2

    # imread 在 Windows 讀不了非 ASCII 路徑。
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@dataclass
class Navigator:
    """決定下一個點擊。同一頁要連看兩次才點，點完等畫面換頁再重試。"""

    mode: str
    unknown_timeout_s: float = 90.0
    retry_s: float = 4.0
    max_retries: int = 5
    _page: str = ""
    _since: float = 0.0
    _seen: int = 0
    _tapped_at: float | None = None
    _taps: int = 0
    stop_reason: str | None = field(default=None)

    def __post_init__(self) -> None:
        if self.mode not in ("battle", "camp"):
            raise ValueError(f"未知模式：{self.mode}")

    def reset(self) -> None:
        self._page, self._seen, self._tapped_at, self._taps = "", 0, None, 0
        self.stop_reason = None

    def target(self, page: str, *, ready: bool) -> str | None:
        """ready 表示出牌程式已就緒；還沒就緒只收掉結算頁，不開新局。"""
        if page == "result":
            return "result_ok"
        if not ready:
            return None
        if self.mode == "battle":
            return "battle_button" if page == "lobby" else None
        return {"lobby": "menu_button", "menu": "camp_item", "camp_dialog": "dialog_ok"}.get(page)

    def step(self, page: str, now: float, *, ready: bool) -> str | None:
        if page != self._page:
            self._page, self._since, self._seen = page, now, 0
            self._tapped_at, self._taps = None, 0
        self._seen += 1
        if page == "battle":
            return None
        name = self.target(page, ready=ready)
        if name is None:
            wrong_page = page != "lobby"
            if wrong_page and now - self._since > self.unknown_timeout_s:
                self.stop_reason = f"停在無法處理的畫面（{page}）超過 {self.unknown_timeout_s:.0f} 秒"
            return None
        if self._seen < 2:
            return None
        if self._tapped_at is not None and now - self._tapped_at < self.retry_s:
            return None
        if self._taps >= self.max_retries:
            self.stop_reason = f"在 {page} 點了 {self._taps} 次都沒有換頁"
            return None
        self._tapped_at = now
        self._taps += 1
        return name
