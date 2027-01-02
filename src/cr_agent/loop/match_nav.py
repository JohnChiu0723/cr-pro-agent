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
    # 真人對戰的結算頁有「再來一場」和「確定」兩顆按鈕。
    "battle_result": ((185, 1145, 315, 1185), (440, 1138, 505, 1178)),
    # 升獎盃後偶爾會停在獎盃之路。只認「確定」會誤點別的對話框，所以連底部灰列和左側進度條一起比。
    "trophy_road": ((285, 1200, 435, 1262), (20, 1185, 250, 1270), (4, 1080, 60, 1170)),
    # 重開遊戲後跳出來的活動公告。只認右上角的紅色叉叉，也只按它。
    "news": ((626, 160, 664, 198),),
    # 節慶活動贏了會送的吊飾：先「點擊打開」，再點一下收掉。球的顏色隨稀有度變，「點擊打開」會縮放閃動，
    # 打開後下面的字也分「已解鎖」和「重複拼圖」，所以只認金屬吊環和「拼圖」標題。
    "ornament": ((288, 430, 432, 500),),
    "ornament_open": ((300, 318, 422, 380),),
    # 史詩拼圖的底色是亮紫色，和上面那張差一點點超過上限。
    "ornament_open_purple": ((300, 318, 422, 380),),
    # 另一款比較大、會左右搖的吊飾，兩個擺動位置各一張。重開遊戲後它還在，不收掉就回不了大廳。
    "ornament_big": ((318, 390, 402, 450),),
    "ornament_big_swung": ((318, 390, 402, 450),),
    # 徽章升級（對戰勝利、卡牌收藏等級）：藍格底加徽章兩側的青色光。選獎勵的頁底色一樣但沒有光，不能混。
    "badge_up": ((0, 900, 200, 1130), (185, 440, 240, 560), (480, 440, 535, 560)),
    # 「失去連線，請重新登入」。不按它，重開遊戲就會重新連線。
    "offline": ((112, 568, 216, 602),),
}
# 每日任務重置後「對戰」按鈕少了下面兩行字，標題往下移 21 像素。
MOVED_DOWN = {"lobby": ((0, 21),)}
# 和寶箱一樣點中間就好的頁。
LIKE_CHEST = ("ornament", "ornament_open", "ornament_open_purple", "ornament_big", "ornament_big_swung", "badge_up")
# 開寶箱：底色隨等級變，地板花紋不變。實機寶箱畫面 0.66 以上，其他畫面最高 0.10。
CHEST_FLOOR = ((0, 900, 200, 1130), (520, 900, 720, 1130))
MIN_FLOOR = 0.45
# 斷線時畫面中央的紅色無線訊號圖示，會閃爍。出現時按「對戰」沒有用，開打也會整場失去控制。
OFFLINE_ICON = (300, 595, 420, 690)
MIN_OFFLINE = 0.6  # 斷線畫面多在 0.65 以上，正常畫面最高 0.21。
ACCOUNT_PATCH = (20, 255, 130, 288)
# 平均絕對差（0-255）。用絕對差而不是正規化相關，變暗的背景頁才不會被當成大廳。
MAX_DIFF = 18.0
MIN_NAME_MATCH = 0.9  # 同帳號 141 張最低 0.98，差一個字的名字約 0.7。
SEARCH = 4

TAPS = {
    "battle_button": (363, 985),
    "menu_button": (655, 135),
    "camp_item": (430, 418),
    "dialog_ok": (490, 740),
    "result_ok": (360, 1158),
    "battle_result_ok": (472, 1160),
    "chest": (360, 640),
    "trophy_road_ok": (360, 1232),
    "news_close": (645, 179),
}
# 寶箱要連點好幾下，畫面都算同一頁。
CHEST_RETRY_S = 2.0
CHEST_TAPS = 25


def floor_pattern(gray):
    """去掉底色與漸層，只留花紋。"""
    import cv2

    k = gray.astype(np.float32)
    k = k - cv2.GaussianBlur(k, (0, 0), 12)
    return np.clip(k / (np.median(np.abs(k)) * 3 + 1e-3), -1, 1)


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
        # 只留在本機的圖；沒有就無法確認帳號，一律當成不是。
        account = folder / "account.png"
        self.account = _load(account) if account.is_file() else None
        self.offline_icon = _load(folder / "offline_icon.png")[..., 0] > 127
        self.floor = [floor_pattern(_load(folder / f"chest_floor_{i}.png")[..., 0]) for i in range(len(CHEST_FLOOR))]

    def scores(self, image_rgb) -> dict[str, float]:
        return {
            page: max(self._patch(image_rgb, page, i, box) for i, box in enumerate(boxes))
            for page, boxes in PAGE_PATCHES.items()
        }

    def _patch(self, image_rgb, page: str, index: int, box) -> float:
        x0, y0, x1, y1 = box
        downs = [0] + [down for which, down in MOVED_DOWN.get(page, ()) if which == index]
        return min(patch_diff(image_rgb, self.templates[page][index], (x0, y0 + d, x1, y1 + d)) for d in downs)

    def page(self, image_rgb) -> str:
        page, diff = min(self.scores(image_rgb).items(), key=lambda item: item[1])
        if diff <= MAX_DIFF:
            if page in ("lobby", "trophy_road") and self.offline(image_rgb):
                return "offline"
            return "chest" if page in LIKE_CHEST else page
        return "chest" if self.floor_score(image_rgb) >= MIN_FLOOR else "unknown"

    def offline(self, image_rgb) -> bool:
        x0, y0, x1, y1 = OFFLINE_ICON
        red, green, blue = image_rgb[y0:y1, x0:x1].astype(np.int16)[self.offline_icon].T
        return bool(np.mean((red > 150) & (red - green > 50) & (red - blue > 50)) >= MIN_OFFLINE)

    def floor_score(self, image_rgb) -> float:
        import cv2

        scores = []
        for (x0, y0, x1, y1), known in zip(CHEST_FLOOR, self.floor):
            seen = floor_pattern(cv2.cvtColor(image_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY))
            scores.append(float((seen * known).sum() / np.sqrt((seen**2).sum() * (known**2).sum() + 1e-6)))
        return min(scores)

    def is_expected_account(self, image_rgb) -> bool:
        if self.account is None:
            return False
        import cv2

        # 買了皇室通行券，名字會在白、金、橘之間變色。這三種顏色的紅色幾乎一樣，所以只比紅色的筆畫。
        x0, y0, x1, y1 = ACCOUNT_PATCH
        seen = np.ascontiguousarray(image_rgb[y0 - SEARCH:y1 + SEARCH, x0 - SEARCH:x1 + SEARCH, 0])
        if seen.std() < 1:
            return False
        return float(cv2.matchTemplate(seen, self.account[..., 0].copy(), cv2.TM_CCOEFF_NORMED).max()) >= MIN_NAME_MATCH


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
        if self.mode not in ("battle", "camp", "friend"):
            raise ValueError(f"未知模式：{self.mode}")

    def reset(self) -> None:
        self._page, self._seen, self._tapped_at, self._taps = "", 0, None, 0
        self.stop_reason = None

    def target(self, page: str, *, ready: bool) -> str | None:
        """ready 表示出牌程式已就緒；還沒就緒只收掉結算頁，不開新局。"""
        after_match = {"result": "result_ok", "battle_result": "battle_result_ok", "chest": "chest",
                       "trophy_road": "trophy_road_ok", "news": "news_close"}
        if page in after_match:
            return after_match[page]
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
        # 友誼賽由人自己接受邀請、自己收結算頁，這裡一下都不點，也不催。
        if page == "battle" or self.mode == "friend":
            return None
        name = self.target(page, ready=ready)
        if name is None:
            wrong_page = page != "lobby"
            if wrong_page and now - self._since > self.unknown_timeout_s:
                self.stop_reason = f"停在無法處理的畫面（{page}）超過 {self.unknown_timeout_s:.0f} 秒"
            return None
        if self._seen < 2:
            return None
        if self._tapped_at is not None and now - self._tapped_at < (CHEST_RETRY_S if page == "chest" else self.retry_s):
            return None
        if self._taps >= (CHEST_TAPS if page == "chest" else self.max_retries):
            self.stop_reason = f"在 {page} 點了 {self._taps} 次都沒有換頁"
            return None
        self._tapped_at = now
        self._taps += 1
        return name
