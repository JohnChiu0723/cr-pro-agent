"""血條與色條的像素比例。作物已裁好，不負責找視窗。"""

from __future__ import annotations


def rgb_to_hsv(red: int, green: int, blue: int) -> tuple[float, float, float]:
    r = red / 255.0
    g = green / 255.0
    b = blue / 255.0
    peak = max(r, g, b)
    floor = min(r, g, b)
    delta = peak - floor
    value = peak
    saturation = 0.0 if peak == 0 else delta / peak
    if delta == 0:
        hue = 0.0
    elif peak == r:
        hue = (60.0 * ((g - b) / delta) + 360.0) % 360.0
    elif peak == g:
        hue = (60.0 * ((b - r) / delta) + 120.0) % 360.0
    else:
        hue = (60.0 * ((r - g) / delta) + 240.0) % 360.0
    return hue, saturation, value


def as_rgb_array(image):
    """把清單或陣列收成 HWC。空圖回 None。"""
    import numpy as np

    if image is None:
        return None
    if isinstance(image, np.ndarray):
        array = image
    else:
        array = np.asarray(image)
        if array.dtype == object:
            array = np.stack([np.asarray(row) for row in image], axis=0)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] < 3:
        return None
    return array[:, :, :3]


def hsv_channels(rgb):
    """整張圖的色相、飽和度、明度。公式與 rgb_to_hsv 相同，浮點像素先截成整數。"""
    import numpy as np

    if np.issubdtype(rgb.dtype, np.floating):
        values = np.trunc(rgb)
    else:
        values = rgb
    values = values.astype(np.float64, copy=False)
    red = values[:, :, 0] / 255.0
    green = values[:, :, 1] / 255.0
    blue = values[:, :, 2] / 255.0
    peak = np.maximum(np.maximum(red, green), blue)
    floor = np.minimum(np.minimum(red, green), blue)
    delta = peak - floor
    saturation = np.zeros_like(peak)
    np.divide(delta, peak, out=saturation, where=peak != 0)
    hue = np.zeros_like(peak)
    nonzero = delta != 0
    red_peak = nonzero & (peak == red)
    green_peak = nonzero & ~red_peak & (peak == green)
    blue_peak = nonzero & ~red_peak & ~green_peak
    hue[red_peak] = (60.0 * ((green[red_peak] - blue[red_peak]) / delta[red_peak]) + 360.0) % 360.0
    hue[green_peak] = (60.0 * ((blue[green_peak] - red[green_peak]) / delta[green_peak]) + 120.0) % 360.0
    hue[blue_peak] = (60.0 * ((red[blue_peak] - green[blue_peak]) / delta[blue_peak]) + 240.0) % 360.0
    return hue, saturation, peak


def is_saturated(red: int, green: int, blue: int, *, min_s: float = 0.35, min_v: float = 0.35) -> bool:
    _, saturation, value = rgb_to_hsv(red, green, blue)
    return saturation >= min_s and value >= min_v


def is_elixir_pink(red: int, green: int, blue: int) -> bool:
    hue, saturation, value = rgb_to_hsv(red, green, blue)
    if saturation < 0.35 or value < 0.35:
        return False
    return hue >= 280.0 or hue <= 20.0


def crop(image, roi: tuple[float, float, float, float]):
    left, top, right, bottom = (int(v) for v in roi)
    return [row[left:right] for row in image[top:bottom]]


def column_flags(image, predicate, *, min_fraction: float = 0.5) -> list[bool]:
    if image is None or len(image) == 0 or len(image[0]) == 0:
        return []
    if predicate is is_elixir_pink:
        rgb = as_rgb_array(image)
        if rgb is not None:
            hue, saturation, value = hsv_channels(rgb)
            mask = (saturation >= 0.35) & (value >= 0.35) & ((hue >= 280.0) | (hue <= 20.0))
            hits = mask.sum(axis=0)
            return [bool(flag) for flag in (hits / rgb.shape[0] >= min_fraction)]
    height = len(image)
    width = len(image[0])
    flags: list[bool] = []
    for x in range(width):
        hits = 0
        for y in range(height):
            pixel = image[y][x]
            if predicate(int(pixel[0]), int(pixel[1]), int(pixel[2])):
                hits += 1
        flags.append(hits / height >= min_fraction)
    return flags


def fill_ratio(flags: list[bool], *, max_gap: int = 2) -> float | None:
    """左對齊色條的填充比例。中間最多跳過 max_gap 個空欄，避開數字挖空。"""
    if not flags or not any(flags):
        return None
    seen = False
    gap = 0
    end = 0
    for index, flag in enumerate(flags):
        if flag:
            seen = True
            end = index
            gap = 0
        elif seen:
            gap += 1
            if gap > max_gap:
                break
    if not seen:
        return None
    return (end + 1) / len(flags)


def is_hp_fill(red: int, green: int, blue: int) -> bool:
    """只有藍（我方）或紅（敵方）的血條填充算數，金色徽章不算。"""
    hue, saturation, value = rgb_to_hsv(red, green, blue)
    if saturation < 0.42 or value < 0.32:
        return False
    return (190.0 <= hue <= 250.0) or hue <= 18.0 or hue >= 330.0


def is_hp_trough(red: int, green: int, blue: int) -> bool:
    """血條沒填到的深色槽。"""
    _hue, saturation, value = rgb_to_hsv(red, green, blue)
    return value < 0.34 and saturation < 0.72


def hp_ratio(image, *, min_coverage: float = 0.34) -> float | None:
    """血條 0..1。沒有足夠的藍/紅填充或深色槽時回傳 None。"""
    rgb = as_rgb_array(image)
    if rgb is None:
        return None
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if width < 6 or height < 2:
        return None
    hue, saturation, value = hsv_channels(rgb)
    colored = (saturation >= 0.42) & (value >= 0.32)
    fill = colored & (((hue >= 190.0) & (hue <= 250.0)) | (hue <= 18.0) | (hue >= 330.0))
    trough = ~fill & (value < 0.34) & (saturation < 0.72)
    fill_count = fill.sum(axis=0)
    trough_count = trough.sum(axis=0)
    fill_cols = fill_count / height >= 0.4
    trough_cols = trough_count / height >= 0.4
    total = width * height
    coverage = float(fill_count.sum() + trough_count.sum()) / total
    bar_columns = int((fill_cols | trough_cols).sum())
    if coverage < min_coverage or bar_columns / width < 0.5:
        return None
    if not bool(fill_cols.any()):
        return None
    # 數字會在血條中間挖空，缺口比聖水條寬，所以允許較大的橋接。
    ratio = fill_ratio([bool(flag) for flag in fill_cols], max_gap=max(3, width // 5))
    return ratio


def ratio_above_bbox(
    image,
    bbox: tuple[float, float, float, float],
    *,
    band: int = 8,
) -> float | None:
    """bbox 是歸一化的 (x, y, w, h)，血條取框頂上方一條。"""
    height = len(image)
    width = len(image[0]) if height else 0
    if width == 0 or height == 0:
        return None
    x, y, w, h = bbox
    left = max(0, int(x * width))
    right = min(width, int((x + w) * width))
    top = int(y * height)
    bar_top = max(0, top - band)
    bar_bottom = max(bar_top + 1, top)
    if right - left < 2:
        return None
    strip = [row[left:right] for row in image[bar_top:bar_bottom]]
    return hp_ratio(strip)


# 11 等公主塔與國王塔的滿血。其他等級沿用卡牌的 1.1 倍。
TOWER_HP_LEVEL_11 = {
    "princess": 3052,
    "king": 4824,
}


def tower_base_hp(tower_type: str) -> int:
    name = str(tower_type).lower()
    if "king" in name:
        return TOWER_HP_LEVEL_11["king"]
    return TOWER_HP_LEVEL_11["princess"]


def estimate_tower_abs_hp(hp_ratio: float, tower_type: str, tower_level: int = 11) -> int:
    """血條比例換成絕對血量。round(base * 1.1^(等級-11) * 比例)。"""
    base = tower_base_hp(tower_type)
    scaled = base * (1.1 ** (int(tower_level) - 11)) * float(hp_ratio)
    return int(round(scaled))


def default_hp_digit_folder():
    """assets/hp_digits。從這個檔案往上是 perception、cr_agent、src、專案根。"""
    from pathlib import Path

    return Path(__file__).resolve().parents[3] / "assets" / "hp_digits"


def digit_band_roi(roi: tuple[float, float, float, float], *, band: int = 19, pad_left: int = 3):
    """血條正上方那條數字。不把血條和塔身算進去。"""
    left, top, right, _bottom = (int(v) for v in roi)
    return (max(0, left - pad_left), max(0, top - band), right, max(0, top))


def _digit_key(stem: str) -> str | None:
    head = stem.split("_", 1)[0]
    if len(head) == 1 and head.isdigit():
        return head
    return None


def _cream_digit_mask(rgb):
    """乳白數字。紅血條飽和、藍通道低，不會進來。"""
    import numpy as np

    values = rgb.astype(np.int16)
    red = values[:, :, 0]
    green = values[:, :, 1]
    blue = values[:, :, 2]
    return ((red > 180) & (green > 160) & (blue > 140) & (red + green + blue > 520)).astype(np.uint8)


class DigitTemplateReader:
    """血條上方的數字模板。沒有對上的 0-9 時回傳 None，呼叫端改用比例換算。"""

    MIN_SCORE = 0.50

    def __init__(self, folder: str | None = None) -> None:
        from pathlib import Path

        self.templates: dict[str, list] = {}
        if folder is None:
            default = default_hp_digit_folder()
            self.folder = default if default.is_dir() else None
        else:
            self.folder = Path(folder)
        if self.folder is not None:
            self._load()

    def _load(self) -> None:
        if self.folder is None or not self.folder.is_dir():
            return
        try:
            import cv2
        except ImportError:
            return
        grouped: dict[str, list] = {}
        for path in sorted(self.folder.glob("*.png")):
            key = _digit_key(path.stem)
            if key is None:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None or image.size == 0:
                continue
            grouped.setdefault(key, []).append(image)
        self.templates = grouped

    def _glyphs(self, rgb):
        import cv2
        import numpy as np

        mask = _cream_digit_mask(rgb)
        count, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index])
            if height < 8 or width < 3 or area < 20:
                continue
            glyph = (labels[y : y + height, x : x + width] == index).astype(np.uint8) * 255
            found.append((x, glyph))
        found.sort(key=lambda item: item[0])
        return [glyph for _x, glyph in found]

    def _score(self, glyph, template) -> float:
        import cv2
        import numpy as np

        height, width = template.shape[:2]
        if height < 2 or width < 2:
            return 0.0
        resized = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_AREA)
        left = (resized > 127).astype(np.float32)
        right = (template > 127).astype(np.float32)
        left = left - float(left.mean())
        right = right - float(right.mean())
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom < 1e-6:
            return 0.0
        return float((left * right).sum() / denom)

    def read(self, image) -> int | None:
        if not self.templates or image is None:
            return None
        rgb = as_rgb_array(image)
        if rgb is None:
            return None
        import numpy as np

        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        if width < 8 or height < 8:
            return None
        glyphs = self._glyphs(rgb)
        if not 3 <= len(glyphs) <= 5:
            return None
        digits: list[str] = []
        for glyph in glyphs:
            best_digit = None
            best_score = self.MIN_SCORE
            for digit, templates in self.templates.items():
                score = max(self._score(glyph, template) for template in templates)
                if score > best_score:
                    best_score = score
                    best_digit = digit
            if best_digit is None:
                return None
            digits.append(best_digit)
        return int("".join(digits))
