"""手牌、下一張與己方聖水。卡名交給可替換的分類器，色條與飽和度在這裡算。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from cr_agent.estimator.card_cycle import EvolutionCounter
from cr_agent.perception.hp_reader import as_rgb_array, column_flags, crop, fill_ratio, hsv_channels, is_elixir_pink, rgb_to_hsv
from cr_agent.state.schemas import CardSlot
from cr_agent.state.tables import Catalog, resolve_card_name


class CardClassifier:
    def identify(self, image) -> str | None:
        return None


class FixedClassifier(CardClassifier):
    """測試與錄影回放用：每次 identify 依序吐出預先給定的卡名。"""

    def __init__(self, names: list[str | None]) -> None:
        self._names = list(names)

    def identify(self, image) -> str | None:
        if not self._names:
            return None
        return self._names.pop(0)


def mean_saturation(image) -> float:
    rgb = as_rgb_array(image)
    if rgb is None:
        return 0.0
    _hue, saturation, _value = hsv_channels(rgb)
    if saturation.size == 0:
        return 0.0
    return float(saturation.mean())


def is_ready(image, *, threshold: float = 0.25) -> bool:
    """可出牌要看得到卡面。冷卻灰遮罩加中央亮色倒數，或空槽、結算草地，都不是。

    threshold 是灰遮罩的飽和度上限。整槽平均飽和度不再拿來決定。
    """

    rgb = as_rgb_array(image)
    if rgb is None or int(rgb.shape[0]) < 2 or int(rgb.shape[1]) < 2:
        return False
    import numpy as np

    hue, saturation, value = hsv_channels(rgb)
    gray_limit = max(0.05, float(threshold))
    gray = (saturation < gray_limit) & (value > 0.12) & (value < 0.82)
    # 灰掉的牌整張褪成灰階（實機 96% 以上像素無彩度）。骷髏兵這種本來就灰白的卡面，亮著時只有兩成。
    faded = float((saturation < 0.08).mean()) >= 0.5
    if faded and float(gray.mean()) >= 0.55:
        return False
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    y1, y2 = int(height * 0.20), max(int(height * 0.20) + 1, int(height * 0.82))
    x1, x2 = int(width * 0.16), max(int(width * 0.16) + 1, int(width * 0.84))
    clock = (saturation < gray_limit) & (value > 0.68)
    if faded and float(gray.mean()) >= 0.40 and float(clock[y1:y2, x1:x2].mean()) >= 0.12:
        return False
    green = (hue >= 75.0) & (hue <= 165.0) & (saturation >= 0.25) & (value >= 0.20)
    if float(green.mean()) >= 0.40:
        return False
    blue = (hue >= 185.0) & (hue <= 255.0) & (saturation >= 0.35) & (value >= 0.25)
    pink = ((hue <= 18.0) | (hue >= 325.0)) & (saturation >= 0.35) & (value >= 0.35)
    gem = pink[int(height * 0.70) :, int(width * 0.22) : int(width * 0.78)]
    colored = saturation >= 0.28
    peak = 0.0
    if bool(colored.any()):
        bins = np.bincount(
            np.minimum(8, (((hue[colored] + 20.0) % 360.0) / 40.0).astype(np.int32)),
            minlength=9,
        ).astype(np.float64)
        peak = float(bins.max() / colored.sum())
    gem_fraction = float(gem.mean()) if gem.size else 0.0
    if float(blue.mean()) >= 0.80 and peak >= 0.90 and gem_fraction < 0.05:
        return False
    return True


# 720×1280 對戰畫面底部的聖水條與左側聖水滴圖示。
ELIXIR_BAR_ROI = (160, 1252, 719, 1262)
ELIXIR_ICON_ROI = (145, 1232, 178, 1270)
# 對戰中，手牌區最左邊這一條一定是藍色面板。1,679 張實戰畫面全是整條藍色；開寶箱的彩光會湊出
# 聖水滴和聖水條的顏色，這裡卻是紫色。
PANEL_EDGE_ROI = (4, 1180, 26, 1262)
PANEL_EDGE_MIN = 0.5
# 對戰中這裡是藍色手牌托盤。三冠結算會把托盤換成草地。
HAND_TRAY_ROI = (150, 1060, 700, 1200)
# 結算中央那排皇冠，以及右側皇冠計分。
CROWN_ROW_ROI = (220, 340, 500, 470)
CROWN_SCORE_ROI = (630, 320, 715, 520)
# 托盤藍像素低於這個值，才有可能是結算。對戰中的托盤遠高於此。
SETTLEMENT_TRAY_BLUE_MAX = 4000
SETTLEMENT_CROWN_ROW_MIN = 1200
SETTLEMENT_CROWN_SCORE_MIN = 700

# 完整結算（數皇冠）：上/下色帶與上/下皇冠列 ROI（720×1280）。
# 色帶只用來辨認「完整結算版面」與「哪列是紅(敵)/藍(我)」，不單獨決定勝負。
SETTLE_TOP_ROI = (40, 320, 680, 420)
SETTLE_BOTTOM_ROI = (40, 640, 680, 800)
CROWN_TOP_ROI = (60, 150, 680, 330)
CROWN_BOTTOM_ROI = (60, 550, 680, 700)
# 色帶主色覆蓋比例下限、帶內對色比例上限（以該帶面積為分母）。
BAND_MAIN_MIN = 0.55
BAND_OTHER_MAX = 0.10
# 皇冠模板比對門檻（TM_CCOEFF_NORMED）。
CROWN_SCORE_MIN = 0.80
# 皇冠列左錨定三槽（皇冠模板左上 x≈148/313/478，間距 165，槽界取相鄰中點）。
SLOT_X = ((60, 230), (230, 395), (395, 680))
# 指定開發圖的真空墊最低 0.895，遮擋最高 0.525（TM_CCOEFF_NORMED）。
EMPTY_PAD_SCORE_MIN = 0.75


def is_elixir_track(red: int, green: int, blue: int) -> bool:
    """聖水條還沒灌到的藍色槽。"""
    hue, saturation, value = rgb_to_hsv(red, green, blue)
    return saturation >= 0.45 and value >= 0.25 and 190.0 <= hue <= 250.0


def _fraction(image, predicate) -> float:
    rgb = as_rgb_array(image)
    if rgb is None:
        return 0.0
    hue, saturation, value = hsv_channels(rgb)
    if predicate is _slot_pixel:
        mask = _slot_mask(hue, saturation, value)
    elif predicate is is_elixir_pink:
        mask = (saturation >= 0.35) & (value >= 0.35) & ((hue >= 280.0) | (hue <= 20.0))
    else:
        hits = 0
        total = 0
        for row in image:
            for pixel in row:
                total += 1
                if predicate(int(pixel[0]), int(pixel[1]), int(pixel[2])):
                    hits += 1
        return hits / total if total else 0.0
    if mask.size == 0:
        return 0.0
    return float(mask.mean())


def _slot_mask(hue, saturation, value):
    pink = (saturation >= 0.35) & (value >= 0.35) & ((hue >= 280.0) | (hue <= 20.0))
    track = (saturation >= 0.45) & (value >= 0.25) & (hue >= 190.0) & (hue <= 250.0)
    glare = (value * 255.0) > 200.0
    return pink | track | glare


def is_elixir_glare(red: int, green: int, blue: int) -> bool:
    """滿 10 費發光、剛扣費閃白。V 用 0–255，超過 200 仍算在聖水槽上。"""
    _hue, _saturation, value = rgb_to_hsv(red, green, blue)
    return value * 255.0 > 200.0


def _slot_pixel(red: int, green: int, blue: int) -> bool:
    return is_elixir_pink(red, green, blue) or is_elixir_track(red, green, blue) or is_elixir_glare(red, green, blue)


def _frame_image(frame_720x1280):
    image = getattr(frame_720x1280, "image", frame_720x1280)
    if image is None:
        return None
    try:
        height = len(image)
        width = len(image[0]) if height else 0
    except TypeError:
        return None
    if height < 1280 or width < 720:
        return None
    return image


def _hue_count(image, predicate) -> int:
    rgb = as_rgb_array(image)
    if rgb is None:
        return 0
    hue, saturation, value = hsv_channels(rgb)
    if hue.size == 0:
        return 0
    return int(predicate(hue, saturation, value).sum())


def _tray_blue(hue, saturation, value):
    return (hue >= 180.0) & (hue <= 260.0) & (saturation >= 0.27) & (value >= 0.16)


def _crown_pink(hue, saturation, value):
    return ((hue <= 20.0) | (hue >= 330.0)) & (saturation >= 0.31) & (value >= 0.31)


def _load_settlement_template_gray(filename: str):
    """從資產目錄讀取灰階模板，找不到或無法解碼就回 None。"""
    import cv2

    path = Path(__file__).resolve().parents[3] / "assets" / filename
    try:
        if not path.is_file():
            return None
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    except (OSError, cv2.error):
        return None
    return gray


@lru_cache(maxsize=1)
def _crown_template_gray():
    gray = _load_settlement_template_gray("crown_template.png")
    return gray if gray is not None and gray.min() != gray.max() else None


@lru_cache(maxsize=1)
def _empty_pad_templates_gray():
    import numpy as np

    # 開發圖 after_fail.png 的空墊中央交叉縫：左 (148,638)、中 (314,628)、
    # 右 (481,638) 各取 69×32，原尺寸橫排。
    atlas = _load_settlement_template_gray("empty_pad_template.png")
    if atlas is None or atlas.shape != (32, 69 * len(SLOT_X)):
        return None
    pads = np.hsplit(atlas, len(SLOT_X))
    return pads if all(pad.min() != pad.max() for pad in pads) else None


def _band_colour(image, roi) -> str | None:
    """這條色帶是 'red'、'blue'，還是都不是。"""
    rgb = as_rgb_array(crop(image, roi))
    if rgb is None:
        return None
    channels = hsv_channels(rgb)
    area = (roi[2] - roi[0]) * (roi[3] - roi[1])
    warm, blue = _crown_pink(*channels).sum() / area, _tray_blue(*channels).sum() / area
    if warm >= BAND_MAIN_MIN and blue <= BAND_OTHER_MAX:
        return "red"
    return "blue" if blue >= BAND_MAIN_MIN and warm <= BAND_OTHER_MAX else None


def settlement_orientation(frame_720x1280) -> str | None:
    """完整結算版面與隊伍方向。

    回傳 'top_red'（上列紅=敵、下列藍=我）、'top_blue'（鏡像），或 None（非完整結算）。
    """
    image = _frame_image(frame_720x1280)
    if image is None:
        return None
    top = _band_colour(image, SETTLE_TOP_ROI)
    # 對戰中每一幀都會走到這裡，上面那條不像就不用再看下面。
    if top is None or _band_colour(image, SETTLE_BOTTOM_ROI) != {"red": "blue", "blue": "red"}[top]:
        return None
    return f"top_{top}"


def is_full_settlement(frame_720x1280) -> bool:
    return settlement_orientation(frame_720x1280) is not None


def _slot_template_score(gray, tmpl) -> float:
    """回傳槽內最高模板分數；放不下模板時不匹配。"""
    import cv2

    if gray.shape[0] < tmpl.shape[0] or gray.shape[1] < tmpl.shape[1]:
        return -1.0
    return float(cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED).max())


def classify_slots(image, roi) -> list[str] | None:
    """把皇冠列的三個槽各歸為 'crown' / 'unclear' / 'empty'。

    正面辨識到皇冠才算 crown、正面辨識到空墊才算 empty、其餘 unclear。
    模板資產載入失敗時回 None（整列都無法確認，不視為空）。
    """
    import cv2

    crown_template = _crown_template_gray()
    pads = _empty_pad_templates_gray()
    if crown_template is None or pads is None:
        return None
    left, top, right, bottom = roi
    states = []
    for (x0, x1), pad_template in zip(SLOT_X, pads, strict=True):
        slot_roi = (max(left, x0), top, min(right, x1), bottom)
        rgb = as_rgb_array(crop(image, slot_roi))
        if rgb is None:
            states.append("unclear")
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if _slot_template_score(gray, crown_template) >= CROWN_SCORE_MIN:
            states.append("crown")
        elif _slot_template_score(gray, pad_template) >= EMPTY_PAD_SCORE_MIN:
            states.append("empty")
        else:
            states.append("unclear")
    return states


def settle_outcome(frame_720x1280) -> str | None:
    """完整結算下的勝負：紅列皇冠數 vs 藍列皇冠數。

    任一槽 'unclear'、模板資產載入失敗、非完整結算、或兩列皇冠數相等，都回 None。
    """
    image = _frame_image(frame_720x1280)
    if image is None:
        return None
    orient = settlement_orientation(frame_720x1280)
    if orient is None:
        return None
    top_states = classify_slots(image, CROWN_TOP_ROI)
    bottom_states = classify_slots(image, CROWN_BOTTOM_ROI)
    if top_states is None or bottom_states is None:
        return None
    if "unclear" in top_states or "unclear" in bottom_states:
        return None
    top_count = sum(1 for s in top_states if s == "crown")
    bottom_count = sum(1 for s in bottom_states if s == "crown")
    if orient == "top_red":
        red, blue = top_count, bottom_count
    else:
        blue, red = top_count, bottom_count
    if red == blue:
        return None  # 無皇冠(0==0)、平手 → 未知
    return "defeat" if red > blue else "victory"


def is_settlement_screen(frame_720x1280) -> bool:
    """三冠結算。手牌托盤消失，場中或右側出現一排皇冠。

    結算當下聖水條有時還在，不能只靠聖水條。獎盃增減與返回鈕出現時，托盤同樣已經沒了。
    """

    image = _frame_image(frame_720x1280)
    if image is None:
        return False
    tray = _hue_count(crop(image, HAND_TRAY_ROI), _tray_blue)
    if tray >= SETTLEMENT_TRAY_BLUE_MAX:
        return False
    crowns = _hue_count(crop(image, CROWN_ROW_ROI), _crown_pink)
    score = _hue_count(crop(image, CROWN_SCORE_ROI), _crown_pink)
    return crowns >= SETTLEMENT_CROWN_ROW_MIN or score >= SETTLEMENT_CROWN_SCORE_MIN


def _elixir_drop_pixel(red: int, green: int, blue: int) -> bool:
    """聖水滴是洋紅色，藍一定比綠高。「搜尋對手」頁的磚紅底色也過得了 is_elixir_pink，藍卻比綠低。"""
    return is_elixir_pink(red, green, blue) and blue > green


def _on_panel(image) -> bool:
    import numpy as np

    rgb = as_rgb_array(crop(image, PANEL_EDGE_ROI))
    if rgb is None or rgb.size == 0:
        return False
    red, green, blue = np.moveaxis(rgb[:, :, :3].astype(np.int16), -1, 0)
    # 紫色的紅比綠多，面板的藍相反。
    panel = (blue > 90) & (blue > red + 50) & (blue > green + 15) & (green > red - 5)
    return float(panel.mean()) >= PANEL_EDGE_MIN


def detect_screen_state(frame_720x1280, settlement: bool | None = None) -> str:
    """底部同時有聖水滴圖示、聖水條槽和藍色面板，才是實際對戰。否則是結算、寶箱或大廳。

    槽的比例含洋紅、還沒灌到的深藍，以及槽內 V > 200 的高亮度白光。
    三冠、獎盃結算即使聖水條還在，也算 non_battle。
    勝負只來自完整結算（色帶俱在）＋皇冠數不等；大廳/VS/皇冠動畫/平手/遮擋一律不猜。
    settlement 是同一張畫面的 is_settlement_screen，已經算過就傳進來。
    """
    image = _frame_image(frame_720x1280)
    if image is None:
        return "non_battle"
    if is_full_settlement(image):
        outcome = settle_outcome(image)
        if outcome in ("victory", "defeat"):
            return outcome
        return "non_battle"  # 完整結算但皇冠數不清/平手 → 保留未知
    if is_settlement_screen(image) if settlement is None else settlement:
        return "non_battle"  # 結算/獎盃/動畫（非完整結算）→ 停手，不猜勝負
    bar = _fraction(crop(image, ELIXIR_BAR_ROI), _slot_pixel)
    icon = _fraction(crop(image, ELIXIR_ICON_ROI), _elixir_drop_pixel)
    battle = bar >= 0.72 and icon >= 0.28 and _on_panel(image)
    return "battle" if battle else "non_battle"


def elixir_from_image(image) -> float | None:
    """聖水條 0..10。粉紅色是整滴，後面那段淺藍色是還沒滿的那一滴。"""
    # 裁圖下半會碰到「最多：10」的粉紅色字，低於 2 滴時會被當成聖水，只看上面四成。
    image = None if image is None else image[:max(1, round(len(image) * 0.4))]
    pink = column_flags(image, is_elixir_pink)
    # 白色的聖水數字蓋在第一滴上，斷口很寬。第一滴的右端是粉紅色，就代表整滴都是。
    first = len(pink) // 10
    if first >= 10 and all(pink[first - 10:first - 2]):
        pink[:first] = [True] * first
    # 選中手牌時，聖水條上會畫一個白框標出那張卡的費用；框線約 4 欄，要跨過去，否則讀到的是費用。
    whole = fill_ratio(pink, max_gap=6)
    # 滿格時中間會蓋上「聖水已滿」四個字，斷口很寬；最右邊也是粉紅色就是滿的。
    if first >= 10 and sum(pink[-first // 2:]) >= first // 4:
        whole = 1.0
    part = _partial_elixir(image, whole or 0.0)
    if whole is None and not part:
        return None
    # 量化到 0.1 費。色條本身是連續的，四捨五入只發生在最後。
    return round(((whole or 0.0) + part) * 10.0 * 10.0) / 10.0


def _partial_elixir(image, whole: float) -> float:
    """粉紅色後面緊接著的淺藍色有多長，以整條為 1。最多一滴。"""
    import numpy as np

    rgb = as_rgb_array(image)
    if rgb is None or rgb.shape[1] < 100:
        return 0.0
    # 淺藍約 (56, 70, 150)，快滿時會亮到 (150, 160, 255)；空的深藍約 (4, 50, 118)。
    red, green, blue = np.median(rgb[:, :, :3].astype(np.int16), axis=0).T
    light = (red >= 28) & (red < 180) & (green < 180) & (blue >= 128) & (blue - red >= 50)
    width = light.size
    start = int(round(whole * width))
    if start < width // 20:
        # 不到 1 滴：左邊是聖水滴的邊緣，不是聖水；數字 0 也蓋在這一段上。
        first = np.flatnonzero(light[: width // 10 + 2])
        return 0.0 if not first.size else min(0.1, (int(first[-1]) + 1) / width) - whole
    end, gap = start, 0
    for index in range(start, min(width, start + width // 10 + 2)):
        if light[index]:
            end, gap = index + 1, 0
        else:
            gap += 1
            if gap > 6:
                break
    return min(0.1, (end - start) / width)


def default_card_cnn_path() -> Path:
    return Path(__file__).resolve().parents[3] / "models" / "card_cnn.pt"


def build_card_classifier(
    folder: str | Path = "assets/cards",
    *,
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> CardClassifier:
    """有 card_cnn.pt 就用手牌 CNN，否則退回模板比對。"""

    weights = Path(model_path) if model_path is not None else default_card_cnn_path()
    meta = Path(meta_path) if meta_path is not None else weights.with_name("card_cnn_meta.json")
    if weights.is_file() and meta.is_file():
        try:
            from cr_agent.perception.card_cnn import CardSlotCNNClassifier

            return CardSlotCNNClassifier(weights, meta)
        except (OSError, RuntimeError, ValueError, ImportError, TypeError):
            pass
    return TemplateCardClassifier(folder)


# 只用 probe_02 訂定：空槽與轉場最高 0.49，冷卻中的灰階卡多在 0.5 以上。
LIVE_CARD_SCORE_MIN = 0.55
# 聖水不夠的牌被遮罩切成一亮一暗，直接比亮度會讀不到。去掉大片明暗、只比紋路就不受影響。
# 17 場、2,121 張灰色的牌：認對的最高分中位 0.8、領先第二名 0.6；兩張牌疊在一起的多在 0.3 以下。
RELIEF_SCORE_MIN, RELIEF_LEAD_MIN = 0.45, 0.25
# 進化卡面和普通卡面的分數差。20 場 890 張加農砲（亮的和灰的）差距最小 0.55。
EVO_LEAD_MIN = 0.2


class LiveCardClassifier(CardClassifier):
    """用實機手牌截圖比對指定牌組；沒有把握就交給 fallback。

    assets/live_cards/<卡名>.png 是同一手牌 ROI 的實機裁片。只比對牌組內的卡。
    """

    SIZE = (54, 60)

    def __init__(self, deck, fallback: CardClassifier, folder: str | Path | None = None) -> None:
        import cv2

        root = Path(folder) if folder is not None else Path(__file__).resolve().parents[3] / "assets" / "live_cards"
        self.fallback = fallback
        # 一張牌可以有好幾種卡面：<卡名>__evo.png 是進化版，<卡名>__hero.png 是英雄版。
        self.templates: dict[str, list] = {}
        self.evolved_looks: dict[str, tuple] = {}  # 有進化卡面的牌：進化的模板、其他模板
        for name in deck:
            for path in (root / f"{name}.png", *sorted(root.glob(f"{name}__*.png"))):
                bgr = cv2.imread(str(path)) if path.is_file() else None
                if bgr is not None:
                    look = self.template(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    self.templates.setdefault(name, []).append(look)
                    kind = 0 if path.stem.endswith("__evo") else 1
                    self.evolved_looks.setdefault(name, ([], []))[kind].append(look)

    @classmethod
    def template(cls, rgb):
        import cv2

        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cls.SIZE, interpolation=cv2.INTER_AREA)
        return gray[6:54, 5:49]

    def shows_evolution(self, image, name: str) -> bool | None:
        """手上這張牌的卡面是不是進化版。沒有兩種卡面可比或分不出來就回 None。"""
        import cv2

        evolved, others = self.evolved_looks.get(name, ((), ()))
        rgb = as_rgb_array(image)
        if not evolved or not others or rgb is None or rgb.shape[0] < 8 or rgb.shape[1] < 8:
            return None
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.SIZE, interpolation=cv2.INTER_AREA)
        one, two = (max(float(cv2.matchTemplate(gray, look, cv2.TM_CCOEFF_NORMED).max()) for look in looks)
                    for looks in (evolved, others))
        return None if abs(one - two) < EVO_LEAD_MIN else one > two

    def scores(self, image) -> dict[str, float]:
        import cv2

        rgb = as_rgb_array(image)
        if rgb is None or rgb.shape[0] < 8 or rgb.shape[1] < 8:
            return {}
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.SIZE, interpolation=cv2.INTER_AREA)
        return {
            name: max(float(cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED).max()) for tmpl in looks)
            for name, looks in self.templates.items()
        }

    def identify(self, image) -> str | None:
        scores = self.scores(image)
        if scores:
            name = max(scores, key=scores.get)
            if scores[name] >= LIVE_CARD_SCORE_MIN:
                return name
        if len(self.templates) == 8:
            return self._by_relief(image)  # 整副牌都有模板仍對不上：空槽、轉場或倒數遮住，不猜牌組外的卡。
        return self.fallback.identify(image)

    def _by_relief(self, image) -> str | None:
        import cv2

        rgb = as_rgb_array(image)
        if rgb is None or rgb.shape[0] < 8 or rgb.shape[1] < 8:
            return None
        view = _relief(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.SIZE, interpolation=cv2.INTER_AREA))
        ranked = sorted(
            ((max(float(cv2.matchTemplate(view, _relief(tmpl), cv2.TM_CCOEFF_NORMED).max()) for tmpl in looks), name)
             for name, looks in self.templates.items()), reverse=True,
        )
        if ranked[0][0] >= RELIEF_SCORE_MIN and ranked[0][0] - ranked[1][0] >= RELIEF_LEAD_MIN:
            return ranked[0][1]
        return None


def _relief(gray):
    """每一小塊都減掉平均、除以對比，只留下紋路。"""
    import cv2
    import numpy as np

    values = np.asarray(gray, np.float32)
    detail = values - cv2.GaussianBlur(values, (0, 0), 2.5)
    return detail / (np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 2.5)) + 4.0)


class HudReader:
    def __init__(
        self,
        catalog: Catalog | None = None,
        classifier: CardClassifier | None = None,
        evo_cycles: dict[str, int] | None = None,
        *,
        ready_saturation: float = 0.25,
    ) -> None:
        self.catalog = catalog
        self.classifier = classifier or CardClassifier()
        # 只有真的放進覺醒格的卡才會充能。卡表的 evo_map 是「有覺醒版的卡」，不能當成已裝備；
        # 沒指定就當作沒裝備，避免把普通手牌標成覺醒送進模型。
        self.evolution = EvolutionCounter(evo_cycles)
        self.ready_saturation = ready_saturation

    def read_elixir(self, image, roi: tuple[float, float, float, float]) -> float | None:
        return elixir_from_image(crop(image, roi))

    def note_play(self, card: str, deployed_evolved: bool | None = None) -> None:
        self.evolution.observe_play(card, deployed_evolved)

    def read_slot(self, image, index: int) -> CardSlot:
        name = self.classifier.identify(image)
        ready = is_ready(image, threshold=self.ready_saturation)
        cost = 0
        required = None
        charges = 0
        evo_ready = False
        if name and self.catalog is not None:
            stats = self.catalog.get(name)
            if stats is not None:
                cost = stats.cost
        if name:
            required = self.evolution.cycles.get(name)
            charges = self.evolution.charges.get(name, 0)
            if required is not None:
                # 卡面看得出來就以卡面為準：場上認不出進化型時，只數出牌次數會一直以為充好了。
                seen = getattr(self.classifier, "shows_evolution", lambda *_: None)(image, name)
                if seen is not None and seen != (charges >= required):
                    charges = self.evolution.charges[name] = required if seen else 0
                evo_ready = charges >= required
        if name in (None, "unknown", "empty"):
            name = None
        return CardSlot(
            index=index,
            name=name,
            cost=cost,
            ready=ready,
            evolution_ready=evo_ready,
            evolution_charges=charges,
            evolution_required=required,
        )


class TemplateCardClassifier(CardClassifier):
    """用 assets/cards 的圖示比對手牌。沒有模板時不當成錯誤，識別結果是 None。"""

    def __init__(
        self,
        folder: str | Path = "assets/cards",
        *,
        threshold: float = 0.72,
        fallback: CardClassifier | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.threshold = threshold
        self.fallback = fallback
        self.templates: dict[str, object] = {}
        self._prepared = None
        self._load()

    def _load(self) -> None:
        if not self.folder.is_dir():
            return
        try:
            import cv2
        except ImportError:
            return
        for path in sorted(self.folder.glob("*.png")):
            if path.stem.startswith("unlabeled_"):
                continue
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            self.templates[path.stem] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._prepare()

    def _prepare(self) -> None:
        """模板特徵只算一次。每幀再對 123 張重算，會把迴圈拖到一秒以上。"""
        names = []
        grays = []
        edges = []
        hues = []
        sats = []
        for name, template in self.templates.items():
            gray, edge, hue, sat = _features(template)
            names.append(name)
            grays.append(gray)
            edges.append(edge)
            hues.append(hue)
            sats.append(sat)
        if not names:
            self._prepared = None
            return
        import numpy as np

        gray_m = np.stack(grays)
        edge_m = np.stack(edges)
        hue_m = np.stack(hues)
        self._prepared = {
            "names": names,
            "gray": gray_m,
            "edge": edge_m,
            "hue": hue_m,
            "sat": np.asarray(sats, dtype=np.float64),
            "gray_norm": np.linalg.norm(gray_m, axis=1),
            "edge_norm": np.linalg.norm(edge_m, axis=1),
            "hue_norm": np.linalg.norm(hue_m, axis=1),
        }

    def identify(self, image) -> str | None:
        if not self.templates:
            if self.fallback is not None:
                return self.fallback.identify(image)
            return None
        prepared = self._prepared
        if prepared is None:
            self._prepare()
            prepared = self._prepared
        if prepared is None:
            return None
        gray, edge, hue, sat = _features(image)
        cos_g = _batch_cosine(prepared["gray"], prepared["gray_norm"], gray)
        cos_e = _batch_cosine(prepared["edge"], prepared["edge_norm"], edge)
        structure = 0.65 * cos_g + 0.35 * cos_e
        if sat < 0.2:
            final = structure
        else:
            cos_h = _batch_cosine(prepared["hue"], prepared["hue_norm"], hue)
            final = structure.copy()
            use_color = prepared["sat"] >= 0.2
            final[use_color] = 0.55 * structure[use_color] + 0.45 * cos_h[use_color]
        index = int(final.argmax())
        if float(final[index]) > self.threshold:
            return resolve_card_name(prepared["names"][index])
        return "unknown"


def match_score(crop, template) -> float:
    """彩色與灰暗手牌都看亮度形狀和邊緣；飽和度夠時才把色相算進去。"""
    gray_l, edge_l, hue_l, sat_l = _features(crop)
    gray_r, edge_r, hue_r, sat_r = _features(template)
    structure = 0.65 * _cosine(gray_l, gray_r) + 0.35 * _cosine(edge_l, edge_r)
    if sat_l < 0.2 or sat_r < 0.2:
        return structure
    return 0.55 * structure + 0.45 * _cosine(hue_l, hue_r)


def _features(image):
    import numpy as np

    array = _resize_rgb(image, 24)
    gray = array.mean(axis=2)
    hue, saturation, _value = hsv_channels(array[:, :, :3])
    hues = np.zeros(12, dtype=np.float32)
    colored = saturation >= 0.25
    if bool(colored.any()):
        bins = np.minimum(11, np.trunc(hue / 30.0).astype(np.int32))
        np.add.at(hues, bins[colored], 1.0)
        hues /= float(colored.sum())
    mean_sat = float(saturation.mean()) if saturation.size else 0.0
    return _norm(gray), _norm(_edges(gray)), hues, mean_sat


def _batch_cosine(matrix, norms, vector):
    import numpy as np

    denom = norms * float(np.linalg.norm(vector))
    dots = matrix @ np.asarray(vector, dtype=matrix.dtype)
    scores = np.zeros(matrix.shape[0], dtype=np.float64)
    ok = denom >= 1e-8
    scores[ok] = dots[ok] / denom[ok]
    np.maximum(scores, 0.0, out=scores)
    return scores


def _resize_rgb(image, size: int):
    import cv2
    import numpy as np

    array = np.asarray(image, dtype=np.float32)
    if array.shape[0] == size and array.shape[1] == size:
        return array
    return cv2.resize(array, (size, size), interpolation=cv2.INTER_AREA)


def _edges(gray):
    import numpy as np

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = gray[:, 1:] - gray[:, :-1]
    gy[1:, :] = gray[1:, :] - gray[:-1, :]
    return np.sqrt(gx * gx + gy * gy)


def _norm(array):
    import numpy as np

    flat = np.asarray(array, dtype=np.float32).ravel()
    flat = flat - flat.mean()
    std = float(flat.std())
    if std < 1e-6:
        return flat
    return flat / std


def _cosine(left, right) -> float:
    import numpy as np

    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom < 1e-8:
        return 0.0
    return max(0.0, float(np.dot(left, right) / denom))

