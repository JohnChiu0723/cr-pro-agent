"""手牌、下一張與己方聖水。卡名交給可替換的分類器，色條與飽和度在這裡算。"""

from __future__ import annotations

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
    if float(gray.mean()) >= 0.55:
        return False
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    y1, y2 = int(height * 0.20), max(int(height * 0.20) + 1, int(height * 0.82))
    x1, x2 = int(width * 0.16), max(int(width * 0.16) + 1, int(width * 0.84))
    clock = (saturation < gray_limit) & (value > 0.68)
    if float(gray.mean()) >= 0.40 and float(clock[y1:y2, x1:x2].mean()) >= 0.12:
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
# 對戰中這裡是藍色手牌托盤。三冠結算會把托盤換成草地。
HAND_TRAY_ROI = (150, 1060, 700, 1200)
# 結算中央那排皇冠，以及右側皇冠計分。
CROWN_ROW_ROI = (220, 340, 500, 470)
CROWN_SCORE_ROI = (630, 320, 715, 520)
# 托盤藍像素低於這個值，才有可能是結算。對戰中的托盤遠高於此。
SETTLEMENT_TRAY_BLUE_MAX = 4000
SETTLEMENT_CROWN_ROW_MIN = 1200
SETTLEMENT_CROWN_SCORE_MIN = 700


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


_WIN_WORDS = ("獲勝者", "勝利", "獲勝")
_LOSS_WORDS = ("失敗", "戰敗")
_OUTCOME_TEMPLATES: list[tuple[str, object]] | None = None


def _outcome_font():
    from pathlib import Path

    for name in ("msjh.ttc", "msyh.ttc", "mingliu.ttc", "msjhbd.ttc"):
        path = Path("C:/Windows/Fonts") / name
        if path.is_file():
            return path
    return None


def _outcome_templates() -> list[tuple[str, object]]:
    global _OUTCOME_TEMPLATES
    if _OUTCOME_TEMPLATES is not None:
        return _OUTCOME_TEMPLATES
    loaded: list[tuple[str, object]] = []
    font_path = _outcome_font()
    if font_path is not None:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        for kind, words in (("win", _WIN_WORDS), ("loss", _LOSS_WORDS)):
            for word in words:
                for size in (40, 52, 64):
                    font = ImageFont.truetype(str(font_path), size)
                    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
                    box = probe.textbbox((0, 0), word, font=font)
                    width = max(8, box[2] - box[0] + 8)
                    height = max(8, box[3] - box[1] + 8)
                    plate = Image.new("L", (width, height), 0)
                    ImageDraw.Draw(plate).text((4 - box[0], 4 - box[1]), word, fill=255, font=font)
                    glyph = np.asarray(plate)
                    loaded.append((kind, glyph[::2, ::2]))
    _OUTCOME_TEMPLATES = loaded
    return loaded


def _bright_text(image):
    import numpy as np

    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    peak = rgb.max(axis=2)
    span = peak.astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    return np.where((peak >= 160) & (span <= 80), np.uint8(255), np.uint8(0))


def read_match_outcome(frame_720x1280) -> str | None:
    """結果畫面的勝負字在哪一半。

    上半是對方、下半是我方。上半出現勝利字樣（獲勝者、勝利、獲勝）代表我方輸；
    下半出現失敗字樣也是我方輸。讀不到字就回 None。
    """

    image = _frame_image(frame_720x1280)
    templates = _outcome_templates()
    if image is None or not templates:
        return None
    import cv2

    mask = _bright_text(image)
    if mask is None:
        return None
    mask = mask[::2, ::2]
    halves = (("top", mask[20:310, 30:330]), ("bottom", mask[330:620, 30:330]))
    best_score = 0.0
    best_kind = None
    best_half = None
    for half, plate in halves:
        for kind, templ in templates:
            if templ.shape[0] >= plate.shape[0] or templ.shape[1] >= plate.shape[1]:
                continue
            scores = cv2.matchTemplate(plate, templ, cv2.TM_CCOEFF_NORMED)
            score = float(scores.max())
            if score != score:
                continue
            if score > best_score:
                best_score = score
                best_kind = kind
                best_half = half
    if best_kind is None or best_score < 0.36:
        return None
    if best_half == "bottom":
        return "victory" if best_kind == "win" else "defeat"
    return "defeat" if best_kind == "win" else "victory"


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


def detect_screen_state(frame_720x1280) -> str:
    """底部同時有聖水滴圖示和聖水條槽，才是實際對戰。否則是結算、寶箱或大廳。

    槽的比例含洋紅、還沒灌到的深藍，以及槽內 V > 200 的高亮度白光。
    三冠、獎盃結算即使聖水條還在，也算 non_battle。
    """
    image = _frame_image(frame_720x1280)
    if image is None:
        return "non_battle"
    settlement = is_settlement_screen(image)
    bar = _fraction(crop(image, ELIXIR_BAR_ROI), _slot_pixel)
    icon = _fraction(crop(image, ELIXIR_ICON_ROI), is_elixir_pink)
    battle = bar >= 0.72 and icon >= 0.28
    if settlement or not battle:
        outcome = read_match_outcome(image)
        if outcome in ("victory", "defeat"):
            return outcome
    if settlement:
        return "non_battle"
    if battle:
        return "battle"
    return "non_battle"


def elixir_from_image(image) -> float | None:
    ratio = fill_ratio(column_flags(image, is_elixir_pink), max_gap=2)
    if ratio is None:
        return None
    # 量化到 0.1 費。色條本身是連續的，四捨五入只發生在最後。
    return round(ratio * 10.0 * 10.0) / 10.0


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
        self.evolution = EvolutionCounter(evo_cycles or (catalog.evo_map() if catalog else {}))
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
                required = stats.evo_cycles
        if name:
            charges = self.evolution.charges.get(name, 0)
            if required is not None:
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

