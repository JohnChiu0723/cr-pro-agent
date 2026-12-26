"""Which cards the player owns, and a periodic check for cards newer than configs/cards.yaml.

Everything lives in runs/ui/cards. Recognition templates in assets/ and the card table used by
training are never changed here, so a newly found card is shown but cannot join a deck yet.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

API = "https://clashroyale.fandom.com/api.php"
IMAGE_HOST = "static.wikia.nocookie.net"
AGENT = "card-list-updater/1.0"
KINDS = {"Troop Cards": "troop", "Spell Cards": "spell", "Building Cards": "building"}
COSTS = {f"{n}-Elixir Cards": n for n in range(1, 11)}
SKIP = {"Removed Cards"}
INTERVAL = 3600
MAX_JSON, MAX_IMAGE = 4 << 20, 4 << 20


def fetch(url, limit):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=20) as response:
        if urllib.parse.urlsplit(response.geturl()).scheme != "https":
            raise ValueError("來源不是加密連線")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("下載內容過大")
    return data


def query(get, **params):
    """Follow continuation tokens and merge the partial pages the API returns."""
    params = {"action": "query", "format": "json", "formatversion": "2", **params}
    pages, more = {}, {}
    for _ in range(20):
        data = json.loads(get(f"{API}?{urllib.parse.urlencode({**params, **more})}", MAX_JSON))
        for page in data.get("query", {}).get("pages", []):
            merged = pages.setdefault(page["title"], {})
            merged["categories"] = merged.get("categories", []) + page.get("categories", [])
            merged.update({k: v for k, v in page.items() if k != "categories"})
        more = data.get("continue")
        if not more:
            return pages
    raise ValueError("卡牌清單頁數異常")


def card_id(title):
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"[.']", "", title.lower())).strip("_")


def list_cards(get=fetch):
    """Every card that can go in a deck, and the ids of event cards removed from the game."""
    wanted = "|".join(f"Category:{name}" for name in [*COSTS, *SKIP])
    cards, removed = {}, set()
    for category, kind in KINDS.items():
        pages = query(get, generator="categorymembers", gcmtitle=f"Category:{category}", gcmlimit="500",
                      gcmnamespace="0", prop="categories|pageimages", clcategories=wanted, cllimit="500",
                      piprop="original", pilimit="50")
        for title, page in pages.items():
            tags = {row["title"].partition(":")[2] for row in page["categories"]}
            key = card_id(title)
            if "/" in title or not key:
                continue
            if tags & SKIP:
                removed.add(key)
                continue
            cards[key] = dict(id=key, name=title, type=kind,
                              cost=next((COSTS[tag] for tag in tags if tag in COSTS), None),
                              image=(page.get("original") or {}).get("source"))
    if len(cards) < 80:
        raise ValueError(f"卡牌清單只有 {len(cards)} 張，內容不完整")
    return cards, sorted(removed)


def released(titles, get=fetch, today=None):
    """Titles whose release date has passed. A page without a readable date counts as released."""
    today = today or datetime.now()
    result = set()
    for start in range(0, len(titles), 20):
        pages = query(get, titles="|".join(titles[start:start + 20]), prop="revisions",
                      rvprop="content", rvslots="main")
        for title, page in pages.items():
            try:
                text = page["revisions"][0]["slots"]["main"]["content"]
            except (KeyError, IndexError):
                continue
            found = re.search(r"ReleaseDate\s*=\s*(\d{1,2} [A-Z][a-z]+ \d{4})", text)
            try:
                if found and datetime.strptime(found[1], "%d %B %Y") > today:
                    continue
            except ValueError:
                pass
            result.add(title)
    return result


def portrait(data):
    """Cut the picture out of its card frame and return PNG bytes."""
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("圖片無法讀取")
    height, width = image.shape[:2]
    art = image[round(height * .21):round(height * .81), round(width * .15):round(width * .85)]
    if min(art.shape[:2]) < 20:
        raise ValueError("圖片太小")
    ok, png = cv2.imencode(".png", cv2.resize(art, (164, 177), interpolation=cv2.INTER_AREA))
    if not ok:
        raise ValueError("圖片無法轉檔")
    return png.tobytes()


def write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def load(path: Path, default):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


class CardBook:
    def __init__(self, folder, known, has_picture, starters=(), get=fetch):
        self.folder = Path(folder)
        self.known = set(known)
        self.has_picture = has_picture  # card id -> whether a good local picture already exists
        self.starters = set(starters)
        self.get = get
        self.lock = threading.RLock()
        self.busy = False
        self.error = None
        self.revision = 0
        self.catalog = load(self.folder / "catalog.json", {})
        owned = load(self.folder / "owned.json", {}).get("owned")
        self.owned = {c for c in owned if isinstance(c, str)} if isinstance(owned, list) else set(self.starters)

    def new_cards(self):
        """Released cards the project's own table does not have."""
        rows = self.catalog.get("cards")
        return [row for row in rows if isinstance(row, dict) and row.get("id") not in self.known
                and re.fullmatch(r"[a-z0-9_]+", str(row.get("id")))] if isinstance(rows, list) else []

    def removed(self):
        rows = self.catalog.get("removed")
        return {key for key in rows if isinstance(key, str)} if isinstance(rows, list) else set()

    def picture(self, key):
        return self.folder / "art" / f"{key}.png"

    def set_owned(self, cards, owned=True):
        with self.lock:
            changed = self.owned | set(cards) if owned else self.owned - set(cards)
            if changed != self.owned:
                write(self.folder / "owned.json", json.dumps({"owned": sorted(changed)}, indent=1).encode())
                self.owned = changed
                self.revision += 1

    def status(self):
        with self.lock:
            return dict(busy=self.busy, error=self.error, checked=self.catalog.get("checked"),
                        found=self.catalog.get("found", []))

    def due(self):
        checked = self.catalog.get("checked")
        return type(checked) not in (int, float) or not 0 <= time.time() - checked < INTERVAL

    def update(self):
        with self.lock:
            if self.busy:
                return
            self.busy = True
        try:
            catalog, failed = self.download()
            with self.lock:
                write(self.folder / "catalog.json", json.dumps(catalog, ensure_ascii=False).encode("utf-8"))
                self.catalog = catalog
                self.error = f"{failed} 張圖片下載失敗，下次會重試。" if failed else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
            with self.lock:
                self.error = f"查詢失敗：{exc}"
        finally:
            with self.lock:
                self.busy = False
                self.revision += 1

    def download(self):
        cards, removed = list_cards(self.get)
        unknown = [card for key, card in cards.items() if key not in self.known]
        out = released([card["name"] for card in unknown], self.get) if unknown else set()
        new = [card for card in unknown if card["name"] in out]
        before = {card["id"] for card in self.new_cards()}
        failed = 0
        for card in [card for key, card in cards.items() if key in self.known and not self.has_picture(key)] + new:
            if self.picture(card["id"]).is_file():
                continue
            try:
                url = card["image"] or ""
                if urllib.parse.urlsplit(url)[:2] != ("https", IMAGE_HOST):
                    raise ValueError("圖片來源不正確")
                write(self.picture(card["id"]), portrait(self.get(url, MAX_IMAGE)))
            except (OSError, ValueError):
                failed += 1
        return dict(checked=time.time(), removed=removed, found=[c["id"] for c in new if c["id"] not in before],
                    cards=[{k: card[k] for k in ("id", "name", "cost", "type")} for card in new]), failed
