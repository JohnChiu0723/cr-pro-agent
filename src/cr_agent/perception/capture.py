"""Windows 畫面擷取。模擬器走 PrintWindow / mss；scrcpy 仍用 bettercam。"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass


@dataclass
class Frame:
    image: object
    width: int
    height: int
    mono_s: float
    origin_x: int = 0
    origin_y: int = 0
    grab_s: float = 0.0


class Capture:
    def grab(self) -> Frame:
        raise NotImplementedError

    def close(self) -> None:
        return None


class BlankCaptureError(RuntimeError):
    """擷取來源拿到全黑，拒絕交給感知。"""


class BetterCamCapture(Capture):
    def __init__(
        self,
        region: tuple[int, int, int, int] | None = None,
        *,
        target_fps: int = 60,
        max_buffer_len: int = 1,
    ) -> None:
        self.region = region
        self.target_fps = target_fps
        # 連續擷取只留 1 幀。預設 64 幀在慢迴圈上會堆出數秒舊畫面。
        self.max_buffer_len = max_buffer_len
        self._camera = None

    def open(self) -> None:
        if self._camera is not None:
            return
        try:
            import bettercam
        except ImportError as exc:
            raise RuntimeError("尚未安裝 bettercam。py -3.12 -m pip install bettercam") from exc
        camera = bettercam.create(output_color="RGB", max_buffer_len=self.max_buffer_len)
        # 單例若交回舊相機，start() 仍依這個長度重配緩衝。
        camera.max_buffer_len = self.max_buffer_len
        camera.start(region=self.region, target_fps=self.target_fps, video_mode=True)
        self._camera = camera

    def grab(self) -> Frame:
        if self._camera is None:
            self.open()
        started = time.perf_counter()
        image = self._latest_frame()
        elapsed = time.perf_counter() - started
        height = len(image)
        width = len(image[0]) if height else 0
        left = 0 if self.region is None else self.region[0]
        top = 0 if self.region is None else self.region[1]
        return Frame(image, width, height, time.perf_counter(), left, top, elapsed)

    def _latest_frame(self):
        """取緩衝裡最新的一幀。長度是 1 時，較舊的畫面已被下一幀覆寫。"""
        return self._camera.get_latest_frame()

    def close(self) -> None:
        if self._camera is not None:
            self._camera.stop()
            self._camera = None


def find_window_hwnd(title_contains: str) -> int:
    """第一個標題符合的可見視窗。"""
    if sys.platform != "win32":
        raise RuntimeError("視窗座標目前只在 Windows 上查")
    user32 = ctypes.windll.user32
    matches: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _visit(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        if title_contains.lower() in buffer.value.lower():
            matches.append(int(hwnd))
        return True

    user32.EnumWindows(_visit, 0)
    if not matches:
        raise RuntimeError(f"找不到標題含有「{title_contains}」的視窗")
    return matches[0]


def client_rect_on_screen(user32, hwnd: int) -> tuple[int, int, int, int]:
    """客戶區的螢幕座標 (left, top, right, bottom)。呼叫前要先設好 DPI awareness。"""
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    point = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(point))
    return point.x, point.y, point.x + rect.right, point.y + rect.bottom


# PrintWindow 必須打在根視窗。對 MuMu 12 的子視窗下 PW_RENDERFULLCONTENT 會失敗。
GA_ROOT = 2
PW_RENDERFULLCONTENT = 2
_BI_RGB = 0
_DIB_RGB_COLORS = 0


def printwindow_hwnd(hwnd: int, ancestor: int) -> int:
    """回傳 PrintWindow 該用的根視窗。祖先是 0 時才退回原本的 hwnd。"""
    root = int(ancestor or 0)
    if root:
        return root
    return int(hwnd)


def window_rect_on_screen(user32, hwnd: int) -> tuple[int, int, int, int]:
    """根視窗外框的螢幕座標 (left, top, right, bottom)，含標題列與邊框。"""
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetWindowRect 失敗")
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def client_crop_in_root(
    root_rect: tuple[int, int, int, int],
    client_rect: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """根視窗點陣圖裡，對應客戶區的 (x, y, w, h)。

    root_rect、client_rect 都是螢幕座標 (left, top, right, bottom)。
    差值就是外框，裁完才和 viewport_crop 的客戶區像素 1:1。
    """
    root_left, root_top, root_right, root_bottom = (int(v) for v in root_rect)
    client_left, client_top, client_right, client_bottom = (int(v) for v in client_rect)
    x = client_left - root_left
    y = client_top - root_top
    width = client_right - client_left
    height = client_bottom - client_top
    if width <= 0 or height <= 0:
        raise ValueError("客戶區尺寸無效")
    if x < 0 or y < 0 or x + width > root_right - root_left or y + height > root_bottom - root_top:
        raise ValueError("客戶區不在根視窗裡，外框偏移對不上")
    return x, y, width, height


def crop_root_to_client(image, root_rect, client_rect):
    """從 PrintWindow 的整窗圖切出純客戶區，不把標題列或邊框留進來。"""
    import numpy as np

    x, y, width, height = client_crop_in_root(root_rect, client_rect)
    array = np.asarray(image)
    cropped = np.ascontiguousarray(array[y : y + height, x : x + width])
    if cropped.shape[0] != height or cropped.shape[1] != width:
        raise ValueError("裁切結果與客戶區尺寸不符")
    return cropped


def is_blank_capture(image) -> bool:
    """PrintWindow 失敗時通常整張是黑的。"""
    import numpy as np

    array = np.asarray(image)
    if array.size == 0:
        return True
    return int(array.max()) == 0


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


def _user32():
    user32 = ctypes.windll.user32
    if not getattr(user32, "_cr_capture_bound", False):
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
        user32.PrintWindow.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetWindowDC.argtypes = [wintypes.HWND]
        user32.GetWindowDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32._cr_capture_bound = True
    return user32


def _gdi32():
    gdi32 = ctypes.windll.gdi32
    if not getattr(gdi32, "_cr_capture_bound", False):
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32._cr_capture_bound = True
    return gdi32


class _PrintWindowSession:
    """重複使用同一張相容點陣圖，避免每幀重建 GDI 物件。"""

    def __init__(self) -> None:
        self._hwnd = 0
        self._size = (0, 0)
        self._window_dc = None
        self._mem_dc = None
        self._bitmap = None
        self._old = None
        self._view = None

    def capture(self, hwnd: int, crop: tuple[int, int, int, int] | None = None):
        """PrintWindow 畫進 DIB。有 crop 時只把客戶區編成 RGB。"""
        import numpy as np

        user32 = _user32()
        gdi = _gdi32()
        rect = wintypes.RECT()
        if not user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            raise RuntimeError("GetWindowRect 失敗")
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width <= 0 or height <= 0:
            raise RuntimeError("視窗尺寸無效")
        self._ensure(user32, gdi, int(hwnd), width, height)
        if not user32.PrintWindow(int(hwnd), self._mem_dc, PW_RENDERFULLCONTENT):
            raise RuntimeError("PrintWindow 失敗")
        view = self._view
        if crop is None:
            return np.ascontiguousarray(view[:, :, 2::-1])
        x, y, crop_w, crop_h = crop
        src = view[y : y + crop_h, x : x + crop_w]
        rgb = np.empty((crop_h, crop_w, 3), dtype=np.uint8)
        rgb[:, :, 0] = src[:, :, 2]
        rgb[:, :, 1] = src[:, :, 1]
        rgb[:, :, 2] = src[:, :, 0]
        return rgb

    def _ensure(self, user32, gdi, hwnd: int, width: int, height: int) -> None:
        if self._bitmap is not None and self._hwnd == hwnd and self._size == (width, height):
            return
        self._release(user32, gdi)
        window_dc = user32.GetWindowDC(hwnd)
        if not window_dc:
            raise RuntimeError("GetWindowDC 失敗")
        mem_dc = gdi.CreateCompatibleDC(window_dc)
        info = _BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = _BI_RGB
        bits = ctypes.c_void_p()
        bitmap = gdi.CreateDIBSection(
            window_dc,
            ctypes.byref(info),
            _DIB_RGB_COLORS,
            ctypes.byref(bits),
            None,
            0,
        )
        if not mem_dc or not bitmap or not bits:
            if bitmap:
                gdi.DeleteObject(bitmap)
            if mem_dc:
                gdi.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, window_dc)
            raise RuntimeError("建立擷取畫布失敗")
        import numpy as np

        old = gdi.SelectObject(mem_dc, bitmap)
        self._hwnd = hwnd
        self._size = (width, height)
        self._window_dc = window_dc
        self._mem_dc = mem_dc
        self._bitmap = bitmap
        self._old = old
        self._view = np.ctypeslib.as_array(
            ctypes.cast(bits, ctypes.POINTER(ctypes.c_ubyte)),
            shape=(height, width, 4),
        )

    def close(self) -> None:
        if sys.platform == "win32":
            self._release(_user32(), _gdi32())

    def _release(self, user32, gdi) -> None:
        if self._mem_dc and self._old:
            gdi.SelectObject(self._mem_dc, self._old)
        if self._bitmap:
            gdi.DeleteObject(self._bitmap)
        if self._mem_dc:
            gdi.DeleteDC(self._mem_dc)
        if self._window_dc and self._hwnd:
            user32.ReleaseDC(self._hwnd, self._window_dc)
        self._hwnd = 0
        self._size = (0, 0)
        self._window_dc = None
        self._mem_dc = None
        self._bitmap = None
        self._old = None
        self._view = None


def find_window_rect(title_contains: str) -> tuple[int, int, int, int]:
    """客戶區的螢幕座標 (left, top, right, bottom)。"""
    from cr_agent.exec.input_driver import enable_dpi_awareness

    enable_dpi_awareness()
    hwnd = find_window_hwnd(title_contains)
    return client_rect_on_screen(ctypes.windll.user32, hwnd)


class ScrcpyWindowCapture(BetterCamCapture):
    """擷取 scrcpy 鏡像視窗，不走 adb screencap。"""

    def __init__(self, title_contains: str = "scrcpy", *, target_fps: int = 60) -> None:
        super().__init__(region=None, target_fps=target_fps)
        self.title_contains = title_contains

    def open(self) -> None:
        self.region = find_window_rect(self.title_contains)
        super().open()


BASE_WIDTH = 720
BASE_HEIGHT = 1280
_AUTO_VIEWPORT = object()


def default_calibration_path():
    """優先用目前目錄的校正檔，否則用專案裡那份。"""
    from pathlib import Path

    cwd = Path("configs") / "arena_calibration.yaml"
    if cwd.is_file():
        return cwd
    packaged = Path(__file__).resolve().parents[3] / "configs" / "arena_calibration.yaml"
    if packaged.is_file():
        return packaged
    return None


def load_default_viewport(path=None):
    """讀 viewport_crop。檔案沒有或是 null 就回 None，呼叫端不裁切。"""
    from pathlib import Path

    chosen = Path(path) if path else default_calibration_path()
    if chosen is None or not chosen.is_file():
        return None
    try:
        from cr_agent.state.tables import load_arena

        return load_arena(str(chosen)).viewport_crop
    except (OSError, ValueError, RuntimeError):
        return None


def resize_to_baseline(image):
    """把任意解析度的 RGB 畫面縮放到 720×1280，ROI 才對得上校正檔。"""
    import cv2
    import numpy as np

    array = np.ascontiguousarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("畫面必須是彩色圖")
    if array.shape[0] == BASE_HEIGHT and array.shape[1] == BASE_WIDTH:
        return array
    return cv2.resize(array, (BASE_WIDTH, BASE_HEIGHT), interpolation=cv2.INTER_AREA)


def prepare_window_image(image, viewport_crop: tuple[float, float, float, float] | None):
    """先依客戶區內的像素框裁掉工具列，再縮放到 720×1280。

    已經是 720×1280 的圖是對齊過的遊戲畫面，不再套視窗裁切。
    """
    import numpy as np

    array = np.ascontiguousarray(image)
    already_baseline = array.shape[0] == BASE_HEIGHT and array.shape[1] == BASE_WIDTH
    if viewport_crop is not None and not already_baseline:
        left, top, right, bottom = (int(v) for v in viewport_crop)
        array = array[top:bottom, left:right]
        if array.size == 0 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("viewport_crop 裁出空畫面")
    return resize_to_baseline(array)


class ImageOrVideoSource(Capture):
    """讀一張截圖，或依序吐出 MP4 的每一幀。畫面會轉成 RGB 並對齊 720×1280。"""

    def __init__(self, path: str, viewport_crop=_AUTO_VIEWPORT, calibration_path: str | None = None) -> None:
        self.path = path
        if viewport_crop is _AUTO_VIEWPORT:
            viewport_crop = load_default_viewport(calibration_path)
        self.viewport_crop = viewport_crop
        self._image = None
        self._video = None

    def open(self) -> None:
        import cv2

        suffix = self.path.lower().rsplit(".", 1)[-1]
        if suffix in {"mp4", "avi", "mkv", "mov"}:
            video = cv2.VideoCapture(self.path)
            if not video.isOpened():
                raise RuntimeError(f"打不開影片：{self.path}")
            self._video = video
            return
        bgr = cv2.imread(self.path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"打不開圖片：{self.path}")
        self._image = prepare_window_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.viewport_crop)

    def grab(self) -> Frame | None:
        import cv2

        if self._image is None and self._video is None:
            self.open()
        started = time.perf_counter()
        if self._image is not None:
            image = self._image
        else:
            ok, bgr = self._video.read()
            if not ok:
                return None
            image = prepare_window_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.viewport_crop)
        return Frame(
            image,
            BASE_WIDTH,
            BASE_HEIGHT,
            time.perf_counter(),
            grab_s=time.perf_counter() - started,
        )

    def close(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None


class WindowCaptureSource(Capture):
    """同步擷取模擬器客戶區，再套 viewport_crop 並縮到 720×1280。

    先對根視窗 PrintWindow，依外框差值切出客戶區。全黑或失敗就改用 mss
    直接抓客戶區螢幕座標。沒有 bettercam 的背景佇列。
    """

    def __init__(
        self,
        title_contains: str,
        *,
        target_fps: int = 60,
        viewport_crop=_AUTO_VIEWPORT,
        calibration_path: str | None = None,
    ) -> None:
        self.title_contains = title_contains
        self.target_fps = target_fps
        if viewport_crop is _AUTO_VIEWPORT:
            viewport_crop = load_default_viewport(calibration_path)
        self.viewport_crop = viewport_crop
        self.last_capture_ms = 0.0
        self.capture_backend = ""
        self._ready = False
        self._hwnd = 0
        self._root_hwnd = 0
        self._gdi = None
        self._mss = None

    def open(self) -> None:
        if self._ready:
            return
        if sys.platform != "win32":
            raise RuntimeError("視窗擷取目前只在 Windows 上執行")
        from cr_agent.exec.input_driver import enable_dpi_awareness

        enable_dpi_awareness()
        self._hwnd = find_window_hwnd(self.title_contains)
        if self._gdi is None:
            self._gdi = _PrintWindowSession()
        self._ready = True

    def grab(self) -> Frame:
        started = time.perf_counter()
        try:
            if not self._ready:
                self.open()
            root_rect, client_rect = self._geometry()
            rgb, backend = self._client_rgb(root_rect, client_rect)
            image = prepare_window_image(rgb, self.viewport_crop)
            self.capture_backend = backend
            elapsed = time.perf_counter() - started
            self.last_capture_ms = elapsed * 1000.0
            return Frame(
                image,
                BASE_WIDTH,
                BASE_HEIGHT,
                time.perf_counter(),
                int(client_rect[0]),
                int(client_rect[1]),
                elapsed,
            )
        except Exception:
            self.last_capture_ms = (time.perf_counter() - started) * 1000.0
            raise

    def _geometry(self):
        user32 = _user32()
        ancestor = int(user32.GetAncestor(self._hwnd, GA_ROOT) or 0)
        root = printwindow_hwnd(self._hwnd, ancestor)
        self._root_hwnd = root
        return window_rect_on_screen(user32, root), client_rect_on_screen(user32, self._hwnd)

    def _root_bitmap(self, root_rect, client_rect=None):
        if self._gdi is None:
            self._gdi = _PrintWindowSession()
        crop = None if client_rect is None else client_crop_in_root(root_rect, client_rect)
        return self._gdi.capture(self._root_hwnd, crop)

    def _client_rgb(self, root_rect, client_rect):
        printed = None
        try:
            bitmap = self._root_bitmap(root_rect, client_rect)
            if bitmap.shape[0] == client_rect[3] - client_rect[1] and bitmap.shape[1] == client_rect[2] - client_rect[0]:
                printed = bitmap
            else:
                printed = crop_root_to_client(bitmap, root_rect, client_rect)
        except Exception:
            printed = None
        if printed is not None and not is_blank_capture(printed):
            return printed, "print_window"
        try:
            shot = self._mss_rgb(client_rect)
        except Exception as exc:
            if printed is not None:
                raise BlankCaptureError(f"PrintWindow 畫面全黑，mss 擷取失敗：{exc}") from exc
            raise
        if is_blank_capture(shot):
            raise BlankCaptureError("PrintWindow 與 mss 都沒有拿到畫面")
        return shot, "mss"

    def _mss_rgb(self, client_rect):
        import numpy as np

        left, top, right, bottom = (int(v) for v in client_rect)
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            raise RuntimeError("客戶區尺寸無效")
        if self._mss is None:
            import mss

            self._mss = mss.MSS()
        shot = self._mss.grab({"left": left, "top": top, "width": width, "height": height})
        bgra = np.ndarray((height, width, 4), dtype=np.uint8, buffer=shot.bgra)
        return np.ascontiguousarray(bgra[:, :, 2::-1])

    def close(self) -> None:
        if self._gdi is not None:
            self._gdi.close()
            self._gdi = None
        if self._mss is not None:
            self._mss.close()
            self._mss = None
        self._ready = False


class MumuCaptureSource(Capture):
    """直接抓 SDK 遊戲畫面；不查視窗、不套 viewport_crop。"""

    def __init__(self, connection) -> None:
        import numpy as np

        self.connection = connection
        self.capture_backend = "mumu"
        self.last_capture_ms = 0.0
        self._rgba = np.empty((BASE_HEIGHT, BASE_WIDTH, 4), dtype=np.uint8)

    def open(self) -> None:
        self.connection.open()

    def grab(self) -> Frame:
        import cv2

        started = time.perf_counter()
        try:
            self.connection.capture_rgba(self._rgba)
            image = cv2.cvtColor(cv2.flip(self._rgba, 0), cv2.COLOR_RGBA2RGB)
        finally:
            finished = time.perf_counter()
            self.last_capture_ms = (finished - started) * 1000
        return Frame(image, BASE_WIDTH, BASE_HEIGHT, finished, grab_s=finished - started)

    def close(self) -> None:
        self.connection.close()
