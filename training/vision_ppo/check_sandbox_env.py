"""檢查 FirstLight 離線訓練機還缺什麼。不啟動模擬器，也不 import 對戰環境。"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Check:
    key: str
    label: str
    ok: bool
    detail: str
    required: bool = True


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def yes_delay_root(root: Path | None = None) -> Path | None:
    base = repo_root() if root is None else Path(root)
    nested = base / "external" / "FirstLight_CR" / "external" / "FirstLight_CR-yes-delay"
    plain = base / "external" / "FirstLight_CR"
    for candidate in (nested, plain):
        if (candidate / "native_runner" / "training" / "v4").is_dir():
            return candidate
    return None


def read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if key.strip() and value:
            values[key.strip()] = value
    return values


def merged_env(delay: Path | None) -> dict[str, str]:
    values: dict[str, str] = {}
    if delay is not None:
        values.update(read_env_file(delay / ".env"))
        parent = delay.parent.parent if delay.name.startswith("FirstLight_CR") else delay.parent
        values.update(read_env_file(parent / ".env"))
    return values


def _tool(env: dict[str, str], key: str, program: str) -> tuple[bool, str]:
    configured = env.get(key, "")
    if configured and Path(configured).exists():
        return True, configured
    found = shutil.which(program)
    if found:
        return True, found
    if configured:
        return False, f"{key} 指向不存在的路徑 {configured}"
    return False, f"沒有 {key}，PATH 上也沒有 {program}"


def _java_ready(env: dict[str, str]) -> tuple[bool, str]:
    found, detail = _tool(env, "CR_JAVA", "java")
    if not found:
        return False, detail
    try:
        completed = subprocess.run(
            [detail, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"java -version 失敗：{exc}"
    text = (completed.stderr or completed.stdout or "").strip().splitlines()
    banner = text[0] if text else detail
    major = 0
    for token in banner.replace('"', " ").split():
        if token[:1].isdigit():
            head = token.split(".")
            major = int(head[1] if head[0] == "1" and len(head) > 1 else head[0])
            break
    if major < 17:
        return False, f"{banner}（離線建置需要 JDK 17）"
    return True, banner


def _adb_online(adb: str) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            [adb, "devices"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"adb devices 失敗：{exc}"
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    devices = [line for line in lines[1:] if line.endswith("device")]
    if devices:
        return True, devices[0]
    return False, "adb 沒有看到 device。離線引擎要接在獨立模擬器上"


def inspect_sandbox(root: Path | None = None) -> list[Check]:
    base = repo_root() if root is None else Path(root)
    checks: list[Check] = []
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(
        Check(
            "python",
            "Python",
            sys.version_info >= (3, 12),
            version,
        )
    )
    delay = yes_delay_root(base)
    checks.append(
        Check(
            "yes_delay",
            "yes-delay 訓練樹",
            delay is not None,
            str(delay) if delay is not None else "找不到 native_runner/training/v4",
        )
    )
    build_script = None if delay is None else delay / "build_offline_engine.ps1"
    checks.append(
        Check(
            "offline_build_script",
            "離線引擎建置腳本",
            build_script is not None and build_script.is_file(),
            str(build_script) if build_script is not None else "沒有分支根目錄",
        )
    )
    starter = None if delay is None else delay / "native_runner" / "start_offline.ps1"
    checks.append(
        Check(
            "start_offline",
            "離線引擎啟動腳本",
            starter is not None and starter.is_file(),
            str(starter) if starter is not None else "沒有 start_offline.ps1",
        )
    )
    env = merged_env(delay)
    env_path = None if delay is None else delay / ".env"
    checks.append(
        Check(
            "env_file",
            "yes-delay .env",
            bool(env),
            str(env_path) if env else "還沒有填好的 .env",
            required=False,
        )
    )
    try:
        import torch
    except ImportError:
        torch = None
    cuda_ok = torch is not None and bool(torch.cuda.is_available())
    gpu_detail = "沒有 CUDA"
    memory_ok = False
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gib = props.total_memory / (1024**3)
        gpu_detail = f"{props.name} {gib:.1f} GB"
        memory_ok = gib >= 8.0
    checks.append(Check("cuda", "CUDA", cuda_ok, gpu_detail))
    checks.append(Check("gpu_memory", "顯存", memory_ok, gpu_detail))
    everlight = base / "models" / "firstlight" / "everlight.pt"
    bundle = base / "models" / "firstlight" / "catalog_bundle.pt"
    checks.append(Check("everlight", "everlight.pt", everlight.is_file(), str(everlight)))
    checks.append(Check("catalog_bundle", "catalog_bundle.pt", bundle.is_file(), str(bundle)))
    adb_ok, adb_detail = _tool(env, "CR_ADB", "adb")
    checks.append(Check("adb", "ADB", adb_ok, adb_detail))
    if adb_ok:
        online, online_detail = _adb_online(adb_detail if Path(adb_detail).exists() or shutil.which(adb_detail) else adb_detail)
        checks.append(Check("adb_device", "ADB 裝置", online, online_detail))
    else:
        checks.append(Check("adb_device", "ADB 裝置", False, "沒有 adb，無法列裝置"))
    java_ok, java_detail = _java_ready(env)
    checks.append(Check("java", "JDK", java_ok, java_detail, required=False))
    ndk = env.get("CR_NDK_ROOT", "")
    checks.append(
        Check(
            "ndk",
            "Android NDK",
            bool(ndk) and Path(ndk).is_dir(),
            ndk or "CR_NDK_ROOT 是空的",
            required=False,
        )
    )
    build_tools = env.get("CR_BUILD_TOOLS", "")
    checks.append(
        Check(
            "build_tools",
            "Android build-tools",
            bool(build_tools) and Path(build_tools).is_dir(),
            build_tools or "CR_BUILD_TOOLS 是空的",
            required=False,
        )
    )
    mumu = env.get("CR_MUMU_MANAGER", "")
    checks.append(
        Check(
            "mumu",
            "MuMu",
            bool(mumu) and Path(mumu).is_file(),
            mumu or "CR_MUMU_MANAGER 是空的",
            required=False,
        )
    )
    apk_candidates = []
    if env.get("CR_OUTPUT_APK"):
        apk_candidates.append(Path(env["CR_OUTPUT_APK"]))
    if delay is not None:
        apk_candidates.append(delay / "build" / "cr-ai-offline.apk")
    apk = next((path for path in apk_candidates if path.is_file()), None)
    checks.append(
        Check(
            "offline_apk",
            "離線 APK",
            apk is not None,
            str(apk) if apk is not None else "還沒有建好的離線 APK",
        )
    )
    return checks


def engine_ready(checks: list[Check] | None = None, root: Path | None = None) -> bool:
    items = inspect_sandbox(root) if checks is None else checks
    needed = {"python", "yes_delay", "start_offline", "cuda", "gpu_memory", "everlight", "catalog_bundle", "adb", "adb_device", "offline_apk"}
    return all(item.ok for item in items if item.key in needed)


def format_report(checks: list[Check]) -> str:
    lines = []
    for item in checks:
        flag = "OK" if item.ok else "MISSING"
        scope = "" if item.required or item.ok else "（建引擎才需要）"
        lines.append(f"[{flag}] {item.label}{scope}: {item.detail}")
    ready = engine_ready(checks)
    lines.append("離線高速引擎：可以啟動" if ready else "離線高速引擎：還不能啟動，先補上面的 MISSING")
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    checks = inspect_sandbox()
    print(format_report(checks))
    return 0 if engine_ready(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
