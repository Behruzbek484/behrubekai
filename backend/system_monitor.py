"""
Real-time Hardware Diagnostics & Resource Telemetry.
Reads accurate non-blocking metrics with short TTL caching:
- RAM (Total, Used, Available, Process RSS)
- Disk (Free, Total, Model Size, Project Size)
- CPU (Primed non-blocking %, Cores, ISA, Load average fallback)
- Battery & GPU (cached detection to avoid repeated subprocess stalls)
"""

import copy
import os
import shutil
import platform
import subprocess
import threading
import time
from typing import Dict, Any, Optional

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


_STATIC_HW_CACHE: Dict[str, Any] = {}
_DIAG_CACHE_LOCK = threading.Lock()
_LAST_DIAG_RESULT: Optional[Dict[str, Any]] = None
_LAST_DIAG_TS: float = 0.0
_CPU_PRIMED = False


def _prime_cpu_sampler() -> None:
    global _CPU_PRIMED
    if HAS_PSUTIL and not _CPU_PRIMED:
        try:
            psutil.cpu_percent(interval=None)
            _CPU_PRIMED = True
        except Exception:
            pass


_prime_cpu_sampler()


def get_project_folder_size(start_path: str) -> float:
    """Calculates total size in MB of the project folder, ignoring bulky caches."""
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(start_path):
            dirnames[:] = [
                d for d in dirnames
                if d not in (".git", "node_modules", "__pycache__", ".venv", "dist")
            ]
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if os.path.exists(fp) and not os.path.islink(fp):
                    total_size += os.path.getsize(fp)
    except Exception:
        pass
    return round(total_size / (1024 * 1024), 1)


def get_cpu_isa_label() -> str:
    if "isa" in _STATIC_HW_CACHE:
        return _STATIC_HW_CACHE["isa"]
    isa = "CPU"
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read(16384).lower()
            if "avx512f" in txt:
                isa = "AVX-512"
            elif "avx2" in txt:
                isa = "AVX2 + FMA"
            elif "avx" in txt:
                isa = "AVX"
    except Exception:
        pass
    _STATIC_HW_CACHE["isa"] = isa
    return isa


def _probe_nvidia_gpu(cpu_isa: str, cpu_cores: int, force_refresh: bool = False) -> Dict[str, Any]:
    now = time.time()
    cached = _STATIC_HW_CACHE.get("gpu_probe")
    cached_ts = float(_STATIC_HW_CACHE.get("gpu_probe_ts") or 0.0)
    if cached and not force_refresh and (now - cached_ts) < 60.0:
        return dict(cached)

    result = {
        "name": "Integratsiyalashgan / CPU rejimi",
        "info": f"{cpu_isa} CPU optimallashuvi faol ({cpu_cores} yadro)",
        "status": "green",
        "has_nvidia": False,
    }
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = res.stdout.strip().split(",")
                if len(parts) >= 3:
                    result = {
                        "name": parts[0].strip(),
                        "info": f"VRAM: {parts[2].strip()} MB / {parts[1].strip()} MB",
                        "status": "green",
                        "has_nvidia": True,
                    }
        except Exception:
            pass

    _STATIC_HW_CACHE["gpu_probe"] = dict(result)
    _STATIC_HW_CACHE["gpu_probe_ts"] = now
    return result


def get_realtime_diagnostics(
    backend_dir: str,
    fast: bool = True,
    active_threads: Optional[int] = None,
    ctx_size: int = 4096,
) -> Dict[str, Any]:
    """Collects non-blocking hardware telemetry with 1.2s caching to avoid poll stalls."""
    global _LAST_DIAG_RESULT, _LAST_DIAG_TS

    now = time.time()
    with _DIAG_CACHE_LOCK:
        if fast and _LAST_DIAG_RESULT is not None and (now - _LAST_DIAG_TS) < 1.2:
            return copy.deepcopy(_LAST_DIAG_RESULT)

    total_ram_gb = 8.0
    used_ram_gb = 4.0
    free_ram_gb = 4.0
    ram_percent = 50.0
    app_ram_mb = 0.0

    if HAS_PSUTIL:
        try:
            vm = psutil.virtual_memory()
            total_ram_gb = round(vm.total / (1024**3), 2)
            used_ram_gb = round((vm.total - vm.available) / (1024**3), 2)
            free_ram_gb = round(vm.available / (1024**3), 2)
            ram_percent = round(vm.percent, 1)

            proc = psutil.Process()
            app_ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
    else:
        try:
            if os.path.exists("/proc/meminfo"):
                meminfo = {}
                with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.split(":")
                        if len(parts) == 2:
                            meminfo[parts[0].strip()] = int(parts[1].split()[0])
                t_kb = meminfo.get("MemTotal", 8388608)
                a_kb = meminfo.get("MemAvailable", 4194304)
                total_ram_gb = round(t_kb / (1024 * 1024), 2)
                free_ram_gb = round(a_kb / (1024 * 1024), 2)
                used_ram_gb = round((t_kb - a_kb) / (1024 * 1024), 2)
                ram_percent = round(((t_kb - a_kb) / t_kb) * 100, 1)
        except Exception:
            pass

    model_cache_ts = float(_STATIC_HW_CACHE.get("model_size_ts") or 0.0)
    if fast and "model_size_mb" in _STATIC_HW_CACHE and (now - model_cache_ts) < 60.0:
        model_size_mb = float(_STATIC_HW_CACHE["model_size_mb"])
    else:
        model_size_mb = 0.0
        preferred_models = ("model_qwen35_2b_q5_k_m.gguf", "model_qwen35_4b_q5_k_m.gguf", "model.gguf")
        found_model_path = None
        env_model_path = os.environ.get("QWEN_MODEL_PATH", "").strip()
        if env_model_path and os.path.exists(env_model_path):
            found_model_path = env_model_path
        if not found_model_path:
            for candidate_name in preferred_models:
                candidate_path = os.path.join(backend_dir, candidate_name)
                if os.path.exists(candidate_path):
                    found_model_path = candidate_path
                    break
        if not found_model_path and os.path.isdir(backend_dir):
            try:
                for fname in sorted(os.listdir(backend_dir)):
                    if fname.endswith(".gguf"):
                        found_model_path = os.path.join(backend_dir, fname)
                        break
            except Exception:
                pass
        if not found_model_path:
            hf_hub_dir = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
            if os.path.isdir(hf_hub_dir):
                try:
                    for root, _dirs, files in os.walk(hf_hub_dir):
                        for fname in sorted(files):
                            if fname.endswith(".gguf"):
                                found_model_path = os.path.join(root, fname)
                                break
                        if found_model_path:
                            break
                except Exception:
                    pass
        if found_model_path and os.path.exists(found_model_path):
            try:
                model_size_mb = round(os.path.getsize(os.path.realpath(found_model_path)) / (1024 * 1024), 1)
            except Exception:
                model_size_mb = 0.0
        _STATIC_HW_CACHE["model_size_mb"] = model_size_mb
        _STATIC_HW_CACHE["model_size_ts"] = now

    disk_total_gb = 100.0
    disk_free_gb = 50.0
    disk_used_gb = 50.0
    disk_percent = 50.0
    try:
        du = shutil.disk_usage(backend_dir)
        disk_total_gb = round(du.total / (1024**3), 2)
        disk_used_gb = round(du.used / (1024**3), 2)
        disk_free_gb = round(du.free / (1024**3), 2)
        disk_percent = round((du.used / du.total) * 100, 1)
    except Exception:
        pass

    proj_cache_ts = float(_STATIC_HW_CACHE.get("project_size_ts") or 0.0)
    if fast and "project_size_mb" in _STATIC_HW_CACHE and (now - proj_cache_ts) < 20.0:
        project_size_mb = _STATIC_HW_CACHE["project_size_mb"]
    else:
        project_size_mb = get_project_folder_size(backend_dir)
        _STATIC_HW_CACHE["project_size_mb"] = project_size_mb
        _STATIC_HW_CACHE["project_size_ts"] = now

    cpu_cores = os.cpu_count() or 4
    cpu_percent = 0.0
    if HAS_PSUTIL:
        try:
            _prime_cpu_sampler()
            sampled_pct = psutil.cpu_percent(interval=None)
            if sampled_pct == 0.0 and hasattr(os, "getloadavg"):
                load1 = os.getloadavg()[0]
                if load1 > 0.05:
                    sampled_pct = min(100.0, (load1 / cpu_cores) * 100.0)
            cpu_percent = round(sampled_pct, 1)
        except Exception:
            cpu_percent = 0.0
    elif hasattr(os, "getloadavg"):
        try:
            load = os.getloadavg()[0]
            cpu_percent = round(min(100.0, (load / cpu_cores) * 100), 1)
        except Exception:
            pass

    cpu_temp_c = None
    if HAS_PSUTIL and not fast:
        try:
            temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
            if temps:
                for _, entries in temps.items():
                    if entries:
                        cpu_temp_c = round(entries[0].current, 1)
                        break
        except Exception:
            pass

    battery_percent = 100
    is_plugged_in = True
    battery_status_text = "Quvvat manbaiga ulangan (100%)"

    if HAS_PSUTIL and hasattr(psutil, "sensors_battery"):
        try:
            b = psutil.sensors_battery()
            if b is not None:
                battery_percent = round(b.percent, 1)
                is_plugged_in = b.power_plugged if b.power_plugged is not None else True
                battery_status_text = (
                    f"Tarmoqqa ulangan ({battery_percent}%)"
                    if is_plugged_in
                    else f"Batareyada ({battery_percent}%)"
                )
        except Exception:
            pass
    else:
        try:
            cap_file = "/sys/class/power_supply/BAT0/capacity"
            if os.path.exists(cap_file):
                with open(cap_file, encoding="utf-8", errors="ignore") as f:
                    battery_percent = int(f.read().strip())
                status_file = "/sys/class/power_supply/BAT0/status"
                is_plugged_in = True
                if os.path.exists(status_file):
                    with open(status_file, encoding="utf-8", errors="ignore") as f:
                        st = f.read().strip().lower()
                        is_plugged_in = "discharging" not in st
                battery_status_text = (
                    f"{'Tarmoqqa ulangan' if is_plugged_in else 'Batareyada'} ({battery_percent}%)"
                )
        except Exception:
            pass

    cpu_isa = get_cpu_isa_label()
    gpu_block = _probe_nvidia_gpu(cpu_isa, cpu_cores, force_refresh=not fast)

    if cpu_percent > 88.0:
        cpu_status = "red"
        cpu_text = f"Yuqori yuklama ({cpu_percent}%)"
    elif cpu_percent > 68.0:
        cpu_status = "yellow"
        cpu_text = f"O'rtacha yuklama ({cpu_percent}%)"
    else:
        cpu_status = "green"
        cpu_text = f"Barqaror ({cpu_percent}%)"

    if ram_percent > 94.0 or free_ram_gb < 0.55:
        ram_status = "red"
        ram_text = f"Xotira kritik ({ram_percent}%, bo'sh: {free_ram_gb} GB)"
    elif ram_percent > 88.0 or free_ram_gb < 1.1:
        ram_status = "yellow"
        ram_text = f"Xotira to'lmoqda ({ram_percent}%, bo'sh: {free_ram_gb} GB)"
    else:
        ram_status = "green"
        ram_text = f"Yetarli bo'sh joy ({ram_percent}%, bo'sh: {free_ram_gb} GB)"

    if not is_plugged_in and battery_percent < 18:
        bat_status = "red"
        bat_text = f"Zaryad kritik ({battery_percent}%, zaryadkaga ulang!)"
    elif not is_plugged_in and battery_percent < 30:
        bat_status = "yellow"
        bat_text = f"Zaryad kamaymoqda ({battery_percent}%)"
    else:
        bat_status = "green"
        bat_text = battery_status_text

    if disk_free_gb < 1.5:
        disk_status = "red"
        disk_text = f"Disk to'lgan (Bo'sh joy: {disk_free_gb} GB)"
    elif disk_free_gb < 5.0:
        disk_status = "yellow"
        disk_text = f"Disk to'lmoqda (Bo'sh joy: {disk_free_gb} GB)"
    else:
        disk_status = "green"
        disk_text = f"Yetarli joy (Bo'sh: {disk_free_gb} GB / {disk_total_gb} GB)"

    runtime_threads = active_threads if active_threads and active_threads > 0 else min(4, cpu_cores)
    statuses = [cpu_status, ram_status, bat_status, disk_status]
    if "red" in statuses:
        overall_health = "red"
        governor_mode = "eco_guard"
        max_tokens_allowed = min(ctx_size // 4, 1024)
        threads_allowed = max(1, min(runtime_threads, max(1, cpu_cores // 2)))
        governor_desc = (
            "Yuklama chegaraga yaqin: xotira va CPU barqarorligini saqlash uchun "
            "adaptiv token byudjeti va oqimlar ixchamlashtirildi."
        )
    elif "yellow" in statuses:
        overall_health = "yellow"
        governor_mode = "balanced"
        max_tokens_allowed = min(ctx_size // 2, 1600)
        threads_allowed = runtime_threads
        governor_desc = (
            "Muvozanatli rejim: resurslar o'rtacha yuklamada, "
            "javob tezligi va chuqurligi optimal ushlab turiladi."
        )
    else:
        overall_health = "green"
        governor_mode = "full_performance"
        max_tokens_allowed = min(ctx_size - 1024, 2200)
        threads_allowed = runtime_threads
        governor_desc = (
            "Optimal quvvat rejimi: barcha resurslar yetarli, "
            f"Qwen3.5-2B {runtime_threads} yadroda to'liq ctx={ctx_size} bilan ishlayapti."
        )

    payload = {
        "overall_health": overall_health,
        "governor_mode": governor_mode,
        "governor_desc": governor_desc,
        "max_tokens_allowed": max_tokens_allowed,
        "threads_allowed": threads_allowed,
        "cpu": {
            "percent": cpu_percent,
            "cores": cpu_cores,
            "status": cpu_status,
            "text": cpu_text,
            "temp": f"{cpu_temp_c}°C" if cpu_temp_c else "Normal / Salqin",
        },
        "ram": {
            "total_gb": total_ram_gb,
            "used_gb": used_ram_gb,
            "free_gb": free_ram_gb,
            "percent": ram_percent,
            "status": ram_status,
            "text": ram_text,
            "app_ram_mb": app_ram_mb,
        },
        "battery": {
            "percent": battery_percent,
            "is_plugged": is_plugged_in,
            "status": bat_status,
            "text": bat_text,
        },
        "disk": {
            "total_gb": disk_total_gb,
            "used_gb": disk_used_gb,
            "free_gb": disk_free_gb,
            "percent": disk_percent,
            "status": disk_status,
            "text": disk_text,
            "model_size_mb": model_size_mb,
            "project_size_mb": project_size_mb,
        },
        "gpu": gpu_block,
        "os_info": f"{platform.system()} {platform.release()} ({platform.machine()})",
    }

    with _DIAG_CACHE_LOCK:
        _LAST_DIAG_RESULT = copy.deepcopy(payload)
        _LAST_DIAG_TS = now
    return payload


def get_lightweight_governor_hint(ctx_size: int = 8192) -> Dict[str, Any]:
    """
    Chat issiq yo'li (hot path) uchun 0.05ms ichida faqat RAM bosimini tekshiradi
    (disk walk, HF kesh yoki GPU/batareya so'rovlarisiz).
    """
    total_ram_gb = 12.0
    free_ram_gb = 4.0
    ram_percent = 50.0
    if HAS_PSUTIL:
        try:
            vm = psutil.virtual_memory()
            total_ram_gb = round(vm.total / (1024**3), 2)
            free_ram_gb = round(vm.available / (1024**3), 2)
            ram_percent = round(vm.percent, 1)
        except Exception:
            pass
    is_critical = ram_percent > 94.0 or free_ram_gb < 0.55
    return {
        "governor_mode": "eco_guard" if is_critical else "full_performance",
        "max_tokens_allowed": min(ctx_size // 4, 1024) if is_critical else None,
        "total_ram_gb": total_ram_gb,
        "free_ram_gb": free_ram_gb,
        "ram_percent": ram_percent,
    }
