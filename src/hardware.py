from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import ctypes
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cupy_cache"))


def _run(cmd: list[str], timeout: int = 15) -> dict:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:  # pragma: no cover - hardware dependent
        return {"cmd": cmd, "error": repr(exc)}


def _powershell(script: str) -> dict:
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        return {"error": "PowerShell not found"}
    return _run([exe, "-NoProfile", "-Command", script])


def _parse_nvidia_smi_query(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            rows.append(
                {
                    "name": parts[0],
                    "memory_total_mib": _to_number(parts[1]),
                    "driver_version": parts[2],
                    "vbios_version": parts[3],
                }
            )
    return rows


def _to_number(value: str):
    match = re.search(r"[-+]?\d+(\.\d+)?", value or "")
    if not match:
        return None
    number = float(match.group(0))
    return int(number) if number.is_integer() else number


def _module_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def _windows_total_ram() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys)
    except Exception:
        return None
    return None


def _windows_cpu_name() -> str | None:
    if platform.system() != "Windows":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        return None


def _windows_physical_cores() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        RelationProcessorCore = 0
        kernel32 = ctypes.windll.kernel32
        needed = ctypes.c_ulong(0)
        kernel32.GetLogicalProcessorInformation(None, ctypes.byref(needed))
        buf = ctypes.create_string_buffer(needed.value)
        if not kernel32.GetLogicalProcessorInformation(ctypes.byref(buf), ctypes.byref(needed)):
            return None

        class CACHE_DESCRIPTOR(ctypes.Structure):
            _fields_ = [
                ("Level", ctypes.c_byte),
                ("Associativity", ctypes.c_byte),
                ("LineSize", ctypes.c_ushort),
                ("Size", ctypes.c_ulong),
                ("Type", ctypes.c_int),
            ]

        class SYSTEM_LOGICAL_PROCESSOR_INFORMATION_UNION(ctypes.Union):
            _fields_ = [
                ("ProcessorCore", ctypes.c_byte * 1),
                ("NumaNode", ctypes.c_ulong),
                ("Cache", CACHE_DESCRIPTOR),
                ("Reserved", ctypes.c_ulonglong * 2),
            ]

        class SYSTEM_LOGICAL_PROCESSOR_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", ctypes.c_int),
                ("u", SYSTEM_LOGICAL_PROCESSOR_INFORMATION_UNION),
            ]

        item_size = ctypes.sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION)
        count = needed.value // item_size
        array_type = SYSTEM_LOGICAL_PROCESSOR_INFORMATION * count
        infos = ctypes.cast(buf, ctypes.POINTER(array_type)).contents
        return sum(1 for info in infos if info.Relationship == RelationProcessorCore)
    except Exception:
        return None


def _parse_cuda_from_smi_table(text: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9.]+)", text or "")
    return match.group(1) if match else None


def _cuda_backend_status() -> dict:
    status = {
        "cupy": {"available": False, "version": None, "cuda_runtime": None, "error": None},
        "torch": {"available": False, "version": None, "cuda_available": False, "cuda_version": None, "error": None},
    }
    try:
        import cupy as cp  # type: ignore

        status["cupy"].update(
            {
                "available": True,
                "version": getattr(cp, "__version__", None),
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            }
        )
    except Exception as exc:
        status["cupy"]["error"] = repr(exc)
    try:
        import torch  # type: ignore

        status["torch"].update(
            {
                "available": True,
                "version": getattr(torch, "__version__", None),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": getattr(torch.version, "cuda", None),
            }
        )
    except Exception as exc:
        status["torch"]["error"] = repr(exc)
    return status


def detect_environment() -> dict:
    ps_cpu = _powershell(
        "Get-CimInstance Win32_Processor | "
        "Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"
    )
    ps_ram = _powershell(
        "Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | ConvertTo-Json"
    )
    ps_gpu = _powershell(
        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json"
    )
    ps_os = _powershell(
        "Get-CimInstance Win32_OperatingSystem | "
        "Select-Object Caption,Version,BuildNumber,OSArchitecture | ConvertTo-Json"
    )
    nvidia_table = _run(["nvidia-smi"])
    nvidia_query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,vbios_version",
            "--format=csv,noheader",
        ]
    )
    nvcc = _run(["nvcc", "--version"])
    env = {
        "detected_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "version_short": platform.python_version(),
        },
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu": {
            "model": _windows_cpu_name(),
            "model_from_platform": platform.processor(),
            "logical_count": os.cpu_count(),
            "physical_count": _windows_physical_cores(),
        },
        "ram": {"total_bytes": _windows_total_ram()},
        "gpu": {"nvidia_smi": _parse_nvidia_smi_query(nvidia_query.get("stdout", ""))},
        "cuda": {"driver_reported_cuda_version": _parse_cuda_from_smi_table(nvidia_table.get("stdout", "")), "nvidia_smi": nvidia_table, "nvidia_smi_query": nvidia_query, "nvcc": nvcc},
        "python_packages": {
            "numpy": _module_version("numpy"),
            "pandas": _module_version("pandas"),
            "cupy": _module_version("cupy"),
            "torch": _module_version("torch"),
            "numba": _module_version("numba"),
            "matplotlib": _module_version("matplotlib"),
        },
        "gpu_backends": _cuda_backend_status(),
        "raw_probes": {"powershell_cpu": ps_cpu, "powershell_ram": ps_ram, "powershell_gpu": ps_gpu, "powershell_os": ps_os},
    }
    for key, probe in [("cpu", ps_cpu), ("ram", ps_ram), ("gpu_wmi", ps_gpu), ("os_wmi", ps_os)]:
        text = probe.get("stdout")
        if text:
            try:
                env[f"wmi_{key}"] = json.loads(text)
            except json.JSONDecodeError:
                env[f"wmi_{key}"] = text
    try:
        cpu_data = env.get("wmi_cpu")
        if isinstance(cpu_data, dict):
            env["cpu"]["model"] = cpu_data.get("Name") or env["cpu"]["model"]
            env["cpu"]["physical_count"] = cpu_data.get("NumberOfCores")
            env["cpu"]["logical_count"] = cpu_data.get("NumberOfLogicalProcessors") or env["cpu"]["logical_count"]
        ram_data = env.get("wmi_ram")
        if isinstance(ram_data, dict):
            env["ram"]["total_bytes"] = int(ram_data.get("TotalPhysicalMemory")) or env["ram"]["total_bytes"]
    except Exception:
        pass
    for gpu in env["gpu"]["nvidia_smi"]:
        gpu["driver_reported_cuda_version"] = env["cuda"]["driver_reported_cuda_version"]
    return env


def write_environment(path: str | Path) -> dict:
    env = detect_environment()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")
    return env


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("environment.json")
    print(json.dumps(write_environment(output), indent=2, sort_keys=True))
