"""Extended, public-safe hardware inventory and telemetry for Phonon benchmarks.

Collects GPU, CPU, RAM and system details without root. Any value that cannot be
read is recorded as "unknown"; nothing is guessed. Hostnames, serial numbers,
usernames, MAC addresses and file paths are never recorded.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Tiny C helper compiled on the fly: multi-threaded RAM copy/read bandwidth and,
# when the CUDA runtime headers are available, pinned host<->device bandwidth.
_HELPER_C = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int g_nthr; static size_t g_bytes; static double g_secs; static int g_mode;
static double g_res[512]; static int g_cpus[512];
static void *worker(void *arg){
  int id=(int)(intptr_t)arg;
  if(g_cpus[id]>=0){cpu_set_t s;CPU_ZERO(&s);CPU_SET(g_cpus[id],&s);pthread_setaffinity_np(pthread_self(),sizeof(s),&s);}
  size_t n=g_bytes; uint64_t *a=NULL,*b=NULL;
  if(posix_memalign((void**)&a,64,n)||posix_memalign((void**)&b,64,n)){g_res[id]=-1;return NULL;}
  for(size_t i=0;i<n/8;i++){a[i]=i*2654435761u+id;b[i]=i;}
  double t0=now_s(),el; uint64_t it=0,sum=0;
  do{
    if(g_mode==0){memcpy(b,a,n); ((volatile uint64_t *)b)[it % (n/8)] += 1;}
    else{const uint64_t *p=a;size_t m=n/8;for(size_t i=0;i<m;i+=8){sum+=p[i]+p[i+1]+p[i+2]+p[i+3]+p[i+4]+p[i+5]+p[i+6]+p[i+7];}}
    it++; el=now_s()-t0;
  }while(el<g_secs);
  g_res[id]=(double)it*(double)n/el/1e9;
  if(sum==42)fprintf(stderr," ");
  free(a);free(b);return NULL;
}
static void list_add(int c){for(int i=0;i<g_nthr;i++)if(g_cpus[i]==c)return; if(g_nthr<512)g_cpus[g_nthr++]=c;}
static void pick_cpus(void){
  cpu_set_t allowed;CPU_ZERO(&allowed);
  if(sched_getaffinity(0,sizeof(allowed),&allowed)!=0){g_nthr=0;return;}
  int cores_first[CPU_SETSIZE];int nc=0;
  for(int c=0;c<CPU_SETSIZE;c++){
    if(!CPU_ISSET(c,&allowed))continue;
    char path[128];snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",c);
    FILE *f=fopen(path,"r");int first=c;
    if(f){if(fscanf(f,"%d",&first)!=1)first=c;fclose(f);}
    int seen=0;for(int i=0;i<nc;i++)if(cores_first[i]==first)seen=1;
    if(!seen){cores_first[nc++]=first;list_add(c);}
  }
  for(int c=0;c<CPU_SETSIZE;c++)if(CPU_ISSET(c,&allowed))list_add(c);
}
int main(int argc,char**argv){
  if(argc<2){return 2;}
  if(strcmp(argv[1],"ram")==0){
    g_secs=argc>2?atof(argv[2]):1.5;
    g_bytes=(size_t)(argc>3?atoi(argv[3]):256)*1024*1024;
    g_mode=(argc>4&&strcmp(argv[4],"read")==0)?1:0;
    g_nthr=0;pick_cpus();
    if(g_nthr==0){g_nthr=4;for(int i=0;i<4;i++)g_cpus[i]=-1;}
    pthread_t th[512];
    for(int i=0;i<g_nthr;i++)pthread_create(&th[i],NULL,worker,(void*)(intptr_t)i);
    for(int i=0;i<g_nthr;i++)pthread_join(th[i],NULL);
    double tot=0;int bad=0;
    for(int i=0;i<g_nthr;i++){if(g_res[i]<0)bad=1;tot+=g_res[i];}
    if(bad){printf("{\"error\":\"alloc\"}\n");return 1;}
    printf("{\"threads\":%d,\"buffer_mib\":%zu,\"gb_s\":%.2f}\n",g_nthr,g_bytes/1024/1024,tot);
    return 0;
  }
#ifdef USE_CUDA
  if(strcmp(argv[1],"pcie")==0){
    size_t n=(size_t)(argc>2?atoi(argv[2]):256)*1024*1024; int reps=argc>3?atoi(argv[3]):8;
    void *h=NULL,*d=NULL;
    if(cudaMallocHost(&h,n)!=cudaSuccess||cudaMalloc(&d,n)!=cudaSuccess){printf("{\"error\":\"cuda alloc\"}\n");return 1;}
    memset(h,1,n);
    cudaMemcpy(d,h,n,cudaMemcpyHostToDevice);cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost);cudaDeviceSynchronize();
    double best_h2d=1e9,best_d2h=1e9;
    for(int r=0;r<reps;r++){double t0=now_s();cudaMemcpy(d,h,n,cudaMemcpyHostToDevice);cudaDeviceSynchronize();double e=now_s()-t0;if(e<best_h2d)best_h2d=e;}
    for(int r=0;r<reps;r++){double t0=now_s();cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost);cudaDeviceSynchronize();double e=now_s()-t0;if(e<best_d2h)best_d2h=e;}
    int drv=0,rt=0;cudaDriverGetVersion(&drv);cudaRuntimeGetVersion(&rt);
    printf("{\"buffer_mib\":%zu,\"h2d_gb_s\":%.2f,\"d2h_gb_s\":%.2f,\"cuda_driver_version\":%d,\"cuda_runtime_version\":%d}\n",n/1024/1024,(double)n/best_h2d/1e9,(double)n/best_d2h/1e9,drv,rt);
    cudaFreeHost(h);cudaFree(d);
    return 0;
  }
#endif
  return 2;
}
"""


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL)
    except Exception:
        return None


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group(0)) if m else None


def _smi(fields: list[str]) -> list[str] | None:
    out = _run(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return None
    return [p.strip() for p in out.strip().splitlines()[0].split(",")]


def _ok(v: str | None) -> bool:
    return v is not None and v != "" and not v.startswith("[") and v.upper() != "N/A"


# ---------------------------------------------------------------- GPU

def gpu_details() -> dict[str, Any]:
    d: dict[str, Any] = {
        "compute_capability": UNKNOWN,
        "max_sm_clock_mhz": UNKNOWN,
        "max_memory_clock_mhz": UNKNOWN,
        "power_limit_w": UNKNOWN,
    }
    vals = _smi(["compute_cap", "clocks.max.sm", "clocks.max.memory", "power.limit"])
    if vals and len(vals) >= 4:
        if _ok(vals[0]):
            d["compute_capability"] = vals[0]
        for key, v in (("max_sm_clock_mhz", vals[1]), ("max_memory_clock_mhz", vals[2]), ("power_limit_w", vals[3])):
            n = _num(v) if _ok(v) else None
            if n is not None:
                d[key] = round(n, 1) if key == "power_limit_w" else int(n)
    return d


def pcie_link_now() -> str:
    vals = _smi(["pcie.link.gen.current", "pcie.link.width.current"])
    if vals and len(vals) >= 2 and vals[0].isdigit() and vals[1].isdigit():
        return f"Gen{vals[0]} x{vals[1]}"
    return UNKNOWN


_THROTTLE_BITS = [
    (0x1, "gpu_idle"),
    (0x2, "applications_clocks_setting"),
    (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"),
    (0x10, "sync_boost"),
    (0x20, "sw_thermal_slowdown"),
    (0x40, "hw_thermal_slowdown"),
    (0x80, "hw_power_brake_slowdown"),
    (0x100, "display_clock_setting"),
    (0x200, "board_limit"),
    (0x400, "reliability"),
]


class GpuTelemetry:
    """Samples nvidia-smi about once per second in a background thread."""

    FIELDS = [
        "power.draw",
        "temperature.gpu",
        "clocks.current.sm",
        "clocks.current.memory",
        "utilization.gpu",
        "pcie.link.gen.current",
        "pcie.link.width.current",
        "clocks_event_reasons.active",
    ]

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        vals = _smi(self.FIELDS)
        if not vals or len(vals) < len(self.FIELDS):
            # Older drivers use the clocks_throttle_reasons.* names.
            fields = self.FIELDS[:-1] + ["clocks_throttle_reasons.active"]
            vals = _smi(fields)
            if not vals or len(vals) < len(fields):
                return
        s: dict[str, Any] = {}
        for key, v in zip(("power", "temp", "sm", "mem", "util", "gen", "width"), vals[:7]):
            s[key] = _num(v) if _ok(v) else None
        try:
            s["reasons"] = int(vals[7], 16) if vals[7].lower().startswith("0x") else None
        except ValueError:
            s["reasons"] = None
        self.samples.append(s)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuTelemetry":
        self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "samples": len(self.samples),
            "interval_s": self.interval_s,
            "power_avg_w": UNKNOWN,
            "power_peak_w": UNKNOWN,
            "temp_max_c": UNKNOWN,
            "sm_clock_median_mhz": UNKNOWN,
            "memory_clock_median_mhz": UNKNOWN,
            "throttle_reasons_other_than_idle": UNKNOWN,
            "pcie_link_under_load": UNKNOWN,
        }
        sm = self.samples
        if not sm:
            return out
        # Prefer samples while the GPU was busy; fall back to all samples.
        busy = [s for s in sm if (s.get("util") or 0) >= 50]
        use = busy or sm
        pw = [s["power"] for s in use if s.get("power") is not None]
        if pw:
            out["power_avg_w"] = round(sum(pw) / len(pw), 1)
            out["power_peak_w"] = round(max(pw), 1)
        tp = [s["temp"] for s in sm if s.get("temp") is not None]
        if tp:
            out["temp_max_c"] = round(max(tp), 1)
        for key, name in (("sm", "sm_clock_median_mhz"), ("mem", "memory_clock_median_mhz")):
            cl = [s[key] for s in use if s.get(key) is not None]
            if cl:
                out[name] = int(statistics.median(cl))
        masks = [s["reasons"] for s in use if s.get("reasons") is not None]
        if masks:
            seen: list[str] = []
            allmask = 0
            for m in masks:
                allmask |= m
            known = 0
            for bit, name in _THROTTLE_BITS:
                known |= bit
                if bit != 0x1 and (allmask & bit):
                    seen.append(name)
            extra = allmask & ~known & ~0x1
            if extra:
                seen.append(f"other(0x{extra:x})")
            out["throttle_reasons_other_than_idle"] = seen
        links = [f"Gen{int(s['gen'])} x{int(s['width'])}" for s in busy if s.get("gen") and s.get("width")]
        if links:
            out["pcie_link_under_load"] = statistics.mode(links)
        return out


# ---------------------------------------------------------------- CPU

def cpu_details() -> dict[str, Any]:
    d: dict[str, Any] = {
        "physical_cores": UNKNOWN,
        "threads": os.cpu_count() or UNKNOWN,
        "max_boost_mhz": UNKNOWN,
        "l3_cache": UNKNOWN,
        "avx2": UNKNOWN,
        "avx512": UNKNOWN,
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        pairs = set()
        phys = core = None
        for line in cpuinfo.splitlines() + [""]:
            if line.startswith("physical id"):
                phys = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core = line.split(":", 1)[1].strip()
            elif not line.strip():
                if core is not None:
                    pairs.add((phys, core))
                phys = core = None
        if pairs:
            d["physical_cores"] = len(pairs)
        m = re.search(r"^flags\s*:\s*(.+)$", cpuinfo, re.M) or re.search(r"^Features\s*:\s*(.+)$", cpuinfo, re.M)
        if m:
            flags = set(m.group(1).split())
            d["avx2"] = "avx2" in flags
            d["avx512"] = any(f.startswith("avx512") for f in flags)
    except Exception:
        pass
    boosts = []
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/cpuinfo_max_freq"):
        try:
            boosts.append(int(p.read_text().strip()) / 1000.0)
        except Exception:
            pass
    if not boosts:
        out = _run(["lscpu"])
        m = re.search(r"CPU max MHz:\s*([\d.]+)", out or "")
        if m:
            boosts.append(float(m.group(1)))
    if boosts:
        d["max_boost_mhz"] = int(round(max(boosts)))
    try:
        for idx in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
            if (idx / "level").read_text().strip() == "3":
                sz = (idx / "size").read_text().strip()
                kib = int(sz[:-1]) if sz.endswith("K") and sz[:-1].isdigit() else None
                if kib is not None and kib % 1024 == 0:
                    d["l3_cache"] = f"{kib // 1024} MiB"
                else:
                    d["l3_cache"] = sz.replace("K", " KiB") if sz.endswith("K") else sz.replace("M", " MiB")
                break
    except Exception:
        pass
    return d


# ---------------------------------------------------------------- RAM

def _parse_inxi_memory(out: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    types, speeds, chans, dimms = set(), set(), set(), 0
    for line in out.splitlines():
        s = line.strip()
        if not s.startswith("Device-"):
            continue
        if re.search(r"no module installed", s, re.I):
            continue
        m_size = re.search(r"\bsize:\s*([\d.]+\s*[GMT]i?B)", s, re.I)
        if not m_size:
            continue
        dimms += 1
        m_type = re.search(r"\btype:\s*(LPDDR\d\w?|DDR\d)\b", s, re.I)
        if m_type:
            types.add(m_type.group(1).upper())
        m_spd = re.search(r"\bspeed:\s*(\d+)\s*MT/s", s, re.I)
        if m_spd:
            speeds.add(int(m_spd.group(1)))
        head = s.split(" type:")[0]
        m_ch = re.search(r"(Controller\d+-Channel[A-Za-z0-9]+)", head) or re.search(r"(Channel[A-Za-z0-9]+)", head)
        if m_ch:
            chans.add(m_ch.group(1))
    if dimms:
        res["populated_dimms"] = dimms
    if types:
        res["type"] = "/".join(sorted(types))
    if speeds:
        res["speed_mt_s"] = max(speeds)
    if chans:
        res["channels"] = len(chans)
    return res


def _parse_dmidecode_memory(out: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    types, speeds, chans, dimms = set(), set(), set(), 0
    blocks = re.split(r"^Memory Device\s*$", out, flags=re.M)[1:]
    for b in blocks:
        m_size = re.search(r"^\s*Size:\s*(\d+)\s*([MG]B)", b, re.M)
        if not m_size:
            continue
        dimms += 1
        m_type = re.search(r"^\s*Type:\s*(LPDDR\d\w?|DDR\d)\b", b, re.M)
        if m_type:
            types.add(m_type.group(1).upper())
        m_spd = re.search(r"^\s*Configured Memory Speed:\s*(\d+)\s*MT/s", b, re.M) or re.search(r"^\s*Speed:\s*(\d+)\s*MT/s", b, re.M)
        if m_spd:
            speeds.add(int(m_spd.group(1)))
        loc = " ".join(re.findall(r"^\s*(?:Bank Locator|Locator):\s*(.+)$", b, re.M))
        m_ch = re.search(r"(Controller\d+-Channel[A-Za-z0-9]+)", loc) or re.search(r"(Channel[A-Za-z0-9]+)", loc)
        if m_ch:
            chans.add(m_ch.group(1))
    if dimms:
        res["populated_dimms"] = dimms
    if types:
        res["type"] = "/".join(sorted(types))
    if speeds:
        res["speed_mt_s"] = max(speeds)
    if chans:
        res["channels"] = len(chans)
    return res


def ram_details() -> dict[str, Any]:
    d: dict[str, Any] = {
        "type": UNKNOWN,
        "speed_mt_s": UNKNOWN,
        "populated_dimms": UNKNOWN,
        "channels": UNKNOWN,
        "channels_source": UNKNOWN,
    }
    parsed: dict[str, Any] = {}
    src = None
    out = _run(["inxi", "-m", "-c", "0"]) if shutil.which("inxi") else None
    if out:
        parsed = _parse_inxi_memory(out)
        src = "inxi"
    if (not parsed or "channels" not in parsed) and shutil.which("dmidecode"):
        out2 = _run(["dmidecode", "-t", "17"])  # only works without sudo if permitted
        if out2:
            p2 = _parse_dmidecode_memory(out2)
            if p2:
                for k, v in p2.items():
                    parsed.setdefault(k, v)
                src = src if src and "channels" in parsed and "channels" not in p2 else "dmidecode"
    for k in ("type", "speed_mt_s", "populated_dimms", "channels"):
        if k in parsed:
            d[k] = parsed[k]
    if "channels" in parsed:
        d["channels_source"] = src or UNKNOWN
    return d


# ---------------------------------------------------------------- System

def _base_block(dev: str) -> str:
    name = Path(dev).name
    m = re.match(r"(nvme\d+n\d+)p\d+$", name) or re.match(r"(mmcblk\d+)p\d+$", name)
    if m:
        return m.group(1)
    m = re.match(r"([a-z]+)\d+$", name)
    if m and (Path("/sys/block") / m.group(1)).exists():
        return m.group(1)
    return name


def storage_type_for(path: Path) -> str:
    try:
        real = Path(os.path.realpath(path))
        dev = real.stat().st_dev
        major, minor = os.major(dev), os.minor(dev)
        sysdev = Path(f"/sys/dev/block/{major}:{minor}")
        if not sysdev.exists():
            return UNKNOWN
        name = sysdev.resolve().name
        # Walk through partitions and stacked devices (dm, md) to the underlying disk(s).
        if (sysdev / "partition").exists():
            name = sysdev.resolve().parent.name
        stack = [name]
        disks: list[str] = []
        while stack:
            n = stack.pop()
            slaves = list((Path("/sys/block") / n / "slaves").glob("*")) if (Path("/sys/block") / n / "slaves").is_dir() else []
            if slaves:
                for s in slaves:
                    sn = s.name
                    sp = Path("/sys/block") / sn
                    if not sp.exists() and (Path("/sys/class/block") / sn / "partition").exists():
                        sn = (Path("/sys/class/block") / sn).resolve().parent.name
                    stack.append(sn)
            else:
                disks.append(n)
        kinds = set()
        for n in disks:
            base = Path("/sys/block") / n
            if n.startswith("nvme"):
                kinds.add("NVMe")
                continue
            if n.startswith(("zram", "ram", "loop")):
                kinds.add("virtual")
                continue
            rota = None
            try:
                rota = (base / "queue/rotational").read_text().strip()
            except Exception:
                pass
            subsys = ""
            try:
                subsys = os.path.realpath(base / "device/subsystem")
            except Exception:
                pass
            if rota == "1":
                kinds.add("HDD")
            elif rota == "0":
                kinds.add("SSD")
            elif "usb" in subsys:
                kinds.add("USB")
        if not kinds:
            return UNKNOWN
        return "/".join(sorted(kinds))
    except Exception:
        return UNKNOWN


def _cuda_version_str(v: int) -> str:
    return f"{v // 1000}.{(v % 1000) // 10}"


def system_details(model_path: Path | None, cuda_versions: dict[str, int] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "distro": UNKNOWN,
        "kernel": platform.release() or UNKNOWN,
        "phonon_version": UNKNOWN,
        "git_commit": UNKNOWN,
        "cuda_driver": UNKNOWN,
        "cuda_runtime": UNKNOWN,
        "model_storage": UNKNOWN,
    }
    try:
        m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?$', Path("/etc/os-release").read_text(), re.M)
        if m:
            d["distro"] = m.group(1).strip()
    except Exception:
        pass
    try:
        m = re.search(r'^version\s*=\s*"([^"]+)"', (REPO_ROOT / "Cargo.toml").read_text(), re.M)
        if m:
            d["phonon_version"] = m.group(1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=9", "HEAD"], cwd=REPO_ROOT, text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
        if out:
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
            d["git_commit"] = out + ("-dirty" if dirty else "")
    except Exception:
        pass
    if cuda_versions:
        if cuda_versions.get("cuda_driver_version"):
            d["cuda_driver"] = _cuda_version_str(cuda_versions["cuda_driver_version"])
        if cuda_versions.get("cuda_runtime_version"):
            d["cuda_runtime"] = _cuda_version_str(cuda_versions["cuda_runtime_version"])
    if d["cuda_driver"] == UNKNOWN:
        out = _run(["nvidia-smi"])
        m = re.search(r"CUDA Version:\s*([\d.]+)", out or "")
        if m:
            d["cuda_driver"] = m.group(1)
    if d["cuda_runtime"] == UNKNOWN:
        out = _run(["nvcc", "--version"])
        m = re.search(r"release\s+([\d.]+)", out or "")
        if m:
            d["cuda_runtime"] = m.group(1)
    if model_path is not None:
        d["model_storage"] = storage_type_for(Path(model_path))
    return d


# ---------------------------------------------------------------- Bandwidth tests

def _cuda_include_dirs() -> list[str]:
    dirs = []
    nvcc = shutil.which("nvcc")
    if nvcc:
        dirs.append(str(Path(nvcc).resolve().parent.parent / "include"))
    for c in ("/usr/local/cuda/include", "/opt/cuda/include", "/usr/include"):
        dirs.append(c)
    return [d for d in dict.fromkeys(dirs) if (Path(d) / "cuda_runtime.h").is_file()]


def _cuda_lib_dirs() -> list[str]:
    dirs = []
    for inc in _cuda_include_dirs():
        root = Path(inc).parent
        for sub in ("lib64", "lib", "lib/x86_64-linux-gnu"):
            if (root / sub).is_dir():
                dirs.append(str(root / sub))
    for c in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"):
        dirs.append(c)
    return list(dict.fromkeys(dirs))


def _mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def run_bandwidth_tests() -> dict[str, Any]:
    """Run short RAM and pinned PCIe bandwidth tests. Returns results plus CUDA versions."""
    res: dict[str, Any] = {
        "ram_copy_gb_s": UNKNOWN,
        "ram_read_gb_s": UNKNOWN,
        "ram_test_threads": UNKNOWN,
        "ram_test_buffer_mib": UNKNOWN,
        "pcie_h2d_pinned_gb_s": UNKNOWN,
        "pcie_d2h_pinned_gb_s": UNKNOWN,
        "pcie_link_during_transfer": UNKNOWN,
    }
    versions: dict[str, int] = {}
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        res["note"] = "no C compiler found"
        return {"bandwidth": res, "cuda_versions": versions}
    with tempfile.TemporaryDirectory(prefix="phonon-hwinfo-") as td:
        src = Path(td) / "hwinfo.c"
        src.write_text(_HELPER_C)
        ram_bin = Path(td) / "ram"
        ok = subprocess.run([cc, "-O2", "-pthread", str(src), "-o", str(ram_bin)], capture_output=True, timeout=120).returncode == 0
        if ok:
            nthr = os.cpu_count() or 4
            avail = _mem_available_gib()
            buf = 256 if avail > nthr * 0.5 * 2 + 4 else (64 if avail > nthr * 0.125 * 2 + 4 else 32)
            for mode, key in (("copy", "ram_copy_gb_s"), ("read", "ram_read_gb_s")):
                try:
                    out = subprocess.check_output([str(ram_bin), "ram", "1.5", str(buf), mode], text=True, timeout=60)
                    j = json.loads(out.strip().splitlines()[-1])
                    res[key] = j["gb_s"]
                    res["ram_test_threads"] = j["threads"]
                    res["ram_test_buffer_mib"] = j["buffer_mib"]
                except Exception:
                    pass
        pcie_bin = Path(td) / "pcie"
        built = False
        for inc in _cuda_include_dirs():
            cmd = [cc, "-O2", "-pthread", "-DUSE_CUDA", str(src), "-o", str(pcie_bin), f"-I{inc}"]
            for lib in _cuda_lib_dirs():
                cmd.append(f"-L{lib}")
            cmd += ["-lcudart"]
            if subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0:
                built = True
                break
        if built:
            link_seen: list[str] = []
            stop = threading.Event()

            def poll() -> None:
                while not stop.is_set():
                    link_seen.append(pcie_link_now())
                    time.sleep(0.1)

            t = threading.Thread(target=poll, daemon=True)
            t.start()
            try:
                out = subprocess.check_output([str(pcie_bin), "pcie", "256", "8"], text=True, timeout=120)
                j = json.loads(out.strip().splitlines()[-1])
                res["pcie_h2d_pinned_gb_s"] = j["h2d_gb_s"]
                res["pcie_d2h_pinned_gb_s"] = j["d2h_gb_s"]
                versions = {k: j[k] for k in ("cuda_driver_version", "cuda_runtime_version") if k in j}
            except Exception:
                pass
            finally:
                stop.set()
                t.join(timeout=5)
            links = [x for x in link_seen if x != UNKNOWN]
            if links:
                # Highest generation/width observed while transfers were running.
                res["pcie_link_during_transfer"] = max(links, key=lambda s: tuple(int(x) for x in re.findall(r"\d+", s)))
        else:
            res["note"] = "CUDA runtime headers not found; PCIe bandwidth not measured"
    return {"bandwidth": res, "cuda_versions": versions}


def collect_details(model_path: Path | None, bandwidth: bool = True) -> dict[str, Any]:
    bw = run_bandwidth_tests() if bandwidth else {"bandwidth": {}, "cuda_versions": {}}
    details = {
        "gpu": gpu_details(),
        "cpu": cpu_details(),
        "ram": ram_details(),
        "bandwidth": bw["bandwidth"],
        "system": system_details(model_path, bw["cuda_versions"]),
    }
    return details
