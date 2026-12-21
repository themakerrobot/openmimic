"""학습 탭의 메모리·시간 예상 — tools_policybench.py 실측값으로 계산합니다.

이 기기에서 `python tools_policybench.py` 를 돌린 결과(outputs/policybench_*.json, 예전 판이 남긴 .md 도 읽음)가 있으면
그 값을 먼저 쓰고, 없으면 아래 REF 참고 실측값을 씁니다.

- 모델 계산(forward·backward·옵티마이저)만 잰 값입니다. 실제 학습은 영상 읽기(디코딩) 시간이 더해집니다.
- 측정은 카메라 640x480 · 배치 8 기준입니다. 카메라 수는 잰 두 점(2대·3대) 사이를 직선으로 잇고, 배치는 비례로 어림합니다.
- GPU(CUDA·XPU) 메모리는 torch 최대 할당량(드라이버 몫 제외), CPU 는 프로세스 메모리 증가분(파이썬·lerobot 기본 몫 제외)입니다.
"""
import json
import os
import re
import sys
from pathlib import Path

BENCH_BATCH = 8
BENCH_HW = (480, 640)
BASE_GB = 0.8            # 파이썬·torch·lerobot 을 불러오는 몫 (CPU 측정에서 뺀 값 — POLICIES.md)
KINDS = ("cuda", "xpu", "cpu")
RESIZING = {"act2-dino", "smolvla"}     # 영상을 모델 안에서 줄여 넣는 변형 — 카메라 해상도에 메모리가 거의 안 묶임

# 참고 실측 — 장치 종류 → {(카메라 수, 관절 수): {변형: (s/step, 메모리 GB)}}. None 은 재지 않은 값.
# 출처: docs/POLICIES.md 의 '메모리 사용량 (실측)' · 'RTX 5090 실측' 표 (lerobot e40b58a · torch 2.11 · fp32 · 배치 8)
REF = {
    "cuda": {"label": "RTX 5090 실측", "name": "RTX 5090", "profiles": {
        (2, 6): {"act": (0.101, 3.68), "act2-dino": (0.070, 2.23), "act2-flow": (0.094, 3.50),
                 "diffusion": (0.167, 8.35), "smolvla": (0.130, 2.95)},
        (3, 12): {"act": (0.154, 5.68), "act2-dino": (0.101, 3.37), "act2-flow": (0.146, 5.50),
                  "diffusion": (0.220, 10.61), "smolvla": (0.175, 3.63)}}},
    # 실제 학습 기록 (양팔 · 카메라 3대 · ACT 5000 step, 영상 읽기 포함) — docs/WINDOWS_PORT.md 6번 항목. 메모리는 재지 않음
    "xpu": {"label": "Arc 140V 실제 학습 기록", "name": "Arc", "full": True, "profiles": {
        (3, 12): {"act": (2.3, None)}}},
    "cpu": {"label": "Xeon 4코어 CPU 실측", "name": "", "profiles": {
        (2, 6): {"act": (10.0, 5.2), "act2-dino": (None, 3.4), "act2-flow": (None, 4.7),
                 "diffusion": (None, 8.9), "smolvla": (None, 4.3)},
        (3, 12): {"act": (None, 7.9), "act2-dino": (None, 5.1), "act2-flow": (None, 7.5),
                  "diffusion": (None, 11.2), "smolvla": (None, 4.6)}}},
}


def variant(policy, opts=()):
    """학습 탭의 정책·선택지 → 측정 변형 이름, 근사 여부. ACT2 를 아무것도 안 켜면 ACT 와 같은 모델입니다."""
    opts = set(opts or ())
    if policy == "act2":
        if "dino" in opts:
            return "act2-dino", "flow" in opts          # DINOv2 + flow 는 재지 않아 DINOv2 값으로 어림
        if "flow" in opts:
            return "act2-flow", False
        return "act", False
    return policy, False


# ----------------------------------------------------------------------------- 이 기기 측정 결과 읽기
_MD_HEAD = re.compile(r"^# 정책별 학습 속도·메모리 — (\w+)[ \t]*(.*)$", re.M)
_MD_COND = re.compile(r"카메라 (\d+)대 (\d+)x(\d+) · 관절 (\d+) · 배치 (\d+)")
_MD_ROW = re.compile(r"^\| ([\w+-]+) \| [\d.]+M \| ([\d.]+) \| ([\d.]+) GB \|", re.M)


def _parse_md(text):
    h, c = _MD_HEAD.search(text), _MD_COND.search(text)
    if not h or not c or h.group(1) not in KINDS:
        return None
    rows = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in _MD_ROW.finditer(text)}
    return {"kind": h.group(1), "name": h.group(2).strip(), "cams": int(c.group(1)), "hw": (int(c.group(2)), int(c.group(3))),
            "dim": int(c.group(4)), "batch": int(c.group(5)), "rows": rows}


def _parse_json(text):
    d = json.loads(text)
    kind = d.get("device")
    if kind not in KINDS:
        return None
    h, w = (int(x) for x in str(d.get("size") or "480x640").lower().split("x"))
    rows = {r["variant"]: (float(r["step_s"]), float(r["mem_gb"])) for r in d.get("rows") or []
            if "step_s" in r and "mem_gb" in r}
    return {"kind": kind, "name": d.get("device_name") or "", "cams": int(d["cams"]), "hw": (h, w), "dim": int(d["dim"]),
            "batch": int(d["batch"]), "rows": rows}


def load_local(out_root):
    """outputs/policybench_*.json|md → 측정 묶음 목록 (최신 먼저). 같은 시각의 .json 과 .md 가 있으면 .json 만."""
    out_root = Path(out_root)
    found = {}
    try:
        files = sorted(out_root.glob("policybench_*.*"))
    except OSError:
        return []
    for f in files:
        if f.suffix not in (".json", ".md"):
            continue
        if f.suffix == ".md" and f.with_suffix(".json").is_file():
            continue
        try:
            r = (_parse_json if f.suffix == ".json" else _parse_md)(f.read_text(encoding="utf-8"))
            mt = f.stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if r and r["rows"]:
            r.update(file=f.name, mtime=mt)
            found[f.stem] = r
    return sorted(found.values(), key=lambda r: r["mtime"], reverse=True)


# ----------------------------------------------------------------------------- 어림
def _at_cams(points, cams):
    """{카메라 수: 값} → cams 에서의 값, 정확 여부. 두 점 이상이면 가장 가까운 두 점을 직선으로 잇고(밖이면 연장),
    한 점이면 그 값을 그대로 씁니다."""
    pts = {c: v for c, v in points.items() if v is not None}
    if not pts:
        return None, False
    if cams in pts:
        return pts[cams], True
    if len(pts) == 1:
        return next(iter(pts.values())), False
    (c1, v1), (c2, v2) = sorted(pts.items(), key=lambda kv: (abs(kv[0] - cams), kv[0]))[:2]
    v = v1 + (v2 - v1) * (cams - c1) / (c2 - c1)
    return max(v, 0.3 * min(v1, v2)), False


def _from_local(local, kind, name, var, idx):
    """이 기기 측정 묶음에서 (값, 배치) 를 카메라 수별로 — 같은 장치 이름을 먼저, 카메라 수마다 최신 것."""
    pts = {}
    same = [r for r in local if r["kind"] == kind and (not name or not r["name"] or r["name"] == name)]
    for r in same or [r for r in local if r["kind"] == kind]:
        if var in r["rows"] and r["cams"] not in pts:
            pts[r["cams"]] = (r["rows"][var][idx], r["batch"])
    return pts


def _ref_points(kind, var, idx):
    ref = REF.get(kind)
    if not ref:
        return {}
    return {c: (p.get(var) or (None, None))[idx] for (c, _d), p in ref["profiles"].items()}


def _scaled(points, cams, kind, var, idx):
    """한 구성만 잰 값이면 참고 실측(같은 장치 종류 → CUDA)의 카메라 수 비율로 늘이거나 줄입니다."""
    if cams in points or len(points) != 1:
        return None
    (c0, v0), = points.items()
    for k in dict.fromkeys((kind, "cuda")):
        r = {c: v for c, v in _ref_points(k, var, idx).items() if v is not None}
        if len(r) >= 2 and r.get(c0):
            rv, _ = _at_cams(r, cams)
            return v0 * rv / r[c0]
    return None


def _ref_points(kind, var, idx):
    ref = REF.get(kind)
    if not ref:
        return {}
    return {c: (p.get(var) or (None, None))[idx] for (c, _d), p in ref["profiles"].items()}


def _quantity(local, kind, name, var, cams, idx):
    """(값 @배치 8, 출처, 정확 여부). idx 0 = s/step, 1 = 메모리 GB."""
    pts = _from_local(local, kind, name, var, idx)
    if pts:
        norm = {c: x[0] * BENCH_BATCH / x[1] for c, x in pts.items()}
        v = _scaled(norm, cams, kind, var, idx)
        if v is not None:
            return v, "이 기기 실측", False
        v, exact = _at_cams(norm, cams)
        return v, "이 기기 실측", exact
    ref = REF.get(kind)
    if ref:
        pts = {c: v for c, v in _ref_points(kind, var, idx).items() if v is not None}
        v = _scaled(pts, cams, kind, var, idx)
        if v is not None:
            return v, ref["label"], False
        v, exact = _at_cams(pts, cams)
        if v is not None:
            return v, ref["label"], exact
    if kind == "xpu" and idx == 1:      # XPU 메모리는 재지 않았습니다 — 같은 torch 할당량인 CUDA 값으로 어림 (확인 필요)
        v, exact = _at_cams(_ref_points("cuda", var, 1), cams)
        if v is not None:
            return v, "CUDA 실측으로 어림, XPU 는 확인 필요", exact
    return None, "", False


def total_ram_gb():
    """이 기기 전체 RAM (GB). 알 수 없으면 0."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return 0.0
            return round(m.ullTotalPhys / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (OSError, ValueError, AttributeError):
        return 0.0


def fmt_hours(h):
    """'≈ 2.2 h' · '≈ 40 min' — tools_policybench 표와 같은 단위 (한/영 화면에서 그대로)."""
    m = int(round(h * 60))
    return f"≈ {max(m, 1)} min" if m < 60 else f"≈ {h:.1f} h"


def estimate(policy, opts, cams, dim, batch, steps, dev, out_root, hw=None, ram_gb=None):
    """학습 탭 표시용 — {"text", "level"(ok|warn|bad), "mem_gb", "step_s", "hours", "hints"}.
    dev: main.local_cuda() 결과 {"ok", "name", "vram_gb", "xpu", "xpu_name"}."""
    kind = "cuda" if dev.get("ok") else ("xpu" if dev.get("xpu") else "cpu")
    name = dev.get("name") if kind == "cuda" else (dev.get("xpu_name") if kind == "xpu" else "")
    var, approx_var = variant(policy, opts)
    batch = max(1, int(batch or BENCH_BATCH))
    local = load_local(out_root)
    step, t_src, t_exact = _quantity(local, kind, name, var, cams, 0)
    mem, m_src, m_exact = _quantity(local, kind, name, var, cams, 1)
    scale = batch / BENCH_BATCH
    mem = mem * scale if mem is not None else None
    step = step * scale if step is not None else None
    notes = []
    if approx_var:
        notes.append("DINOv2 + flow 조합은 재지 않아 DINOv2 값으로 어림")
    if (step is not None and not t_exact) or (mem is not None and not m_exact):
        notes.append(f"잰 적 없는 구성이라 어림 (카메라 수 {cams})")
    if batch != BENCH_BATCH and (step is not None or mem is not None):
        notes.append(f"배치 8 측정값에 비례해 어림 (배치 {batch})")
    if hw and tuple(hw) != BENCH_HW and var not in RESIZING:
        notes.append(f"측정은 카메라 640x480 기준이라 실제와 다릅니다 (작으면 덜 씀) — 이 데이터셋 {hw[1]}x{hw[0]}")
    if kind == "cuda" and t_src == REF["cuda"]["label"] and REF["cuda"]["name"] not in (name or ""):
        notes.append("시간은 RTX 5090 기준 — 이 GPU 는 다릅니다")

    level = "ok"
    parts = []
    if mem is not None:
        if kind == "cuda":
            cap, need, cap_lab = float(dev.get("vram_gb") or 0), mem, "VRAM"
        else:
            cap, need, cap_lab = float(ram_gb if ram_gb is not None else total_ram_gb()), mem + BASE_GB, "RAM"
        s = f"{need:.1f} GB"
        if cap:
            s += f" / {cap_lab} {cap:g} GB"
            if need > cap * 0.95:
                level = "bad"
                notes.insert(0, "메모리가 모자랄 수 있습니다 — 배치를 줄이세요")
            elif need > cap * 0.75:
                level = "warn"
                notes.insert(0, "메모리가 빠듯합니다 — 다른 프로그램을 닫거나 배치를 줄이세요")
        parts.append(s if m_src == t_src and step is not None else s + f" ({m_src})")
    hours = None
    if step is not None:
        hours = step * int(steps or 0) / 3600
        parts.append(f"{step:.2f}초/step · {int(steps or 0)} step {fmt_hours(hours)} ({t_src})")
    else:
        parts.append("학습 시간은 이 장치 실측이 없습니다 — 터미널에서 python tools_policybench.py 로 재면 여기에 나옵니다")
    if mem is None and step is None:
        return None
    text = "예상 — 메모리 " + " · ".join(parts) if mem is not None else "예상 — " + " · ".join(parts)
    if step is not None and not (REF.get(kind, {}).get("full") and t_src == REF[kind]["label"]):
        text += " — 모델 계산만 잰 값이라 실제는 영상 읽기 시간이 더해집니다"
    return {"text": text, "level": level, "mem_gb": None if mem is None else round(mem, 2),
            "step_s": None if step is None else round(step, 4), "hours": None if hours is None else round(hours, 2),
            "hints": notes, "kind": kind}
