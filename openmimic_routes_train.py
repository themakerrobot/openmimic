"""OpenVINO 변환 · 학습 · 모델(내보내기/가져오기 · 이어서 학습) · Hugging Face Hub 화면과 API.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import os
import re
import secrets
import shutil
import sys
import tarfile
import time
import zipfile
import zlib
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값
import openmimic_bench as BENCH
import openmimic_ov
import openmimic_platform as P
import openmimic_web as WEB

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- OpenVINO (Intel NPU · GPU · CPU) ----------------------------
def ov_last_job(rel):
    j = next((j for j in om.jobs_index() if j["kind"] == "ovconvert" and (j.get("spec") or {}).get("ckpt") == rel), None)
    return {"id": j["id"], "alive": j["alive"], "tail": om.log_tail(j["id"])} if j else None


@app.get("/api/ov/status")
def api_ov_status(ckpt: str = "", refresh: int = 0):
    ck = om.ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    st = openmimic_ov.status(ck)
    return {"status": st, "devices": om.ov_devices(bool(refresh)), "job": ov_last_job(ckpt),
            "fps": om.CFG["fps"], "shape_problem": om.ov_shape_problem(ckpt) if st["state"] != "none" else None}


@app.post("/api/ov/convert")
async def api_ov_convert(req: Request):
    b = await om.jbody(req)
    rel = b.get("ckpt", "")
    ck = om.ov_ckpt_ok(rel)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음 — 목록에서 고르세요"}, status_code=400)
    ptype = om.load_json(ck / "config.json", {}).get("type")
    if ptype not in ("act", "act2"):
        return JSONResponse({"error": f"OpenVINO 변환은 ACT·ACT2 만 지원합니다 (이 체크포인트: {ptype})"}, status_code=400)
    d = await asyncio.to_thread(om.ov_devices, True)      # 장치 목록은 별도 파이썬을 띄워 수 초 — 이벤트 루프(제어 탭 E-STOP)를 막지 않게
    if not d.get("ok"):
        return JSONResponse({"error": f"OpenVINO 를 쓸 수 없습니다 ({d.get('error')}) — Intel 기기에서 "
                                      f"{P.TEXT['ov_install']}pip install openvino nncf"}, status_code=400)
    # 추론 중엔 NPU·CPU 를 같이 써서 지연 측정이 틀어지고, 같은 IR 을 덮어쓰게 됩니다
    busy = om.busy_with(("rollout", "ovconvert"))
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 변환하세요"}, status_code=400)
    argv = [sys.executable, str(om.OV_PY), "convert", f"--ckpt={ck}", f"--fps={om.CFG['fps']}"]
    if b.get("int8"):
        argv.append("--int8")
    try:
        jid = om.start_job("ovconvert", argv, spec={"ckpt": rel})
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


# ----------------------------- 페이지: 학습 -----------------------------------------------------
TRAIN_OPT_LABELS = {
    "ddim": ("빠른 추론 (DDIM 10회)", "디노이징을 100회 대신 10회만 합니다. GPU 없는 기기에서 롤아웃하려면 켜 두세요."),
    "nobb": ("ImageNet 백본 없이 (오프라인)", "ResNet18 사전학습 가중치를 받지 않고 처음부터 학습합니다. "
                                         "인터넷이 없는 기기용 — 데이터가 적으면 성능이 떨어질 수 있습니다."),
    "aug": ("영상 증강 + 상태 드롭아웃", "학습 때 카메라 영상을 무작위로 조금 밀고(±6%) 밝기·대비를 흔들며, 10% 확률로 관절 상태를 가립니다. "
                                   "카메라 위치·조명이 조금 달라져도 버티게 하고 영상 의존도를 높입니다."),
    "interp": ("청크 경계 보간", "예측 100 스텝 중 앞 30 스텝만 실행하고 다시 예측하며, 새 청크의 앞 10 스텝을 직전 동작에서 선형으로 이어 "
                              "서보가 청크 경계에서 튀지 않게 합니다."),
    "dino": ("DINOv2 백본 (고정)", "ResNet18 대신 DINOv2-small(22M, HuggingFace facebook/dinov2-small) 을 고정 백본으로 씁니다. "
                                "영상은 224x224 로 줄여 넣습니다. 처음 한 번 인터넷이 필요하고(약 90MB), 적은 데이터에서 일반화가 좋아집니다."),
    "flow": ("flow matching 헤드", "L1 회귀 대신 flow matching(5 스텝) 으로 동작 묶음을 생성합니다. 동작이 여러 갈래인 태스크용. "
                                "VAE 는 끕니다. 추론이 조금 느려집니다."),
}


def policy_missing(pol):
    """정책에 필요한 파이썬 패키지 중 없는 것 — lerobot 이 학습 시작 수십 초 뒤에야 ImportError 로 죽기 전에 알려 줍니다."""
    import importlib
    import importlib.util
    importlib.invalidate_caches()        # 설치 작업 직후에도 OpenMimic 재시작 없이 보이게
    return [m for m in om.TRAIN_POLICIES[pol]["needs"] if importlib.util.find_spec(m) is None]


@app.post("/api/install/{pol}")
def api_install_policy(pol: str):
    """정책 extra 설치 (pip). torch·torchvision 은 지금 버전으로 고정해 CUDA 휠이 CPU 휠로 바뀌지 않게 합니다."""
    if pol not in om.TRAIN_POLICIES or not om.TRAIN_POLICIES[pol].get("pip"):
        return JSONResponse({"error": "설치할 것이 없는 정책"}, status_code=400)
    busy = om.busy_with(("record", "rollout", "train", "install", "ovconvert"))
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 패키지를 바꾸는 동안 돌던 작업이 깨질 수 있어 끝난 뒤 설치하세요"},
                            status_code=400)
    from importlib import metadata
    pins = []
    for pkg in ("torch", "torchvision"):
        try:
            pins.append(f"{pkg}=={metadata.version(pkg).split('+')[0]}")
        except metadata.PackageNotFoundError:
            pass
    cons = om.PROJ / "openmimic_pip_constraint.txt"
    om._atomic_write(cons, "\n".join(pins) + "\n")
    # lerobot[extra] 대신 그 extra 의 패키지만 설치합니다 (lerobot e40b58a pyproject 의 범위 그대로).
    # 'lerobot[...]' 로 설치하면 소스 설치가 아닌 환경에서 PyPI 의 다른 lerobot 버전이 덮어쓸 수 있습니다.
    argv = [sys.executable, "-m", "pip", "install", "-c", str(cons), *om.TRAIN_POLICIES[pol]["pip"]]
    try:
        jid = om.start_job("install", argv, spec={"policy": pol})
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


@app.get("/train", response_class=HTMLResponse)
def train_page():
    pname, pr = om.active_project()
    mine = set(pr["datasets"]) if pr else set()
    dsets = sorted(om.list_datasets(), key=lambda d: (d["name"] not in mine, d["name"]))
    ds_opts = "".join(f'<option value="{om.esc(d["name"])}">{om.esc(d["name"])} ({om.esc(d["episodes"])}ep)'
                      f'{" · 다른 프로젝트/미분류" if pname and d["name"] not in mine else ""}</option>'
                      for d in dsets)
    projline = (f'<p class=muted>프로젝트 <b class=mono>{om.esc(pname)}</b> — 이 프로젝트의 데이터셋이 위에 오고, '
                f'학습 출력은 이 프로젝트의 모델로 들어갑니다.</p>' if pname else "")
    nods = "" if dsets else om.need_html("먼저 데이터를 수집하세요", "학습할 데이터셋이 없습니다 — 수집 탭에서 시연을 녹화하거나, "
                                        "데이터셋 탭에서 다른 기기의 데이터셋을 가져오세요.", "/collect", "수집하러 가기")
    running = [j for j in om.jobs_index() if j["kind"] == "train" and j["alive"]]
    run_html = "".join(
        f'<div class=runbar><span class="badge b-run">running</span> '
        f'<span class=mono>{om.esc(j["id"])}</span> '
        f'<button class=danger onclick="stopJob({om.jsattr(j["id"])})">중지</button></div>'
        for j in running)
    return WEB.render(
        "train.html",
        CSS=om.CSS,
        nav_html=om.nav_html('tr'),
        projline=projline,
        run_html=run_html,
        nods=nods,
        ds_opts=ds_opts,
        policy_html=''.join(f'<option value="{k}">{om.esc(v["label"])}{" — 패키지 미설치" if policy_missing(k) else ""}</option>' for k, v in om.TRAIN_POLICIES.items()),
        start_disabled='' if dsets else 'disabled',
        pol=om.js({k: v["hint"] for k, v in om.TRAIN_POLICIES.items()}),
        miss=om.js({k: policy_missing(k) for k in om.TRAIN_POLICIES}),
        polopts=om.js({k: v.get("opts", []) for k, v in om.TRAIN_POLICIES.items()}),
        polsteps=om.js({k: v["steps"] for k, v in om.TRAIN_POLICIES.items()}),
        optlab=om.js({k: list(v) for k, v in TRAIN_OPT_LABELS.items()}))


@app.get("/api/train/check")
def api_train_check(dataset: str = "", policy: str = "act", opts: str = "", target: str = "local",
                    batch: str = "8", steps: str = ""):
    """학습 시작 전 점검 — 화면에서 데이터셋·정책·선택지·배치·step 을 바꿀 때마다 부릅니다.
    이 기기 학습이면 메모리·시간 예상(openmimic_bench)도 돌려줍니다."""
    if policy not in om.TRAIN_POLICIES or not om.safe_name(dataset) or not (om.DATA_ROOT / dataset / "meta/info.json").is_file():
        return {"error": "", "warnings": [], "estimate": None}
    ol = [o for o in opts.split(",") if o]
    _, err, warns = om.policy_train_args(policy, om.DATA_ROOT / dataset, ol)
    est = None
    if not err and target == "local":
        cu = om.local_cuda()
        if cu.get("ok"):
            warns.append(f"GPU: {cu.get('name')} · {cu.get('vram_gb')} GiB")
        elif cu.get("xpu"):
            warns.append(f"Intel GPU(XPU) {cu.get('xpu_name')} 로 학습합니다 — 내장 GPU 라 CUDA GPU 보다 많이 느립니다. "
                         "긴 학습은 실행 위치를 HF 작업으로 고르세요")
        else:
            warns.append("이 기기에는 학습 가속 장치가 없어 CPU 로 학습합니다 — 매우 느립니다. 실행 위치를 HF 작업으로 고르세요")
        cams, dim, hw = om.ds_train_shape(om.load_json(om.DATA_ROOT / dataset / "meta/info.json", {}))
        est = BENCH.estimate(policy, ol, cams, dim, om._clamp_int(batch, 8, 1, 4096),
                             om._clamp_int(steps, om.TRAIN_POLICIES[policy]["steps"], 1, 100000000), cu, om.OUT_ROOT, hw=hw)
    return {"error": err, "warnings": warns, "estimate": est}


@app.post("/api/train")
async def api_train(req: Request):
    b = await om.jbody(req)
    target = b.get("target") or "local"
    if target != "local":
        if (b.get("policy") or "act") == "act2":       # HF Jobs 이미지(lerobot-gpu)에는 ACT2 플러그인이 없어 원격에서 설정을 못 읽습니다
            return JSONResponse({"error": "ACT2 는 이 기기에서만 학습할 수 있습니다 — HF Jobs 는 ACT·Diffusion·SmolVLA 를 쓰세요"},
                                status_code=400)
        return await asyncio.get_running_loop().run_in_executor(None, _cloud_train, b, target)
    busy = om.gpu_or_loop_busy()   # Control 수동 제어는 학습과 동시 가능
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    ds = om.bstr(b, "dataset")
    if not om.safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    pol = b.get("policy") or "act"
    if pol not in om.TRAIN_POLICIES:
        return JSONResponse({"error": f"정책은 {', '.join(om.TRAIN_POLICIES)} 중 하나"}, status_code=400)
    name = (b.get("name") or f"{pol}_{ds}").strip()
    if not om.safe_name(name):
        return JSONResponse({"error": "출력 이름은 영문/숫자/._- 만"}, status_code=400)
    steps = om._clamp_int(b.get("steps"), om.TRAIN_POLICIES[pol]["steps"], 1, 100000000)
    batch = om._clamp_int(b.get("batch"), 8, 1, 4096)
    miss = policy_missing(pol)
    if miss:
        return JSONResponse({"error": f"{om.TRAIN_POLICIES[pol]['label']} 에 필요한 패키지가 없습니다 ({', '.join(miss)}) — 터미널에서: "
                                      + P.TEXT["pip_extra"].format(extra=om.TRAIN_POLICIES[pol]['extra'])},
                            status_code=400)
    root = om.DATA_ROOT / ds
    if not root.exists():
        return JSONResponse({"error": "dataset not found"}, status_code=400)
    busy = om.dataset_busy(ds)      # 에피소드 삭제·복구·업로드 중인 데이터셋으로 학습하면 중간 상태를 읽습니다
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    pargs, perr, _ = om.policy_train_args(pol, root, b.get("opts"))
    if perr:
        return JSONResponse({"error": perr}, status_code=400)
    # lerobot 는 output_dir 가 이미 있으면 FileExistsError 로 즉사합니다.
    # 같은 데이터셋으로 두 번째 학습을 돌리는 건 흔한 일이라 이름을 자동으로 비켜 줍니다.
    out = om.OUT_ROOT / name
    if out.exists():
        for i in range(2, 1000):
            cand = om.OUT_ROOT / f"{name}_{i}"
            if not cand.exists():
                out, name = cand, cand.name
                break
        else:
            return JSONResponse({"error": f"{name}_2 ~ _999 가 모두 존재합니다 — 이름을 바꾸세요"},
                                status_code=400)
    argv = [sys.executable, *P.LEROBOT_TRAIN,
            f"--dataset.repo_id=local/{ds}", f"--dataset.root={root}",
            *pargs, f"--output_dir={out}",
            f"--steps={steps}", f"--batch_size={batch}", "--num_workers=4",
            "--save_freq=10000", "--log_freq=50", "--policy.push_to_hub=false"]   # log_freq: 그래프 점 간격 (기본 200)
    if b.get("amp"):
        argv.append("--policy.use_amp=true")
    try:
        jid = om.start_job("train", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    pname, _ = om.active_project()
    if pname:
        om.assign_to_project("models", name, pname)
    return {"ok": True, "job": jid, "name": name}


def _cloud_train(b, flavor):
    """HF 작업으로 학습. 로컬 데이터셋은 openmimic_hub.py 가 내 계정 비공개 repo 로 먼저 올립니다.
    이 기기 GPU 를 쓰지 않으므로 수집·추론·로컬 학습과 동시에 돌 수 있습니다."""
    ds = om.bstr(b, "dataset")
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    pol = b.get("policy") or "act"
    if pol not in om.TRAIN_POLICIES:
        return JSONResponse({"error": f"정책은 {', '.join(om.TRAIN_POLICIES)} 중 하나"}, status_code=400)
    pargs, perr, _ = om.policy_train_args(pol, om.DATA_ROOT / ds, b.get("opts"))
    if perr:
        return JSONResponse({"error": perr}, status_code=400)
    st = om._hub().status(refresh=True)
    if not st.get("ok"):
        return JSONResponse({"error": "HF Jobs 는 Hugging Face 로그인이 필요합니다 — 허브 탭에서 토큰을 넣으세요"},
                            status_code=400)
    try:
        names = {f["name"] for f in om._hub().flavors()}
    except Exception as e:     # noqa: BLE001
        return JSONResponse({"error": f"HF Jobs 하드웨어 목록을 못 받았습니다: {e}"}, status_code=400)
    if flavor not in names:
        return JSONResponse({"error": f"알 수 없는 하드웨어: {flavor}"}, status_code=400)
    busy = om.dataset_busy(ds)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    steps = om._clamp_int(b.get("steps"), om.TRAIN_POLICIES[pol]["steps"], 1, 100000000)
    batch = om._clamp_int(b.get("batch"), 8, 1, 4096)
    name = om.bstr(b, "name")
    argv = [sys.executable, str(HUB_PY), "cloud-train", f"--root={om.DATA_ROOT / ds}", f"--name={ds}",
            f"--flavor={flavor}", "--", *pargs, f"--steps={steps}", f"--batch_size={batch}",
            "--num_workers=4", "--save_freq=10000", "--log_freq=50"]
    if om.safe_name(name):
        argv.append(f"--job_name={name}")          # Hub 모델 repo 이름의 앞부분
    if b.get("amp"):
        argv.append("--policy.use_amp=true")
    try:
        jid = om.start_job("cloudtrain", argv, spec={"runner": "hf", "flavor": flavor, "dataset": ds, "policy": pol})
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "cloud": True}


_BIG_SUFFIX = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def _parse_step(tok):
    """lerobot 로그의 step 은 format_big_number 출력 — '80K', '1M', '900' 등."""
    m = re.fullmatch(r"([\d.]+)([KMB]?)", tok)
    if not m:
        return None
    try:
        return int(float(m.group(1)) * _BIG_SUFFIX[m.group(2)])
    except (ValueError, KeyError):
        return None


_TRAINLOG = {}      # 로그 경로 -> {"off", "rest", "pts", "extra", "sps"} — 5초마다 수 MB 로그를 처음부터 다시 읽지 않게


def _trainlog_points(path):
    """학습 로그에서 step·loss·grad norm·lr·처리 속도를 뽑습니다. 지난번 읽은 곳 뒤만 새로 읽습니다."""
    c = _TRAINLOG.get(path)
    size = os.path.getsize(path)
    if c is None or size < c["off"]:                     # 처음이거나 로그가 새로 써졌으면 처음부터
        c = {"off": 0, "rest": "", "pts": [], "extra": [], "sps": None}
        if len(_TRAINLOG) > 16:
            _TRAINLOG.clear()
        _TRAINLOG[path] = c
    if size > c["off"]:
        with open(path, "rb") as f:
            f.seek(c["off"])
            data = f.read()
        c["off"] += len(data)
        lines = re.split(r"\r\n|\r|\n", c["rest"] + data.decode("utf-8", errors="ignore"))
        c["rest"] = lines.pop()                            # 끝나지 않은 마지막 줄은 다음에
        for line in lines:
            if "loss:" not in line:
                continue
            m = re.search(r"step:(\S+)\s.*?loss:([\d.]+)", line)
            if not m:
                continue
            step = _parse_step(m.group(1))
            if step is None:
                continue
            try:
                c["pts"].append([step, float(m.group(2))])
            except ValueError:
                continue
            g = re.search(r"grdn:([\d.eE+-]+)", line)
            lr = re.search(r"\blr:([\d.eE+-]+)", line)
            sp = re.search(r"smp/s:([\d.]+)", line)
            try:
                c["extra"].append([step, float(g.group(1)) if g else None, float(lr.group(1)) if lr else None])
                c["sps"] = float(sp.group(1)) if sp else c["sps"]
            except ValueError:
                pass
    return list(c["pts"]), list(c["extra"]), c["sps"]


@app.get("/api/trainlog")
def api_trainlog():
    trains = [j for j in om.jobs_index() if j["kind"] in ("train", "cloudtrain")]
    if not trains:
        return JSONResponse({"points": [], "tail": "", "current": None})
    j = next((t for t in trains if t["alive"]), trains[0])
    try:
        pts, extra, sps = _trainlog_points(j["log"])
    except Exception:
        pts, extra, sps = [], [], None
    status = "running" if om.job_alive(j) else "finished"
    # 진행률·남은 시간: --steps 목표와 마지막 처리 속도(samples/s ÷ batch)
    args = dict(a.split("=", 1) for a in (j.get("argv") or []) if a.startswith("--") and "=" in a)
    target = om._clamp_int(args.get("--steps"), 0, 0, 10 ** 9)
    batch = om._clamp_int(args.get("--batch_size"), 0, 0, 10 ** 6)
    prog = None
    tail = om.log_tail(j["id"])
    # lerobot 은 step 로그를 200 step 마다 남깁니다. 그 사이에는 진행 막대(12/2000 [..<2:08:55, ..])로 진행률·남은 시간을 봅니다
    bar = None
    for bm in re.finditer(r"(\d+)/(\d+) \[[^\]<]*<(?:(\d+):)?(\d+):(\d+)", tail):
        bar = bm
    if bar and status == "running" and (not pts or int(bar.group(1)) > pts[-1][0]):
        step, tot = int(bar.group(1)), int(bar.group(2))
        h, mi, se = int(bar.group(3) or 0), int(bar.group(4)), int(bar.group(5))
        prog = {"step": step, "target": tot, "pct": round(100 * step / tot, 1) if tot else 0, "eta_s": h * 3600 + mi * 60 + se}
    elif target and pts:
        prog = {"step": pts[-1][0], "target": target, "pct": round(100 * pts[-1][0] / target, 1)}
        if sps and batch and status == "running":
            prog["eta_s"] = int(max(0, target - pts[-1][0]) / (sps / batch))
    return JSONResponse({"points": pts[-2000:], "extra": extra[-2000:], "progress": prog,
                         "tail": tail, "current": f'{j["id"]} [{status}]'})


# ----------------------------- 모델 (모델 탭) · 내보내기/가져오기 · 이어서 학습 ------------------------------
# outputs/<run>/checkpoints/<step>/pretrained_model 하나가 '모델' 하나입니다.
# 학습 기기(Thor)에서 내보낸 tar 를 추론 기기(Intel)에서 그대로 가져오는 흐름을 염두에 뒀습니다.
IMPORT_DISK_SHARE = 0.45         # 업로드 파일 + 풀린 내용이 같이 들어가야 하므로 여유 공간의 절반 이하만


def _train_jobs_for_run(run):
    """outputs/<run> 에 쓰는 train 작업들 (최신 먼저) — 처음 학습과 이어서 학습 모두"""
    rp = os.path.realpath(om.OUT_ROOT / run)
    out = []
    for j in om.jobs_index():
        if j["kind"] != "train":
            continue
        if any(a.startswith("--output_dir=") and os.path.realpath(a.split("=", 1)[1]) == rp
               for a in j.get("argv") or []):
            out.append(j)
    return out


def _log_last_metrics(log, nbytes=65536):
    """로그 끝부분에서 마지막 (step, loss). 수 MB 짜리 로그를 다 읽지 않습니다."""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            txt = f.read().decode(errors="ignore")
    except OSError:
        return None, None
    last = None
    for last in re.finditer(r"step:(\S+)\s.*?loss:([\d.]+)", txt):
        pass
    if not last:
        return None, None
    try:
        return _parse_step(last.group(1)), float(last.group(2))
    except ValueError:
        return None, None


def _fmt_dur(sec):
    sec = int(sec or 0)
    if sec < 60:
        return "1분 미만"
    h, m = sec // 3600, sec % 3600 // 60
    return f"{h}시간 {m}분" if h else f"{m}분"


def run_info(run, trials=None):
    rd = om.OUT_ROOT / run
    trials = trials if trials is not None else om.load_trials()
    cks = []
    cdir = rd / "checkpoints"
    for st in sorted(cdir.iterdir()) if cdir.is_dir() else []:
        pm = st / "pretrained_model"
        if st.name == "last" or P.is_link(st) or not (pm / "config.json").is_file():
            continue
        rel = f"{run}/checkpoints/{st.name}/pretrained_model"
        cks.append({"step": st.name, "rel": rel, "ov": openmimic_ov.status(om.OUT_ROOT / rel)["state"],
                    "trials": om.trial_summary(rel, trials), "robot_type": om.checkpoint_robot_type(rel)})
    tc = om.load_json(om.OUT_ROOT / cks[-1]["rel"] / "train_config.json", {}) if cks else {}
    pol = (tc.get("policy") or {}).get("type") or om.load_json(om.OUT_ROOT / cks[-1]["rel"] / "config.json", {}).get(
        "type", "?") if cks else "?"
    jobs = _train_jobs_for_run(run)
    alive = any(j["alive"] for j in jobs)
    step = loss = None
    dur = 0.0
    for j in reversed(jobs):                 # 처음 학습 → 이어서 학습 순서로 시간 합산
        try:
            t0 = time.mktime(time.strptime(j["started"], "%Y-%m-%d %H:%M:%S"))
            t1 = time.time() if j["alive"] else os.path.getmtime(j["log"])
            dur += max(0.0, t1 - t0)
        except (KeyError, ValueError, OSError):
            pass
    if jobs:
        step, loss = _log_last_metrics(jobs[0]["log"])
    if cks and not alive and not (cdir / "last").exists() and not P.is_link(cdir / "last") \
            and (cdir / cks[-1]["step"] / "training_state").is_dir():
        # 예전 판의 Windows 학습은 last 링크를 못 만들고 끝났습니다 — 마지막 체크포인트로 이어 줘 '이어서 학습' 이 되게
        try:
            P.link_dir(cdir / "last", cks[-1]["step"])
        except OSError:
            pass
    last_state = rd / "checkpoints" / "last" / "training_state"
    done_step = om.load_json(last_state / "training_step.json", {}).get("step")
    if done_step is None and cks and cks[-1]["step"].isdigit():
        done_step = int(cks[-1]["step"])          # last 링크가 없으면(가져온 모델 등) 마지막 체크포인트 이름으로
    return {"run": run, "policy": pol, "dataset": ((tc.get("dataset") or {}).get("repo_id") or "").split("/", 1)[-1],
            "steps": tc.get("steps"), "batch": tc.get("batch_size"), "checkpoints": cks, "alive": alive,
            "step": step, "loss": loss, "duration": _fmt_dur(dur) if dur else "", "done_step": done_step,
            "resumable": last_state.is_dir() and not alive,
            "imported": om.load_json(rd / "openmimic_import.json", {}).get("imported", ""),
            "job": jobs[0]["id"] if jobs else ""}


def list_runs():
    return sorted((d.name for d in om.OUT_ROOT.iterdir()
                   if d.is_dir() and not d.name.startswith(".") and (d / "checkpoints").is_dir()),
                  key=lambda r: -(om.OUT_ROOT / r).stat().st_mtime) if om.OUT_ROOT.exists() else []


@app.get("/models", response_class=HTMLResponse)
def models_page():
    pname, pr = om.active_project()
    mine = set(pr["models"]) if pr else set()
    trials = om.load_trials()
    runs = sorted(list_runs(), key=lambda r: r not in mine)     # 안정 정렬 — 최근 순서는 유지
    cards = ""
    for r in runs:
        ri = run_info(r, trials)
        badges = (f'<span class=badge>{om.esc(ri["policy"])}</span> '
                  + ('<span class="badge b-run">학습 중</span> ' if ri["alive"] else '')
                  + (f'<span class=badge title="{om.esc(ri["imported"])}">가져옴</span> ' if ri["imported"] else '')
                  + ('<span class="badge b-run">이 프로젝트</span> ' if r in mine else ''))
        meta = " · ".join(x for x in [
            f'데이터셋 <span class=mono>{om.esc(ri["dataset"])}</span>' if ri["dataset"] else "",
            f'step {om.esc(ri["done_step"] or ri["step"] or "?")} / {om.esc(ri["steps"] or "?")}',
            f'batch {om.esc(ri["batch"])}' if ri["batch"] else "",
            f'마지막 loss <span class=mono>{ri["loss"]:.4f}</span>' if ri["loss"] is not None else "",
            f'학습 시간 {om.esc(ri["duration"])}' if ri["duration"] else ""] if x)
        rows = ""
        for c in reversed(ri["checkpoints"]):
            t = c["trials"]
            ov = {"ok": '<span class="badge b-ok">OV✓</span>', "stale": '<span class="badge b-warn">OV 다시 변환</span>'}.get(c["ov"], '<span class=muted>-</span>')
            bad = not om.robot_type_ok(c["robot_type"])
            rate = f'{t["rate"]}% ({t["ok"]}/{t["n"]})' if t["n"] else "-"
            menu = om.row_menu(([] if bad else [("OpenVINO 변환", None, f"ovPick({om.jsattr(c['rel'])})", False, "")])
                            + [("내보내기", f"/api/model/download?ckpt={c['rel']}", None, False, "다른 기기로 옮길 파일 (.tar)"),
                               ("삭제", None, f"delCk({om.jsattr(c['rel'])},'step')", True, "")])
            rows += (f'<tr><td class=mono>{om.esc(c["step"])}</td><td>{ov}</td>'
                     f'<td class=num>{rate}</td>'
                     f'<td style="text-align:right;white-space:nowrap">'
                     + (f'<span class="badge b-warn">{om.esc(c["robot_type"])} — 모드 불일치</span> ' if bad else
                        f'<a class=btnlink href="/rollout?ckpt={om.esc(c["rel"])}">실행</a> ')
                     + f'{menu}</td></tr>')
        acts = ""
        if ri["resumable"]:
            acts += (f'<button onclick="resume({om.jsattr(r)},{om.jsattr(ri["done_step"] or 0)},{om.jsattr(ri["steps"] or 0)})">'
                     f'이어서 학습</button> ')
        if ri["alive"]:
            acts += '<a class=btnlink href="/train">학습 화면</a> '
        last_rel = ri["checkpoints"][-1]["rel"] if ri["checkpoints"] else r + "/checkpoints/x"
        acts += om.row_menu([("모델 전체 삭제", None, f"delCk({om.jsattr(last_rel)},'run',{om.jsattr(r)})", True, "")])
        cards += (f'<div class=card style="margin-bottom:12px"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
                  f'<b class=mono style="font-size:15px">{om.esc(r)}</b> {badges}<span style="flex:1"></span>{acts}</div>'
                  f'<p class=muted style="margin:6px 0 8px">{meta}</p>'
                  f'<table><tr><th>체크포인트</th><th>OpenVINO</th><th class=num>실기 성공률</th><th></th></tr>{rows}</table></div>')
    empty = '' if runs else ('<div class=card><p class=muted style="margin:0">학습된 모델이 없습니다 — '
                             '<a href="/train">새 학습</a>을 시작하거나, 아래에서 다른 기기의 모델을 가져오세요.</p></div>')
    pmodels = mine
    ov_cks = sorted(om.list_checkpoints(), key=lambda c: c.split("/checkpoints/")[0] not in pmodels)
    ov_opts = "".join(f'<option value="{om.esc(c)}">{om.esc(c)}{om.esc(om.ov_label(c))}</option>' for c in ov_cks)
    return WEB.render(
        "models.html",
        CSS=om.CSS,
        nav_html=om.nav_html('md'),
        empty=empty,
        cards=cards,
        ov_opts=ov_opts,
        ov_disabled='disabled' if not ov_cks else '',
        no_ckpt_note='' if ov_cks else '<p class=muted>체크포인트가 없습니다 — 학습을 먼저 완료하세요</p>',
        UPLOAD_JS=om.UPLOAD_JS,
        OV_JS=om.OV_JS)


@app.get("/api/model/download")
def api_model_download(ckpt: str = ""):
    ck = om.ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    # 받는 쪽에서 같은 폴더 구조(<run>/checkpoints/<step>/pretrained_model)로 풀리도록 tar 안 경로를 맞춥니다.
    # OpenVINO 컴파일 캐시는 장치별이라 뺍니다.
    run, _, rest = ckpt.partition("/checkpoints/")
    step = rest.split("/")[0]
    return StreamingResponse(om._tar_stream(ck, ckpt, skip=("openvino/cache",)), media_type="application/x-tar",
                             headers={"Content-Disposition": f'attachment; filename="{run}_{step}.tar"',
                                      "Cache-Control": "no-store"})


def _clean_name(s, fallback):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", s or "").strip("._-")[:80]
    return s if om.safe_name(s) else fallback


def _free_name(root, name):
    if not (root / name).exists():
        return name
    for i in range(2, 1000):
        if not (root / f"{name}_{i}").exists():
            return f"{name}_{i}"
    raise ValueError(f"{name}_2 ~ _999 가 모두 존재합니다")


def _place_models(tmp, stem, filename):
    found = sorted({p.parent for p in tmp.rglob("model.safetensors") if (p.parent / "config.json").is_file()})
    if not found:
        raise ValueError("모델이 없습니다 — pretrained_model 폴더(config.json + model.safetensors)가 들어 있어야 합니다")
    runs, placed = {}, []
    for pm in found:
        parts = pm.relative_to(tmp).parts
        if len(parts) >= 4 and parts[-3] == "checkpoints":           # <run>/checkpoints/<step>/pretrained_model
            orig_run, step = parts[-4], parts[-2]
        else:
            orig_run, step = stem, ("imported" if len(found) == 1 else _clean_name(pm.name, "imported"))
        orig_run, step = _clean_name(orig_run, stem), _clean_name(step, "imported")
        if orig_run not in runs:
            runs[orig_run] = _free_name(om.OUT_ROOT, orig_run)
            (om.OUT_ROOT / runs[orig_run] / "checkpoints").mkdir(parents=True)
            om.save_json(om.OUT_ROOT / runs[orig_run] / "openmimic_import.json",
                      {"imported": time.strftime("%F %T"), "from": filename, "original_name": orig_run})
        dest = om.OUT_ROOT / runs[orig_run] / "checkpoints" / step
        if dest.exists():
            raise ValueError(f"같은 체크포인트가 두 번 들어 있습니다: {orig_run}/{step}")
        dest.mkdir(parents=True)
        shutil.move(str(pm), str(dest / "pretrained_model"))
        if pm.name == "pretrained_model" and (pm.parent / "training_state").is_dir():
            shutil.move(str(pm.parent / "training_state"), str(dest / "training_state"))
        # 묶음 안의 OpenVINO 변환본은 같은 가중치에서 나온 것으로 봅니다 (크기가 같을 때만).
        # 압축을 풀면 파일 시각이 바뀌어 '다시 변환 필요' 로 보이는 것을 막습니다.
        mp = dest / "pretrained_model" / openmimic_ov.OV_SUBDIR / openmimic_ov.META
        meta = om.load_json(mp, None)
        if meta and (meta.get("source") or {}).get("size") == (dest / "pretrained_model" / "model.safetensors").stat().st_size:
            meta["source"] = openmimic_ov.fingerprint(dest / "pretrained_model")
            om.save_json(mp, meta)
        placed.append(f"{runs[orig_run]}/{step}")
    pname, _ = om.active_project()
    if pname:
        for r in runs.values():
            om.assign_to_project("models", r, pname)
    return placed


def _place_datasets(tmp, stem):
    roots = sorted({p.parent.parent for p in tmp.rglob("meta/info.json")}, key=lambda p: len(p.parts))
    tops = [r for r in roots if not any(o != r and r.is_relative_to(o) for o in roots)]
    if not tops:
        raise ValueError("데이터셋이 없습니다 — meta/info.json 이 들어 있는 LeRobot 데이터셋 폴더여야 합니다")
    placed = []
    for r in tops:
        name = _free_name(om.DATA_ROOT, _clean_name(r.name if r != tmp else stem, stem))
        shutil.move(str(r), str(om.DATA_ROOT / name))
        placed.append(name)
    pname, _ = om.active_project()
    if pname:
        for n in placed:
            om.assign_to_project("datasets", n, pname)
    return placed


@app.post("/api/import/{what}")
async def api_import(what: str, req: Request, filename: str = ""):
    if what not in ("model", "dataset"):
        return JSONResponse({"error": "model 또는 dataset"}, status_code=400)
    root = om.OUT_ROOT if what == "model" else om.DATA_ROOT
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".import_{secrets.token_hex(4)}"
    tmp.mkdir()
    try:
        limit = shutil.disk_usage(root).free * IMPORT_DISK_SHARE
        clen = int(req.headers.get("content-length") or 0)
        if clen > limit:
            return JSONResponse({"error": "파일이 디스크 여유 공간에 비해 너무 큽니다 (압축 해제 공간 포함)"}, status_code=400)
        arc = tmp / "upload.bin"
        n = 0
        with open(arc, "wb") as fh:
            async for chunk in req.stream():
                n += len(chunk)
                if n > limit:
                    return JSONResponse({"error": "파일이 디스크 여유 공간에 비해 너무 큽니다"}, status_code=400)
                fh.write(chunk)
        if n == 0:
            return JSONResponse({"error": "빈 파일"}, status_code=400)
        out = tmp / "x"
        out.mkdir()
        stem = _clean_name(re.sub(r"(\.tar)?\.(tar|gz|tgz|zip)$", "", Path(filename).name),
                           "imported_model" if what == "model" else "imported_dataset")

        def work():
            om._safe_extract(arc, out)
            arc.unlink()
            return _place_models(out, stem, Path(filename).name) if what == "model" else _place_datasets(out, stem)

        items = await asyncio.get_running_loop().run_in_executor(None, work)
        return {"ok": True, "items": items}
    except (ValueError, OSError, EOFError, zlib.error, tarfile.TarError, zipfile.BadZipFile) as e:
        return JSONResponse({"error": f"가져오기 실패: {e}"}, status_code=400)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/train/resume")
async def api_train_resume(req: Request):
    b = await om.jbody(req)
    run = b.get("run", "")
    if not om.safe_name(run) or not (om.OUT_ROOT / run / "checkpoints").is_dir():
        return JSONResponse({"error": "모델 없음"}, status_code=400)
    busy = om.gpu_or_loop_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    last = om.OUT_ROOT / run / "checkpoints" / "last"
    tc = last / "pretrained_model" / "train_config.json"
    if not tc.is_file() or not (last / "training_state").is_dir():
        return JSONResponse({"error": "이어서 학습할 체크포인트가 없습니다 (last/training_state 없음 — 가져온 모델은 학습 상태가 빠져 있을 수 있습니다)"},
                            status_code=400)
    done = om.load_json(last / "training_state" / "training_step.json", {}).get("step") or 0
    steps = om._clamp_int(b.get("steps"), 0, 1, 100000000)
    if steps <= done:
        return JSONResponse({"error": f"목표 step 은 지금({done})보다 커야 합니다"}, status_code=400)
    argv = [sys.executable, *P.LEROBOT_TRAIN, f"--config_path={tc}", "--resume=true",
            f"--steps={steps}", f"--output_dir={om.OUT_ROOT / run}"]
    # 학습에 쓴 데이터셋 — train_config 에 적힌 경로는 학습한 기기 기준이라, 이 기기의 데이터셋 폴더로 바로잡고 쓰는 중이면 막습니다
    dcfg = om.load_json(tc, {}).get("dataset") or {}
    repo = str(dcfg.get("repo_id") or "")
    if repo.startswith("local/"):
        ds = repo.split("/", 1)[1]
        root = om.DATA_ROOT / ds
        if not om.safe_name(ds) or not (root / "meta/info.json").is_file():
            return JSONResponse({"error": f"학습에 쓴 데이터셋({ds})이 이 기기에 없습니다 — 데이터셋을 가져온 뒤 이어서 학습하세요"},
                                status_code=400)
        busy = om.dataset_busy(ds)
        if busy:
            return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
        # 경로가 같아도 늘 붙입니다 — 이 인자로 job_uses_dataset 이 '이 데이터셋을 쓰는 중' 을 알아봐
        # 학습 중에 삭제·이름 바꾸기·복구·에피소드 삭제를 막습니다
        argv.append(f"--dataset.root={root}")
    try:
        jid = om.start_job("train", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


# ----------------------------- Hugging Face Hub · HF Jobs 클라우드 학습 --------------------------
# 본체는 openmimic_hub.py. 업로드·다운로드·클라우드 학습은 작업(job)으로 띄워 로그로 진행을 봅니다.
# 클라우드 학습 작업 종류는 'cloudtrain' — 이 기기의 GPU·팔을 쓰지 않으므로 수집·추론·학습과 배타가 아닙니다.
HUB_PY = Path(om.__file__).resolve().parent / "openmimic_hub.py"


@app.get("/api/hub/state")
def api_hub_state(refresh: int = 0):
    try:
        return om._hub().status(bool(refresh))
    except Exception as e:     # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/api/hub/flavors")
def api_hub_flavors():
    try:
        return {"flavors": om._hub().flavors()}
    except Exception as e:     # noqa: BLE001 — 오프라인이면 빈 목록 (이 기기 학습만)
        return {"flavors": [], "error": f"하드웨어 목록을 못 받았습니다: {type(e).__name__}"}


@app.post("/api/hub/login")
async def api_hub_login(req: Request):
    b = await om.jbody(req)
    try:
        return await asyncio.get_running_loop().run_in_executor(None, om._hub().login, b.get("token", ""))
    except Exception as e:     # noqa: BLE001
        return JSONResponse({"error": f"로그인 실패: {str(e)[:200]}"}, status_code=400)


@app.post("/api/hub/logout")
def api_hub_logout():
    om._hub().logout()
    return {"ok": True}


@app.get("/api/hub/mine")
def api_hub_mine():
    st = om._hub().status()
    if not st.get("ok"):
        return {"datasets": [], "models": []}
    try:
        return {"datasets": om._hub().list_mine(st["user"], "datasets"), "models": om._hub().list_mine(st["user"], "models")}
    except Exception as e:     # noqa: BLE001
        return {"datasets": [], "models": [], "error": f"{type(e).__name__}: {e}"}


_HUB_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


@app.post("/api/hub/push")
async def api_hub_push(req: Request):
    b = await om.jbody(req)
    ds = b.get("dataset", "")
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    busy = om.dataset_busy(ds)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    st = await asyncio.to_thread(om._hub().status, True)       # 네트워크(whoami) — 이벤트 루프를 막지 않게
    if not st.get("ok"):
        return JSONResponse({"error": "Hugging Face 로그인이 필요합니다"}, status_code=400)
    owner = b.get("owner") or st["user"]
    if owner != st["user"] and owner not in st.get("orgs", []):
        return JSONResponse({"error": "내 계정이나 소속 조직에만 올릴 수 있습니다"}, status_code=400)
    argv = [sys.executable, str(HUB_PY), "push-dataset", f"--root={om.DATA_ROOT / ds}", f"--repo={owner}/{ds}"]
    if b.get("public"):
        argv.append("--public")
    try:
        return {"ok": True, "job": om.start_job("hub", argv, spec={"op": "push", "dataset": ds, "repo": f"{owner}/{ds}"})}
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/hub/pull")
async def api_hub_pull(req: Request):
    b = await om.jbody(req)
    what, repo = b.get("kind"), om.bstr(b, "repo").removeprefix("https://huggingface.co/")
    repo = repo.removeprefix("datasets/").strip("/")
    if what not in ("dataset", "model") or not _HUB_REPO_RE.fullmatch(repo):
        return JSONResponse({"error": "repo id 는 '조직/이름' 형식입니다 (예: lerobot/svla_so101_pickplace)"}, status_code=400)
    if what == "dataset":
        argv = [sys.executable, str(HUB_PY), "pull-dataset", f"--repo={repo}", f"--dest={om.DATA_ROOT}"]
    else:
        argv = [sys.executable, str(HUB_PY), "pull-model", f"--repo={repo}", f"--dest={om.OUT_ROOT}"]
        step = om.bstr(b, "step")
        if step:
            if not om.safe_name(step):
                return JSONResponse({"error": "체크포인트 이름이 잘못됐습니다"}, status_code=400)
            argv.append(f"--step={step}")
    try:
        return {"ok": True, "job": om.start_job("hub", argv, spec={"op": "pull", "kind": what, "repo": repo})}
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/hub/cancel/{jid}")
def api_hub_cancel(jid: str):
    if not om.safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    if j.get("kind") != "cloudtrain":
        return JSONResponse({"error": "클라우드 학습 작업이 아닙니다"}, status_code=400)
    om.kill_job(jid)
    ok = om.cancel_cloud(j)
    return {"ok": True, "remote_cancelled": ok}


@app.get("/hub", response_class=HTMLResponse)
def hub_page():
    dsets = om.list_datasets()
    ds_opts = "".join(f'<option value="{om.esc(d["name"])}">{om.esc(d["name"])} ({om.esc(d["episodes"])}ep)</option>' for d in dsets)
    hubjobs = [j for j in om.jobs_index() if j["kind"] in ("hub", "cloudtrain")][:12]
    rows = ""
    for j in hubjobs:
        sp = j.get("spec") or {}
        if j["kind"] == "cloudtrain":
            ci = om.cloud_job_info(j)
            what = f'클라우드 학습 · {om.esc(sp.get("flavor", ""))} · {om.esc(sp.get("dataset", ""))}'
            links = ((f'<a href="{om.esc(ci["page"])}" target=_blank rel=noopener>HF 작업</a> ' if ci["page"] else '')
                     + (f'<a href="https://huggingface.co/{om.esc(ci["repo"])}" target=_blank rel=noopener>모델 repo</a> '
                        f'<button onclick="pull(\'model\',{om.jsattr(ci["repo"])})">모델 받기</button> ' if ci["repo"] else '')
                     + (f'<button class=danger onclick="cancelCloud({om.jsattr(j["id"])})">원격 취소</button>' if ci["hf_job"] else ''))
        else:
            what = f'{"올리기" if sp.get("op") == "push" else "받기"} · {om.esc(sp.get("repo", ""))}'
            links = ''
        run = '<span class="badge b-run">진행 중</span>' if j["alive"] else ""
        rows += (f'<tr><td><a class=mono href="/jobs/{om.esc(j["id"])}">{om.esc(j["id"])}</a></td><td>{what}</td>'
                 f'<td>{run}</td><td style="text-align:right">{links}</td></tr>')
    jobs_html = (f'<p class=eyebrow style="margin-top:20px">Hub 작업</p><div class=card><table>{rows}</table></div>'
                 if rows else "")
    return WEB.render(
        "hub.html",
        CSS=om.CSS,
        nav_html=om.nav_html('hb'),
        ds_opts=ds_opts,
        jobs_html=jobs_html)
