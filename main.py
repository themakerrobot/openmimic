#!/usr/bin/env python3
# ============================================================================
#  main.py — OpenMimic: LeRobot 로봇팔(SO-ARM101 / OMX) 통합 웹 툴 (단일 파일 FastAPI)
#
#  Projects / Datasets / Collect / Training / Models / Rollout / Hub / Control / Calib / Setup / 작업을
#  명령어 없이 웹에서 처리합니다. 한팔 · 양팔 지원.
#
#  - 팔·카메라는 lerobot 객체(SOFollower / SOLeader / OpenCVCamera)로 다룹니다.
#  - 수집은 이 파일을 --worker 로 띄워 lerobot record_loop() 를 직접 부릅니다.
#    상태·미리보기·명령은 전부 파일(RUN_DIR)이라 OpenMimic 을 재시작해도 세션이 유지됩니다.
#  - 외부 프로세스는 argv 리스트 + shell=False 로만 실행합니다.
#  - 설정은 openmimic_config.json (셋업 탭에서 채움). 자세한 것은 docs/GUIDE.md · docs/DEVELOPMENT.md.
#
#  실행 (OpenMimic conda env 안에서)
#   source ~/project/openmimic/activate.sh
#   nohup python main.py > openmimic.log 2>&1 &
#   → http://<host>:8080  (기본 인증 없음. OPENMIMIC_TOKEN / OPENMIMIC_AUTH=on 으로 켤 수 있음)
# ============================================================================
import asyncio
import collections
import contextlib
import functools
import glob
import html
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import concurrent.futures
import threading
import time
import zipfile
import zlib
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

import openmimic_bench as BENCH  # 학습 탭 메모리·시간 예상 (tools_policybench 실측값)
import openmimic_health  # 시작 전 전원 점검 · 실행 중 서보 온도/전압 감시
import openmimic_motors as M  # lerobot 모터 버스 내부(SDK) 기능은 여기서만 씁니다
import openmimic_ov  # OpenVINO 변환·롤아웃. openvino 자체는 필요할 때 별도 프로세스에서만 import 합니다
import openmimic_platform as P  # Linux/Windows 차이 (포트·카메라·작업 프로세스·공유 폴더)
import openmimic_web as WEB  # 화면 HTML·CSS·JS 조각 (web/) — WEB.render("<파일>", 자리=값)

# ------------------------------- 경로 ---------------------------------------
HOME = Path.home()
# 레포를 clone 한 폴더가 곧 작업 폴더입니다 (데이터·출력·설정이 이 아래에 생김, .gitignore 처리).
# 시험 등으로 다른 곳을 쓰려면 OPENMIMIC_HOME 으로 지정합니다.
PROJ = Path(os.environ.get("OPENMIMIC_HOME") or Path(__file__).resolve().parent)
DATA_ROOT = PROJ / "data/hf/lerobot/local"
OUT_ROOT = PROJ / "outputs"
JOB_DIR = PROJ / "openmimic_jobs"
MARKS_FILE = PROJ / "openmimic_marks.json"
CONFIG_FILE = PROJ / "openmimic_config.json"
TOKEN_FILE = PROJ / "openmimic_token.txt"
URDF_DIR = Path(__file__).resolve().parent / "urdf"     # 레포에 든 자산 — OPENMIMIC_HOME 과 무관


def _lerobot_calib_root():
    """lerobot utils/constants.py 와 같은 규칙: HF_LEROBOT_CALIBRATION > HF_LEROBOT_HOME/calibration
    > HF_HOME/lerobot/calibration > ~/.cache/huggingface/lerobot/calibration.
    activate.sh 의 HF_HOME 기준이면 ~/project/openmimic/data/hf/lerobot/calibration 입니다."""
    if os.environ.get("HF_LEROBOT_CALIBRATION"):
        return Path(os.environ["HF_LEROBOT_CALIBRATION"]).expanduser()
    if os.environ.get("HF_LEROBOT_HOME"):
        return Path(os.environ["HF_LEROBOT_HOME"]).expanduser() / "calibration"
    hf_home = Path(os.environ.get("HF_HOME") or (HOME / ".cache/huggingface")).expanduser()
    return hf_home / "lerobot" / "calibration"


CALIB_ROOT = _lerobot_calib_root()
EXPECTED_CALIB_ROOT = PROJ / "data/hf/lerobot/calibration"      # activate.sh(HF_HOME=설치 폴더/data/hf) 기준
PORT = 8080


def calib_root_warning():
    """activate.sh 없이 실행하면 lerobot 이 ~/.cache/huggingface 같은 다른 캘리브레이션 폴더를 조용히 씁니다 — 알립니다.
    HF_LEROBOT_CALIBRATION / HF_LEROBOT_HOME 을 일부러 지정했으면 그대로 둡니다."""
    if os.environ.get("HF_LEROBOT_CALIBRATION") or os.environ.get("HF_LEROBOT_HOME"):
        return ""
    if CALIB_ROOT.resolve() == EXPECTED_CALIB_ROOT.resolve():
        return ""
    return (f"캘리브레이션 폴더가 설치 폴더({EXPECTED_CALIB_ROOT})가 아니라 {CALIB_ROOT} 입니다 — {P.TEXT['rerun_hint']}")


def lan_urls(port):
    """이 PC 의 접속 주소 (같은 네트워크의 노트북·태블릿에서 여는 주소)."""
    ips = []
    try:
        cmd = P.lan_ip_command()
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.split() if cmd else []
        ips = [x for x in out if "." in x and not x.startswith("127.") and not x.startswith("172.17.")]
    except Exception:          # noqa: BLE001
        pass
    if not ips:
        import socket
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as so:
                so.connect(("10.255.255.255", 1))        # 실제로 보내지 않음 — 기본 경로의 내 주소만 얻음
                ips = [so.getsockname()[0]]
        except OSError:
            pass
    return [f"http://{ip}:{port}/" for ip in ips] or [f"http://<이 PC 의 IP>:{port}/"]

# ------------------------------- 상수 ---------------------------------------
CTL_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CONTROL_HZ = 20
FEEDBACK_HZ = 10
TRACK_WARN_DEG = 6.0      # 명령과 실측이 이만큼 벌어지면 '안 따라옴' 경고
STUCK_HOLD_S = 1.0        # 그 상태가 이만큼 계속돼야 경고 — 움직이는 동안의 정상적인 지연(한두 주기)은 빼려고
GOAL_REFRESH_S = 1.0      # 데드밴드 안이어도 이 주기로 목표를 다시 씀 (놓친 명령 복구)
TEMP_READ_S = 1.0         # 서보 온도 읽기 주기
NOTE_HOLD_S = 8.0         # 제어 탭 버튼(토크·팔로우) 실패 문구를 보여 주는 시간
TEMP_WARN_C = 55          # 이 이상이면 경고
TEMP_HOT_C = 65           # 이 이상이면 위험 (STS3215 기본 셧다운 70°C)
MAX_STEP_DEG = 2.5        # 슬라이더 제어 시 스텝당 최대 이동
FOLLOW_STEP_DEG = 6.0     # 리더 팔로우 시 스텝당 최대 이동 (반응성↑)
CTL_STREAM_FPS = 15
PREVIEW_FPS = 10          # record worker 가 미리보기 JPEG 을 갱신하는 주기
PREVIEW_W = 480           # 미리보기 JPEG 최대 가로(px) — 원본 해상도는 데이터셋에만
READY_CHUNK_S = 2.0       # 수집 대기 중 record_loop 을 끊어 도는 단위 (이 틈에 온도를 읽습니다)
NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
# record worker ↔ 웹 사이의 상태/미리보기/명령 파일. 초당 수십 회 쓰므로 tmpfs 를 우선합니다.
# Windows 는 읽는 중인 파일에 os.replace 가 PermissionError — P.replace_file 이 잠깐씩 다시 시도합니다
RUN_DIR = P.shm_dir("openmimic", PROJ / "openmimic_run")

# ------------------------------- 설정 ---------------------------------------
# arms 는 처음부터 리스트입니다. 한팔이면 원소 1개(side="main"),
# 양팔이면 side="left"/"right" 2개 — 스키마를 바꾸지 않고 확장합니다.
DEFAULT_CONFIG = {
    "robot": "so101",          # 기종: so101 (SO-ARM101, Feetech) | omx (ROBOTIS OMX, Dynamixel)
    "mode": "single",
    "robot_id": "so101",
    "fps": 30,
    "default_task": "Pick up the block and place it in the box",
    # None 이면 lerobot 쪽 상대이동 캡을 쓰지 않습니다 (제어 탭의 자체 적분기가 담당).
    # 값을 주면 send_action 마다 Present_Position 을 한 번 더 읽으므로 루프가 느려집니다.
    "max_relative_target": None,
    # 포트는 비워 둡니다 — udev 심볼릭 링크(/dev/so101_follower 같은) 를 전제하지 않습니다.
    # 셋업 탭에서 스캔·판별해서 채웁니다.
    "arms": [
        {
            "side": "main",
            "follower_port": "",
            "follower_id": "follower",
            "leader_port": "",
            "leader_id": "leader",
            "cameras": {},
            "view": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
        }
    ],
    # 특정 팔에 속하지 않는 카메라 (양팔에서도 접두사 없이 유지됩니다)
    "cameras": {},
}


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_FILE.exists():
        try:
            user = json.loads(P.read_text(CONFIG_FILE))
            if isinstance(user, dict):
                cfg.update(user)
        except Exception as e:
            print(f"[openmimic] 설정 파일 파싱 실패 — 기본값 사용: {e}")
    else:
        try:
            CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        except Exception as e:
            print(f"[openmimic] 설정 파일 생성 실패: {e}")
    if not cfg.get("arms"):
        cfg["arms"] = json.loads(json.dumps(DEFAULT_CONFIG["arms"]))
    # mode 가 1차 기준입니다. arms 길이가 안 맞으면 mode 에 맞춰 잘라내거나 채웁니다.
    cfg["mode"] = "bimanual" if str(cfg.get("mode", "")).lower() in ("bimanual", "bi", "dual") else "single"
    want = 2 if cfg["mode"] == "bimanual" else 1
    cfg["arms"] = cfg["arms"][:want]
    while len(cfg["arms"]) < want:
        cfg["arms"].append({})
    names = ("main",) if want == 1 else ("left", "right")
    for i, arm in enumerate(cfg["arms"]):
        arm["side"] = names[i]
        suffix = "" if want == 1 else f"_{names[i]}"
        arm.setdefault("cameras", {})
        arm.setdefault("follower_port", "")
        arm.setdefault("leader_port", "")
        arm.setdefault("follower_id", f"follower{suffix}")
        arm.setdefault("leader_id", f"leader{suffix}")
        # 3D 뷰 전용 배치 (제어·데이터와 무관). 기본값: 양팔은 좌우로 벌림
        dy = 0.0 if want == 1 else (0.12 if names[i] == "left" else -0.12)
        v = arm.get("view") or {}
        arm["view"] = {"x": float(v.get("x", 0.0)),      # 앞뒤 (m, + 앞)
                       "y": float(v.get("y", dy)),       # 좌우 (m, + 왼쪽)
                       "yaw_deg": float(v.get("yaw_deg", 0.0))}
    # 양팔인데 두 배치가 같으면 3D 에서 정확히 포개져 팔 하나로 보입니다. 좌우로 벌려 줍니다.
    if want == 2:
        vl, vr = cfg["arms"][0]["view"], cfg["arms"][1]["view"]
        if (vl["x"], vl["y"], vl["yaw_deg"]) == (vr["x"], vr["y"], vr["yaw_deg"]):
            vl["y"], vr["y"] = 0.12, -0.12
    cfg.setdefault("cameras", {})
    # 예전 설정 파일에는 robot 이 없습니다 → SO-ARM101 (지금까지 동작 그대로)
    if cfg.get("robot") not in ("so101", "omx"):
        cfg["robot"] = "so101"
    return cfg


def all_camera_specs(cfg, arm_cfgs, bimanual):
    """{표시이름: spec} — 한팔에서는 팔 카메라와 공용 카메라를 그냥 합칩니다."""
    out = {}
    for side, arm in arm_cfgs.items():
        for name, spec in arm["cameras"].items():
            out[f"{side}_{name}" if bimanual else name] = spec
    for name, spec in cfg["cameras"].items():
        out[name] = spec
    return out


def _rebind(cfg):
    """설정에서 파생되는 전역을 다시 만듭니다 (셋업 탭 저장 시 재호출)."""
    global CFG, ARM_CFGS, SIDES, BIMANUAL, CAM_SPECS, ARMS, LEADERS
    CFG = cfg
    ARM_CFGS = {a["side"]: a for a in cfg["arms"]}
    SIDES = list(ARM_CFGS)
    BIMANUAL = len(SIDES) > 1
    CAM_SPECS = all_camera_specs(cfg, ARM_CFGS, BIMANUAL)
    ARMS = {s: ArmCtl(c) for s, c in ARM_CFGS.items()}
    LEADERS = {s: LeaderCtl(c) for s, c in ARM_CFGS.items()}


CFG = ARM_CFGS = SIDES = CAM_SPECS = ARMS = LEADERS = None
BIMANUAL = False


def ports_configured():
    return all(a.get("follower_port") for a in ARM_CFGS.values())

JOB_DIR.mkdir(parents=True, exist_ok=True)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="OpenMimic")


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    """화면들은 오류를 {"error": …} 로 읽습니다 (FastAPI 기본은 {"detail": …})."""
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


async def jbody(req: Request) -> dict:
    """POST 본문(JSON 객체). 깨진 JSON 이나 객체가 아닌 본문은 400 — 화면은 늘 객체를 보내지만,
    다른 도구가 잘못 보내도 500(서버 오류)으로 보이지 않게 합니다."""
    try:
        b = await req.json()
    except ValueError:
        raise HTTPException(400, "요청 본문이 올바른 JSON 이 아닙니다") from None
    if not isinstance(b, dict):
        raise HTTPException(400, "요청 본문은 JSON 객체여야 합니다")
    return b


def bstr(b, key):
    """본문의 문자열 값(앞뒤 공백 제거). 없거나 null 이면 "", 문자열이 아니면 400 — 숫자·배열이 와도 500 이 나지 않게."""
    v = b.get(key)
    if v is None:
        return ""
    if not isinstance(v, str):
        raise HTTPException(400, f"'{key}' 는 문자열이어야 합니다")
    return v.strip()


# ----------------------------- 인증 (기본 꺼짐) -------------------------------
# 기본은 인증 없음 — http://<host>:8080 으로 바로 들어갑니다.
# 켜려면 둘 중 하나:
#   OPENMIMIC_TOKEN=원하는값 python main.py     (토큰 직접 지정)
#   OPENMIMIC_AUTH=on        python main.py     (openmimic_token.txt 에 자동 생성)
# openmimic_token.txt 가 있으면 환경 변수 없이도 켜집니다 — update·restart·자동 시작 서비스로 다시 켰을 때
# 인증이 조용히 꺼지지 않게. 끄려면 그 파일을 지우고 다시 켭니다.
def _init_token():
    tok = os.environ.get("OPENMIMIC_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    try:
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip() if TOKEN_FILE.is_file() else ""
    except OSError:
        tok = ""
    if tok:
        return tok
    if os.environ.get("OPENMIMIC_AUTH", "").lower() not in ("on", "1", "true", "yes"):
        return None
    tok = secrets.token_hex(16)
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(tok + "\n", encoding="utf-8")
    try:
        TOKEN_FILE.chmod(0o600)
    except OSError:
        pass
    return tok


AUTH_TOKEN = _init_token()
COOKIE = "openmimic_token"


def token_ok(tok):
    # compare_digest 는 ASCII 가 아닌 str 에서 TypeError — 한글 입력 상태로 친 토큰도 로그인 화면으로 돌려보내게 바이트로 비교합니다
    return bool(tok) and secrets.compare_digest(str(tok).encode("utf-8"), AUTH_TOKEN.encode("utf-8"))


LOGIN_PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<style>body{background:#0f1216;color:#e6ebf1;font-family:system-ui,sans-serif;
display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
form{background:#161b21;border:1px solid #28303a;border-radius:10px;padding:26px;width:320px}
h1{font-size:15px;letter-spacing:.14em;margin:0 0 16px;font-family:ui-monospace,monospace}
input{width:100%;box-sizing:border-box;background:#0f1216;color:#e6ebf1;border:1px solid #28303a;
border-radius:7px;padding:10px;font-size:16px;font-family:ui-monospace,monospace}
button{margin-top:12px;width:100%;background:#2c4257;color:#dceafe;border:1px solid #5d9dd6;
border-radius:7px;padding:10px;font-size:14px;cursor:pointer}
p{color:#8b98a7;font-size:12px;line-height:1.6}</style>
<form method=get action="/"><h1>OpenMimic</h1>
<input name=token placeholder="access token" autofocus autocomplete=off>
<button>접속</button>
<p>토큰은 서버의 <code>openmimic_token.txt</code> 에 있습니다.<br>
끄려면: 서버의 <code>openmimic_token.txt</code> 삭제, OPENMIMIC_TOKEN·OPENMIMIC_AUTH 없이 재시작.</p></form>"""


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if AUTH_TOKEN is None:
        return await call_next(request)
    qtok = request.query_params.get("token")
    if token_ok(qtok) or token_ok(request.cookies.get(COOKIE)) or token_ok(
        request.headers.get("x-openmimic-token")
    ):
        resp = await call_next(request)
        if token_ok(qtok):
            resp.set_cookie(COOKIE, AUTH_TOKEN, max_age=90 * 86400,
                            httponly=True, samesite="lax", path="/")
        return resp
    return HTMLResponse(LOGIN_PAGE, status_code=401)


def _same_origin(headers):
    """다른 사이트의 웹페이지가 브라우저를 통해 몰래 보내는 요청(CSRF) 차단용.
    인증과 별개이며 사용자에게는 보이지 않습니다. curl 처럼 Origin 이 없는 요청은 통과합니다."""
    if headers.get("sec-fetch-site") == "cross-site":
        return False
    origin = headers.get("origin")
    if not origin or origin == "null":
        return True
    from urllib.parse import urlsplit
    # 포트까지 비교합니다 — 같은 PC 의 다른 서비스(다른 포트) 페이지가 보낸 요청도 다른 출처입니다
    host = (headers.get("host") or "").strip().lower()
    return urlsplit(origin).netloc.lower() == host


# DNS 리바인딩 막기 — 인증이 꺼져 있으면(기본) 외부 웹페이지가 자기 도메인(evil.example)을 이 PC 의 IP 로 다시 풀어
# '같은 출처' 로 위장할 수 있습니다 (Origin·Host 가 둘 다 evil.example). 그런 도메인은 공개 DNS 이름이므로
# IP 주소·localhost·점 없는 PC 이름·사설 접미사(.local 등)만 받고, 그 밖의 이름은 OPENMIMIC_ALLOWED_HOSTS 로 허용합니다.
_LAN_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain", ".localhost")
# 환경 변수 또는 openmimic_allowed_hosts.txt (자동 시작 서비스처럼 환경 변수가 안 넘어가는 경우 — 쉼표·줄바꿈으로 여러 개)
def _allowed_hosts():
    raw = os.environ.get("OPENMIMIC_ALLOWED_HOSTS", "")
    try:
        raw += "," + (PROJ / "openmimic_allowed_hosts.txt").read_text(encoding="utf-8")
    except OSError:
        pass
    return {h.strip().lower() for h in re.split(r"[,\s]+", raw) if h.strip()}


_ALLOWED_HOSTS = _allowed_hosts()


def host_ok(headers):
    if AUTH_TOKEN is not None:          # 인증이 켜져 있으면 토큰 쿠키가 다른 도메인으로 가지 않습니다
        return True
    raw = (headers.get("host") or "").strip().lower()
    if not raw:
        return True
    from urllib.parse import urlsplit
    try:
        name = urlsplit("//" + raw).hostname or ""
    except ValueError:
        return False
    if name in _ALLOWED_HOSTS or "*" in _ALLOWED_HOSTS:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return ("." not in name or name.endswith(_LAN_SUFFIXES)
            or name == socket.gethostname().lower())


HOST_REFUSED = ("이 주소 이름으로는 접속을 받지 않습니다 (인증이 꺼져 있을 때 다른 사이트가 이 PC 를 조종하는 것을 막기 위함) — "
                "IP 주소로 접속하거나, 서버를 OPENMIMIC_ALLOWED_HOSTS=이름 으로 켜세요")


# 팔(시리얼)·GPU 를 잡는 '시작' 요청들은 한 번에 하나씩 처리합니다.
# 검사(exclusive_busy)와 시작 사이에 await 가 있어서, 두 번 누르면 둘 다 검사를 통과해
# 같은 포트를 두 번 여는 경쟁이 생기기 때문입니다.
_START_PATHS = {"/api/record", "/api/rollout", "/api/train", "/api/setup/probe", "/api/setup/watch",
                "/api/setup/motors/start", "/api/setup/armcheck/start", "/api/wizard/assign",
                "/api/wizard/verify/start", "/api/wizard/import_calib", "/api/wizard/mode",
                "/api/setup/config", "/api/calib/start", "/api/calib/factory", "/api/wizard/robot",
                "/api/envs/activate", "/api/envs/save_as", "/api/ov/convert",
                "/api/envs/rename", "/api/envs/delete", "/api/hub/push", "/api/hub/pull",
                "/api/projects/save", "/api/projects/activate", "/api/projects/delete",
                # 데이터셋·모델을 바꾸는 요청 — 확인(사용 중인가)과 실행 사이에 다른 시작 요청이 끼지 않게
                "/api/train/resume", "/api/delete_checkpoint"}
_START_PREFIXES = ("/api/install/", "/api/dataset/repair/", "/api/delete/", "/api/delete_dataset/",
                   "/api/rename_dataset/")
_START_GATE = asyncio.Lock()


@app.middleware("http")
async def guard_middleware(request: Request, call_next):
    if not host_ok(request.headers):
        return JSONResponse({"error": HOST_REFUSED}, status_code=403)
    if request.method == "POST":
        if not _same_origin(request.headers):
            return JSONResponse({"error": "다른 사이트에서 온 요청은 받지 않습니다"}, status_code=403)
        if request.url.path in _START_PATHS or request.url.path.startswith(_START_PREFIXES):
            async with _START_GATE:
                return await call_next(request)
    return await call_next(request)


# ----------------------------- 한/영 전환 ------------------------------------
# 화면 문자열은 소스에 한국어로 있습니다. 영어를 고르면(쿠키 openmimic_lang=en) 서버가 내보내는 HTML·JS·JSON 에서
# 한국어 조각을 openmimic_i18n_en.json 사전으로 바꿉니다 (긴 조각부터 한 번에). 사전 값에는 따옴표·<>{}·역슬래시가
# 없어서 JS 문자열·JSON 안에서 바꿔도 문법이 깨지지 않습니다. 사전에 없는 조각은 한국어 그대로 남습니다.
I18N_FILE = Path(__file__).resolve().parent / "openmimic_i18n_en.json"
LANG_COOKIE = "openmimic_lang"
DEFAULT_LANG = "en" if os.environ.get("OPENMIMIC_LANG", "").lower().startswith("en") else "ko"
_I18N = {"mtime": None, "rx": None, "map": {}}


def _trie_pattern(keys):
    """낱말들을 접두사 나무(trie) 모양의 정규식 하나로. 'A|AB|ABC…' 를 길이순으로 늘어놓은 것과 같은 것을 찾되
    (같은 자리에서 가장 긴 낱말), 1,600개 낱말을 한 글자씩 모두 시험하지 않아 영어 화면 번역이 몇 배 빠릅니다."""
    trie = {}
    for k in keys:
        node = trie
        for ch in k:
            node = node.setdefault(ch, {})
        node[""] = {}

    def build(node):
        lit = []
        while "" not in node and len(node) == 1:      # 갈림길이 없는 구간은 글자를 그대로 이어 붙입니다 (괄호 깊이를 줄임)
            ch, node = next(iter(node.items()))
            lit.append(re.escape(ch))
        alts = [re.escape(ch) + build(sub) for ch, sub in node.items() if ch]
        if not alts:
            tail = ""
        elif "" in node:
            tail = "(?:" + "|".join(alts) + ")?"         # 더 긴 낱말을 먼저(욕심), 안 되면 여기서 끝
        else:
            tail = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return "".join(lit) + tail

    return build(trie)


_I18N_CHECK_S = 2.0       # 사전 파일이 바뀌었는지 이 간격으로만 봅니다 (JSON 문자열마다 stat 하지 않게)


def _i18n():
    now = time.monotonic()
    if _I18N["rx"] is not None and now - _I18N.get("checked", 0.0) < _I18N_CHECK_S:
        return _I18N
    _I18N["checked"] = now
    try:
        m = I18N_FILE.stat().st_mtime
    except OSError:
        return None
    if _I18N["mtime"] != m:            # 사전을 고치면 재시작 없이 반영
        d = load_json(I18N_FILE, {})
        keys = [k for k in d if k and d[k] is not None]
        _I18N.update(mtime=m, map=d, rx=re.compile(_trie_pattern(keys)) if keys else None)
        _to_en_cached.cache_clear()
    return _I18N


_JOSA = set("을를이가은는에로와과의도만")


def _hangul(ch):
    return bool(ch) and "\uac00" <= ch <= "\ud7a3"


def to_en(text):
    t = _i18n()
    if not t or t["rx"] is None:
        return text
    # 짧은 조각만 캐시합니다 — 작업 로그 화면처럼 매번 내용이 다른 긴 페이지까지 담으면 캐시가 수백 MB 로 커집니다
    if len(text) <= 16_000:
        return _to_en_cached(text)          # 같은 화면·같은 문구는 다시 번역하지 않습니다 (사전이 바뀌면 비움)
    return _to_en(text, t)


@functools.lru_cache(maxsize=4096)
def _to_en_cached(text):
    return _to_en(text, _I18N)


def _to_en(text, t):

    def rep(mt):
        k, v = mt.group(0), t["map"][mt.group(0)]
        a = text[mt.start() - 1] if mt.start() else ""
        z = text[mt.end()] if mt.end() < len(text) else ""
        # 한 글자 낱말(대·분·초·회·예·의)은 다른 낱말 속에서도 맞습니다 (그대로 → 그cam(s)로, 초기화 → s기화).
        # 앞뒤에 한글이 붙어 있으면 낱말의 일부이므로 바꾸지 않습니다 (2대 · 3분 · '예' 만 바뀜)
        if len(k) == 1 and (_hangul(a) or _hangul(z)):
            return k
        if not v.strip():
            return v
        # 한국어는 조사를 태그·영문 뒤에 붙여 씁니다 (<b>설정 저장</b>을 → </b> to apply) — 영어는 띄어야 합니다
        lt = text.rfind("<", 0, mt.start())
        closing = a == ">" and lt >= 0 and text.startswith("</", lt)      # </b>을 → 띄움, <b>저장 → 안 띄움
        if a and v[0].isalnum() and (closing or a in ")]}" or (a.isascii() and a.isalnum())
                                     or (a in "'\"`" and k[0] in _JOSA)):
            v = " " + v
        if v[-1].isalnum() and z.isascii() and z.isalnum():
            v += " "
        return v
    return t["rx"].sub(rep, text)


# 사용자가 입력한 글(작업 설명 task, 설정값, 메모)은 번역하면 저장할 때 망가지므로 건드리지 않습니다.
I18N_KEEP_KEYS = {"task", "tasks", "default_task", "config", "note", "notes", "memo", "desc", "description",
                  # 경로·장치 이름 — 폴더 이름에 한국어(예: 사용자 이름)가 있으면 사전이 그 글자를 바꿔 경로가 깨집니다
                  "dev", "by_id", "by_path", "path", "saved_path", "port", "index_or_path"}
_I18N_KEEP_HTML = re.compile(r'(\svalue="[^"]*"|<textarea[^>]*>.*?</textarea>)', re.S)


# 탭·작업 상태·페이지 제목처럼 짧은 낱말은 사전에 넣으면 문장 속 같은 낱말까지 바뀌므로, 자리를 정해 따로 바꿉니다.
NAV_EN = {"셋업": "Setup", "캘리브레이션": "Calibration", "제어": "Control", "수집": "Collect", "데이터셋": "Datasets",
          "학습": "Training", "모델": "Models", "실행": "Rollout", "프로젝트": "Projects", "허브": "Hub", "작업": "Jobs",
          "더보기": "More", "대기": "Idle", "클라우드 학습": "Cloud training", "포트 감시": "Port watch", "설치": "Install",
          "OpenVINO 변환": "OpenVINO convert", "복구": "Repair", "삭제": "Delete",
          # 표 머리·입력칸 이름표·작은 제목 — 한 낱말짜리라 자리를 정해 바꿉니다
          "로봇": "Robot", "크기": "Size", "상태": "Status", "시작": "Started", "종류": "Kind", "폭": "Span",
          "정책": "Policy", "배치": "Batch", "step 수": "Steps", "녹화": "Recording",
          # 큰 탭·하위 탭
          "데이터": "Data", "포트·카메라": "Ports & cameras", "새 학습": "New training", "셋업 마법사": "Setup wizard",
          "끝남": "Done", "실행 중": "Running", "전체화면": "Fullscreen", "현재값": "Current",
          "재생": "Replay", "데이터셋 편집": "Dataset edit", "회전": "Rotation"}
_NAV_RE = re.compile(r'(<span class=(?:tl|jobk)[^>]*>|<h2>|<b class=gsname>|<th[^>]*>|<p class=eyebrow>|<label class=f>'
                     r'|<a class=btnlink [^>]*>|<a href="/[^"]*">)'
                     r'([^<]+?)( ?</span>| ?</h2>| ?</b>| ?</th>| ?</p>| <| ?</a>)')


def to_en_html(text):
    """HTML·JS — 입력칸의 value="..." 와 textarea 내용(사용자 글)은 남기고 나머지만 바꿉니다."""
    text = _NAV_RE.sub(lambda m: m.group(1) + NAV_EN.get(m.group(2).strip(), m.group(2)) + m.group(3), text)
    parts = _I18N_KEEP_HTML.split(text)
    return "".join(x if i % 2 else to_en(x) for i, x in enumerate(parts))


def to_en_obj(o, key=None):
    """JSON — 문자열 값만 바꾸고 I18N_KEEP_KEYS 아래는 그대로 둡니다."""
    if key in I18N_KEEP_KEYS:
        return o
    if isinstance(o, str):
        return to_en(o)
    if isinstance(o, list):
        return [to_en_obj(x) for x in o]
    if isinstance(o, dict):
        return {k: to_en_obj(v, k) for k, v in o.items()}
    return o


def to_en_json(text):
    try:
        o = json.loads(text)
    except ValueError:
        return to_en(text)
    return json.dumps(to_en_obj(o), ensure_ascii=False)


def lang_of(cookies):
    v = (cookies or {}).get(LANG_COOKIE)
    return v if v in ("ko", "en") else DEFAULT_LANG


@app.middleware("http")
async def i18n_middleware(request: Request, call_next):
    resp = await call_next(request)
    if lang_of(request.cookies) != "en":
        return resp
    ct = resp.headers.get("content-type", "")
    if not (ct.startswith("text/html") or ct.startswith("application/json")):
        return resp                    # 영상·MJPEG·tar 다운로드 등은 그대로 흘림
    body = b"".join([chunk async for chunk in resp.body_iterator])
    text = body.decode("utf-8", "replace")
    conv = to_en_json if ct.startswith("application/json") else to_en_html
    # 큰 화면은 스레드에서 — 번역하는 동안 이벤트 루프(제어 탭 E-STOP·카메라 스트림)가 멈추지 않게
    out = (conv(text) if len(text) < 4096 else await asyncio.to_thread(conv, text)).encode("utf-8")
    r = Response(out, status_code=resp.status_code)
    # dict 로 옮기면 Set-Cookie 가 여러 개일 때 하나만 남습니다 — 원래 헤더를 그대로(길이만 새로) 옮깁니다
    r.raw_headers = [(k, v) for k, v in resp.raw_headers if k.lower() != b"content-length"] + \
        [(b"content-length", str(len(out)).encode())]
    return r


@app.get("/lang")
def switch_lang(request: Request, to: str = ""):
    """한/영 버튼 — 지금과 반대로(또는 to=ko|en) 바꾸고 보던 화면으로 돌아갑니다."""
    from urllib.parse import urlsplit
    new = to if to in ("ko", "en") else ("ko" if lang_of(request.cookies) == "en" else "en")
    ref = urlsplit(request.headers.get("referer") or "/")
    back = (ref.path or "/") + (f"?{ref.query}" if ref.query else "")
    if not back.startswith("/") or back.startswith("//") or back.startswith("/lang"):
        back = "/"
    r = RedirectResponse(back, status_code=303)
    r.set_cookie(LANG_COOKIE, new, max_age=10 * 365 * 86400, samesite="lax")
    return r


def ws_authed(sock: WebSocket):
    if not _same_origin(sock.headers) or not host_ok(sock.headers):
        return False
    return AUTH_TOKEN is None or token_ok(sock.cookies.get(COOKIE))


# ----------------------------- 유틸 -----------------------------------------
def esc(s):
    return html.escape(str(s), quote=True)


def js(v):
    """<script> 블록 안에 박는 JSON 리터럴. (HTML 속성에는 쓰지 말 것 — jsattr 사용)"""
    return json.dumps(v, ensure_ascii=False).replace("</", "<\\/")


def jsattr(v):
    """onclick="..." 같은 HTML 속성 안에 박는 JSON 리터럴.
    js() 를 그대로 쓰면 JSON 의 " 가 속성 따옴표를 닫아버립니다."""
    return html.escape(json.dumps(v, ensure_ascii=False), quote=True)


def safe_name(s):
    # '.' / '..' 은 정규식은 통과하지만 경로로 쓰면 상위 폴더가 됩니다
    return bool(s) and NAME_RE.fullmatch(s) is not None and s.strip(".") != "" and P.name_ok(s)


def load_json(p, default):
    try:
        return json.loads(P.read_text(p))
    except Exception:
        return default


def _atomic_write(p, text):
    """임시 파일에 쓰고 바꿔치기(P.replace_file) — 쓰는 도중에 다른 스레드가 읽어도 빈/반쪽 파일을 보지 않습니다.
    (반쪽 파일을 읽으면 load_json 이 기본값을 돌려주고, 그걸 다시 저장하면 전부 지워집니다)"""
    p = Path(p)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    P.replace_file(tmp, p)


def save_json(p, obj):
    _atomic_write(p, json.dumps(obj, indent=1, ensure_ascii=False))


META_LOCK = threading.Lock()     # 마크처럼 스레드풀에서 동시에 읽고-고치고-쓰는 파일용


def load_marks():
    return load_json(MARKS_FILE, {})


def save_marks(m):
    save_json(MARKS_FILE, m)


# ----------------------------- 환경 · 프로젝트 · 데이터셋 메타 ------------------
# 환경 = 하드웨어 구성 한 벌(모드·포트·캘리브 id·카메라·fps).
# 활성 환경은 언제나 openmimic_config.json 입니다 — 나머지 코드는 이 파일만 봅니다.
# 이름 붙은 사본을 openmimic_envs/<이름>.json 에 두고, 전환하면 그 사본을 활성 설정으로 복사합니다.
ENV_DIR = PROJ / "openmimic_envs"
PROJECTS_FILE = PROJ / "openmimic_projects.json"
DSMETA_FILE = PROJ / "openmimic_dsmeta.json"
DEFAULT_ENV = "default"


def env_name():
    return (CFG or {}).get("env_name") or DEFAULT_ENV


def _env_file(name):
    if not safe_name(name):
        raise ValueError("환경 이름은 영문/숫자/._- 만")
    return ENV_DIR / f"{name}.json"


def _env_summary(name, cfg, mtime=None):
    arms = [{"side": a.get("side"), "follower_port": a.get("follower_port", ""),
             "leader_port": a.get("leader_port", ""),
             "follower_id": a.get("follower_id", ""), "leader_id": a.get("leader_id", ""),
             "cameras": sorted((a.get("cameras") or {}).keys())}
            for a in (cfg.get("arms") or []) if isinstance(a, dict)]
    return {"name": name, "robot": cfg.get("robot") or "so101", "mode": cfg.get("mode", "single"), "arms": arms,
            "cameras": sorted((cfg.get("cameras") or {}).keys()), "fps": cfg.get("fps"),
            "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)) if mtime else "",
            "active": name == env_name()}


def _write_active_config(cfg):
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    merged.update(cfg)
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(CONFIG_FILE, json.dumps(merged, indent=2, ensure_ascii=False))
    _rebind(load_config())


def sync_active_env():
    """활성 설정을 그 이름의 환경 파일에도 씁니다 (Setup 저장 때마다)."""
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(CFG))
    cfg["env_name"] = env_name()
    save_json(_env_file(env_name()), cfg)


def list_envs():
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    if not _env_file(env_name()).exists():
        sync_active_env()                 # 처음 켤 때 지금 설정이 'default' 환경이 됩니다
    out = []
    for f in sorted(ENV_DIR.glob("*.json")):
        cfg = load_json(f, None)
        if isinstance(cfg, dict) and safe_name(f.stem):
            out.append(_env_summary(f.stem, cfg, f.stat().st_mtime))
    return out


def activate_env(name):
    cfg = load_json(_env_file(name), None)
    if not isinstance(cfg, dict):
        raise ValueError(f"환경 없음: {name}")
    cfg["env_name"] = name
    err = validate_config(cfg)
    if err:
        raise ValueError(f"환경 '{name}' 의 설정이 올바르지 않습니다: {err}")
    _write_active_config(cfg)


def save_env_as(name):
    if _env_file(name).exists():
        raise ValueError(f"이미 있는 환경 이름: {name}")
    cfg = json.loads(json.dumps(CFG))
    cfg["env_name"] = name
    _write_active_config(cfg)
    sync_active_env()


def rename_env(old, new):
    src, dst = _env_file(old), _env_file(new)
    if not src.exists():
        raise ValueError(f"환경 없음: {old}")
    if dst.exists():
        raise ValueError(f"이미 있는 환경 이름: {new}")
    cfg = load_json(src, {})
    cfg["env_name"] = new
    save_json(dst, cfg)
    src.unlink()
    if old == env_name():
        c = json.loads(json.dumps(CFG))
        c["env_name"] = new
        _write_active_config(c)
    meta = load_dsmeta()
    for m in meta.values():
        if m.get("env") == old:
            m["env"] = new
    save_dsmeta(meta)
    d = load_projects()
    for pr in d["projects"].values():
        if pr.get("env") == old:
            pr["env"] = new
    save_projects(d)


def delete_env(name):
    """환경을 지웁니다. 사용 중인 환경이면 먼저 다른 환경(default 우선)으로 전환합니다.
    캘리브레이션 파일·데이터셋은 그대로 둡니다."""
    f = _env_file(name)
    if not f.exists():
        raise ValueError(f"환경 없음: {name}")
    if name == env_name():
        _switch_away(name)
    f.unlink()


def _switch_away(name):
    """name 이 아닌 환경으로 전환 — default 를 먼저, 없거나 설정이 맞지 않으면 다른 환경."""
    others = [DEFAULT_ENV] + sorted(x.stem for x in ENV_DIR.glob("*.json"))
    for e in others:
        if e != name and safe_name(e) and _env_file(e).exists():
            try:
                activate_env(e)
                return
            except ValueError:
                continue
    raise ValueError("남은 환경이 없어 지울 수 없습니다 — 새 환경(또는 새 프로젝트)을 먼저 만드세요")


def blank_env_config(name, robot, mode, task=""):
    """새 프로젝트용 빈 환경 — 포트·카메라 없이, 캘리브 id 는 '<이름>_follower' 처럼 프로젝트마다 따로 둡니다.
    그래서 새 프로젝트는 셋업(포트 → 캘리브레이션 → 확인)을 처음부터 합니다."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg.update({"robot": robot, "mode": mode, "env_name": name, "cameras": {}})
    if task:
        cfg["default_task"] = task
    sides = ("main",) if mode == "single" else ("left", "right")
    cfg["arms"] = [{"side": sd, "follower_port": "", "leader_port": "",
                    "follower_id": f"{name}_follower" + ("" if sd == "main" else f"_{sd}"),
                    "leader_id": f"{name}_leader" + ("" if sd == "main" else f"_{sd}"),
                    "cameras": {}} for sd in sides]
    return cfg


def create_env(name, robot, mode, task=""):
    if _env_file(name).exists():
        raise ValueError(f"이미 있는 환경 이름: {name}")
    cfg = blank_env_config(name, robot, mode, task)
    err = validate_config(cfg)
    if err:
        raise ValueError(f"새 환경 설정 오류: {err}")
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    save_json(_env_file(name), cfg)


def leave_old_sim_env():
    """예전 판의 가상 장치 환경(포트 sim://…)이 사용 중이면 그 전에 쓰던 환경으로 돌아갑니다.
    돌아갈 환경이 없으면 포트를 비운 기본 환경으로 둡니다 (가상 장치 기능은 없어졌습니다)."""
    if not any(str(a.get(f"{r}_port") or "").startswith("sim://") for a in ARM_CFGS.values()
               for r in ("follower", "leader")):
        return
    for name in (CFG.get("sim_prev_env"), DEFAULT_ENV):
        if name and safe_name(name) and name != env_name() and _env_file(name).exists():
            try:
                activate_env(name)
                print(f"[openmimic] 예전 가상 장치 환경에서 '{name}' 환경으로 돌아왔습니다")
                return
            except ValueError:
                pass
    cfg = json.loads(json.dumps(CFG))
    cfg.pop("sim_prev_env", None)
    cfg["env_name"] = DEFAULT_ENV if not _env_file(DEFAULT_ENV).exists() else f"{DEFAULT_ENV}-{time.strftime('%Y%m%d')}"
    bi = cfg.get("mode") == "bimanual"
    for a in cfg["arms"]:
        sfx = f"_{a['side']}" if bi else ""
        a.update({"follower_port": "", "leader_port": "", "follower_id": f"follower{sfx}",
                  "leader_id": f"leader{sfx}", "cameras": {}})
    cfg["cameras"] = {}
    _write_active_config(cfg)
    sync_active_env()
    print(f"[openmimic] 예전 가상 장치 환경을 비우고 '{env_name()}' 환경으로 바꿨습니다 — 셋업에서 팔을 다시 연결하세요")


# 데이터셋 메타 — lerobot 파일은 건드리지 않고 OpenMimic 쪽에만 둡니다 {데이터셋: {env, created}}
def load_dsmeta():
    d = load_json(DSMETA_FILE, {})
    return d if isinstance(d, dict) else {}


def save_dsmeta(d):
    save_json(DSMETA_FILE, d)


# 프로젝트 = 한 가지 태스크 묶음 {task, env, datasets[], models[]}.
# 데이터셋·모델은 한 프로젝트에만 속합니다. 프로젝트가 없거나 '전체' 면 지금과 똑같이 동작합니다.
def load_projects():
    d = load_json(PROJECTS_FILE, {})
    if not isinstance(d, dict):
        d = {}
    d.setdefault("active", "")
    d.setdefault("projects", {})
    for pr in d["projects"].values():
        pr.setdefault("task", "")
        pr.setdefault("env", "")
        pr.setdefault("datasets", [])
        pr.setdefault("models", [])
    if d["active"] not in d["projects"]:
        d["active"] = ""
    return d


def save_projects(d):
    save_json(PROJECTS_FILE, d)


def active_project():
    d = load_projects()
    name = d["active"]
    return (name, d["projects"][name]) if name else ("", None)


def _touch(pr):
    pr["updated"] = time.strftime("%Y-%m-%d %H:%M")


def project_of(kind, item):
    """kind: 'datasets' | 'models'"""
    for name, pr in load_projects()["projects"].items():
        if item in pr[kind]:
            return name
    return ""


def assign_to_project(kind, item, project):
    """item 을 project 로 옮깁니다 (빈 문자열이면 미분류)."""
    d = load_projects()
    if project and project not in d["projects"]:
        raise ValueError(f"프로젝트 없음: {project}")
    for pr in d["projects"].values():
        if item in pr[kind]:
            pr[kind].remove(item)
            _touch(pr)
    if project:
        d["projects"][project][kind].append(item)
        _touch(d["projects"][project])
    save_projects(d)


def rename_in_projects(kind, old, new):
    d = load_projects()
    for pr in d["projects"].values():
        if old in pr[kind]:
            pr[kind] = [new if x == old else x for x in pr[kind]]
            _touch(pr)
    save_projects(d)


def _clamp_int(v, default, lo, hi):
    try:
        n = int(v)
    except (TypeError, ValueError):
        n = default
    return max(lo, min(hi, n))


_ICON_CACHE = {}


def _solid_png(size, rgb):
    """의존성 없는 단색 PNG (PIL 없을 때 폴백)."""
    import struct
    import zlib
    w = h = size
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes((r, g, b)) * w for _ in range(h))

    def chunk(t, d):
        return (struct.pack(">I", len(d)) + t + d
                + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def icon_png(size):
    """앱 아이콘 PNG 생성 (PIL 있으면 로봇팔 마크, 없으면 단색)."""
    if size in _ICON_CACHE:
        return _ICON_CACHE[size]
    try:
        import io
        from PIL import Image, ImageDraw
        S = size
        img = Image.new("RGB", (S, S), (15, 18, 22))
        d = ImageDraw.Draw(img)
        pad = int(S * 0.11)
        rad = int(S * 0.22)
        d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=rad,
                            fill=(44, 66, 87), outline=(93, 157, 214), width=max(2, S // 36))
        lw = max(3, S // 12)
        pts = [(S * 0.40, S * 0.72), (S * 0.40, S * 0.50), (S * 0.63, S * 0.40)]
        d.line(pts, fill=(93, 157, 214), width=lw, joint="curve")
        for x, y in pts:
            r = lw * 0.6
            d.ellipse([x - r, y - r, x + r, y + r], fill=(93, 157, 214))
        gx, gy, gr = S * 0.63, S * 0.40, S * 0.085
        d.ellipse([gx - gr, gy - gr, gx + gr, gy + gr],
                  outline=(220, 234, 254), width=max(2, S // 40))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        data = buf.getvalue()
    except Exception:
        data = _solid_png(size, (44, 66, 87))
    _ICON_CACHE[size] = data
    return data


def dir_size(root: Path):
    """폴더의 총 바이트와 파일 수. 심볼릭 링크는 따라가지 않습니다 (중복 계산 방지)."""
    total = count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not P.is_link(Path(dirpath) / d)]   # Windows 정션(checkpoints/last)
        for name in filenames:
            f = Path(dirpath) / name
            if f.is_symlink():
                continue
            try:
                total += f.stat().st_size
                count += 1
            except OSError:
                pass
    return total, count


def human_bytes(n):
    v = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if v < 1024 or unit == "GB":
            return f"{int(v)} {unit}" if unit == "B" else f"{v:.1f} {unit}"
        v /= 1024
    return f"{v:.1f} GB"


def list_datasets(sizes=False):
    """sizes=True 일 때만 폴더 크기·파일 수를 셉니다 (데이터셋 목록 화면만 씀) — 다른 화면은 이름·에피소드 수면 되는데
    PNG 프레임이 남은 데이터셋은 파일이 수만 개라 셀 때마다 오래 걸립니다."""
    out = []
    if DATA_ROOT.exists():
        for d in sorted(DATA_ROOT.iterdir()):
            if d.name.startswith("."):      # .hub_<이름> = 허브에서 받는 중 (다 받으면 이름이 바뀜) — 미완성이라 숨김
                continue
            if (d / "meta/info.json").exists():
                info = load_json(d / "meta/info.json", {})
                nbytes, nfiles = dir_size(d) if sizes else (0, 0)
                out.append({"name": d.name,
                            "episodes": info.get("total_episodes", "?"),
                            "frames": info.get("total_frames", "?"),
                            "fps": info.get("fps", "?"),
                            "robot_type": info.get("robot_type", ""),
                            "version": info.get("codebase_version", "?"),
                            "bytes": nbytes, "files": nfiles})
    return out


def dataset_unfinalized(ds):
    """녹화가 끊겨 meta/episodes 색인이 없거나 info.json 과 개수가 안 맞는 데이터셋 (수집 중인 것은 제외 — 그건 끝날 때 씀)"""
    root = DATA_ROOT / ds
    if not (root / "meta/info.json").is_file() or dataset_busy(ds):
        return False
    # v2.x 는 meta/episodes.jsonl 이 원래 형식이라 대상이 아닙니다 (v3.0 만 meta/episodes/*.parquet)
    if load_json(root / "meta/info.json", {}).get("codebase_version") != "v3.0":
        return False
    ep = root / "meta" / "episodes"
    files = sorted(ep.rglob("*.parquet")) if ep.is_dir() else []
    if not files:
        return True
    # 이어서 수집하다 끊긴 경우: lerobot 은 에피소드마다 info.json 의 total_episodes 를 올리지만 색인은 10개씩 모아 쓰므로,
    # 색인은 읽히는데 개수가 모자라거나(아직 안 쓴 것) 마지막 색인 파일이 꼬리 없이 남습니다(쓰던 중) — 둘 다 복구 대상
    try:
        import pyarrow.parquet as pq
        rows = sum(pq.read_metadata(f).num_rows for f in files)
    except ImportError:
        return False
    except Exception:      # noqa: BLE001 — 꼬리(footer) 없는 parquet
        return True
    return rows != load_json(root / "meta/info.json", {}).get("total_episodes", rows)


REPAIR_PY = Path(__file__).resolve().parent / "tools_dsrepair.py"


@app.post("/api/dataset/repair/{ds}")
def api_dataset_repair(ds: str):
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    busy = dataset_busy(ds)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    try:
        jid = start_job("repair", [sys.executable, str(REPAIR_PY), str(DATA_ROOT / ds)],
                        spec={"root": str(DATA_ROOT / ds)})
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


def checkpoint_robot_type(rel):
    """pretrained_model/train_config.json → dataset.repo_id → 로컬 데이터셋 robot_type (best-effort)."""
    tc = load_json(OUT_ROOT / rel / "train_config.json", {})
    repo = ((tc.get("dataset") or {}).get("repo_id") or "")
    name = repo.split("/", 1)[-1] if repo else ""
    if not safe_name(name):
        return ""
    return load_json(DATA_ROOT / name / "meta/info.json", {}).get("robot_type", "")


def list_checkpoints():
    """outputs/*/checkpoints/*/pretrained_model 탐색.
    'last'가 숫자 체크포인트를 가리키는 심볼릭 링크면 중복 제거(숫자 쪽 유지)."""
    entries = []   # (rel, is_last, real_target)
    for run in sorted(OUT_ROOT.iterdir()) if OUT_ROOT.exists() else []:
        ck = run / "checkpoints"
        if not ck.is_dir():
            continue
        for step in sorted(ck.iterdir()):
            pm = step / "pretrained_model"
            if pm.is_dir():
                rel = f"{run.name}/checkpoints/{step.name}/pretrained_model"
                entries.append((rel, step.name == "last", str(pm.resolve())))
    entries.sort(key=lambda e: (e[2], e[1]))
    seen, found = set(), []
    for rel, _is_last, real in entries:
        if real in seen:
            continue
        seen.add(real)
        found.append(rel)
    found.sort(key=lambda r: ("/last/" not in f"/{r}/", r))
    return found


def episodes_df(ds):
    if not safe_name(ds):
        return pd.DataFrame()
    files = sorted(glob.glob(str(DATA_ROOT / ds / "meta/episodes/*/*.parquet")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files]).reset_index(drop=True)


def video_keys(df):
    return sorted({m.group(1) for c in df.columns
                   if (m := re.match(r"videos/(.+)/from_timestamp", c))})


def ep_video_segments(df, ep):
    row = df[df["episode_index"] == ep]
    if row.empty:
        return []
    row = row.iloc[0]
    segs = []
    for k in video_keys(df):
        try:
            chunk = int(row.get(f"videos/{k}/chunk_index", 0))
            fidx = int(row.get(f"videos/{k}/file_index", 0))
            segs.append({"cam": k.split(".")[-1],
                         "path": f"{k}/chunk-{chunk:03d}/file-{fidx:03d}.mp4",
                         "from": float(row.get(f"videos/{k}/from_timestamp", 0)),
                         "to": float(row.get(f"videos/{k}/to_timestamp", 0))})
        except Exception:
            continue
    # 전경 카메라(top 등)를 앞에 — 썸네일·첫 칸에 손목 카메라보다 알아보기 쉽습니다
    segs.sort(key=lambda sg: (0 if sg["cam"] in ("top", "overview", "front", "scene") else 1, sg["cam"]))
    return segs


# ----------------------------- lerobot CLI 인자 생성 --------------------------
def cli_str(v):
    """사람이 쓴 글(태스크 설명 등)을 lerobot CLI 값으로. draccus 는 값을 YAML 로 읽어 'a: b' 는 사전, 'yes' 는 참/거짓,
    ' #' 뒤는 주석으로 바꿉니다 — JSON 문자열(큰따옴표·이스케이프)은 YAML 에서도 같은 문자열이라 그대로 전달됩니다."""
    return json.dumps(str(v))


def _cam_cli(specs):
    """draccus 가 파싱하는 카메라 dict 리터럴 (셸을 안 거치므로 따옴표 없음)."""
    items = []
    for name, s in specs.items():
        idx, backend = P.resolve_camera(s["index_or_path"])
        idx = idx if isinstance(idx, int) else str(idx)
        fc = cam_fourcc(s)
        w, h = cam_out_wh(s)
        r = cam_rotation(s)
        items.append(f"{name}: {{type: opencv, index_or_path: {idx}, "
                     f"width: {w}, height: {h}, fps: {int(s['fps'])}"
                     + (f", rotation: {r}" if r else "")
                     + (f", fourcc: {fc}" if fc else "") + (f", backend: {backend}" if backend is not None else "")
                     + "}")
    return "{" + ", ".join(items) + "}"


# ----------------------------- 기종 (SO-ARM101 / OMX) -------------------------
# 기종마다 다른 것은 전부 이 표에 둡니다. 나머지 코드는 kind() 로 꺼내 씁니다.
# 한팔/양팔(mode) 과는 독립 — 두 기종 모두 한팔·양팔을 지원합니다.
ROBOT_KINDS = {
    "so101": {
        "label": "SO-ARM101",
        "follower": ("lerobot.robots.so_follower", "SOFollower", "SOFollowerRobotConfig"),
        "leader": ("lerobot.teleoperators.so_leader", "SOLeader", "SOLeaderTeleopConfig"),
        "bi_follower": ("lerobot.robots.bi_so_follower", "BiSOFollower", "BiSOFollowerConfig"),
        "bi_leader": ("lerobot.teleoperators.bi_so_leader", "BiSOLeader", "BiSOLeaderConfig"),
        "arm_cfg": ("lerobot.robots.so_follower", "SOFollowerConfig"),
        "leader_arm_cfg": ("lerobot.teleoperators.so_leader", "SOLeaderConfig"),
        "cli": {"follower": "so101_follower", "leader": "so101_leader",
                "bi_follower": "bi_so_follower", "bi_leader": "bi_so_leader"},
        "calib_dir": {"follower": "robots/so_follower", "leader": "teleoperators/so_leader"},
        "robot_type": {"single": "so_follower", "bi": "bi_so_follower"},
        "types": {"single": {"so_follower", "so101_follower", "so100_follower"},
                  "bi": {"bi_so_follower", "bi_so101_follower", "bi_so100_follower"}},
        "use_degrees": True,          # 관절값 단위: ° (그리퍼만 0~100)
        "deg_per_unit": 1.0,
        "unit": "°",
        "bus": ("lerobot.motors.feetech", "FeetechMotorsBus"),
        "homing_sign": 1,             # Feetech: Present = Actual - Homing_Offset
        "leader_torque": False,       # SO 리더는 토크를 쓰지 않습니다
        "calib": "range",             # 관절 범위를 손으로 기록
        "urdf": "so101.urdf",
        "plugin": None,
    },
    "omx": {
        "label": "OMX",
        "follower": ("lerobot.robots.omx_follower", "OmxFollower", "OmxFollowerConfig"),
        "leader": ("lerobot.teleoperators.omx_leader", "OmxLeader", "OmxLeaderConfig"),
        # 양팔은 lerobot 에 없어서 이 레포의 plugins/ (lerobot_conda.sh 가 설치)
        "bi_follower": ("lerobot_robot_bi_omx", "BiOmxFollower", "BiOmxFollowerConfig"),
        "bi_leader": ("lerobot_teleoperator_bi_omx", "BiOmxLeader", "BiOmxLeaderConfig"),
        "arm_cfg": ("lerobot_robot_bi_omx", "OmxArmConfig"),
        "leader_arm_cfg": ("lerobot_teleoperator_bi_omx", "OmxLeaderArmConfig"),
        "cli": {"follower": "omx_follower", "leader": "omx_leader",
                "bi_follower": "bi_omx_follower", "bi_leader": "bi_omx_leader"},
        "calib_dir": {"follower": "robots/omx_follower", "leader": "teleoperators/omx_leader"},
        "robot_type": {"single": "omx_follower", "bi": "bi_omx_follower"},
        "types": {"single": {"omx_follower"}, "bi": {"bi_omx_follower"}},
        # omx_leader 는 -100~100 고정(use_degrees 없음) — 팔로워도 맞춰야 리더를 그대로 따라갑니다
        "use_degrees": False,
        "deg_per_unit": 360.0 / 200.0,   # 0~4095 전체 = -100~100 → 1 단위 ≈ 1.8°
        "unit": "",
        "bus": ("lerobot.motors.dynamixel", "DynamixelMotorsBus"),
        "homing_sign": -1,            # Dynamixel: Present = Actual + Homing_Offset
        "leader_torque": True,        # OMX 리더 그리퍼는 전류 제어로 토크가 걸려 있습니다 (트리거 방식)
        "calib": "factory",           # lerobot 이 공장값(오프셋 0, 0~4095)을 씁니다 — 범위 기록 없음
        "urdf": "omx_f.urdf",
        "plugin": ("lerobot_robot_bi_omx", "lerobot_teleoperator_bi_omx"),
    },
}
DEFAULT_ROBOT = "so101"


def robot_key(cfg=None):
    r = (cfg if cfg is not None else CFG).get("robot") or DEFAULT_ROBOT
    return r if r in ROBOT_KINDS else DEFAULT_ROBOT


def kind(cfg=None):
    return ROBOT_KINDS[robot_key(cfg)]


_PLUGIN_DIR = Path(__file__).resolve().parent / "plugins"


def _load(mod, name):
    """kind 표의 (모듈, 이름) 을 import. 양팔 OMX 플러그인이 pip 로 안 깔려 있으면 레포의 plugins/ 에서 찾습니다
    (OpenMimic 자신은 이걸로 충분하지만, lerobot CLI(롤아웃) 는 설치돼 있어야 합니다)."""
    import importlib
    try:
        m = importlib.import_module(mod)
    except ModuleNotFoundError:
        pdir = _PLUGIN_DIR / mod
        if not (pdir / mod / "__init__.py").exists():
            raise
        sys.path.insert(0, str(pdir))
        m = importlib.import_module(mod)
    return getattr(m, name)


def plugin_missing(k=None):
    """lerobot CLI 가 양팔 OMX 를 쓰려면 플러그인이 '설치' 돼 있어야 합니다. 빠진 패키지 이름 목록."""
    import importlib.metadata as md
    k = k or kind()
    out = []
    for name in (k.get("plugin") or ()):
        try:
            md.distribution(name)
        except md.PackageNotFoundError:
            out.append(name)
    return out


def make_arm(role, arm_cfg=None, *, k=None, port=None, cameras=None, mrt=None):
    """팔 하나의 lerobot 객체(연결 안 함). role = follower | leader.
    기종에 맞는 클래스·단위(use_degrees)·캘리브레이션 폴더가 정해집니다."""
    k = k or kind()
    mod, cls_name, cfg_name = k[role]
    cls, cfg_cls = _load(mod, cls_name), _load(mod, cfg_name)
    arm_cfg = arm_cfg or {}
    kw = {"id": arm_cfg.get(f"{role}_id") or role,
          "port": P.resolve_serial_port(port if port is not None else (arm_cfg.get(f"{role}_port") or ""))}
    if role == "follower":
        kw.update(use_degrees=k["use_degrees"], max_relative_target=mrt,
                  cameras=cameras if cameras is not None else {})
    elif k["use_degrees"]:
        kw["use_degrees"] = True          # SO 리더만 use_degrees 가 있습니다 (OMX 리더는 -100~100 고정)
    return cls(cfg_cls(**kw))


def make_bi(role, arm_cfgs, *, k=None, cameras=None, mrt=None, arm_cameras=None):
    """양팔 lerobot 객체(연결 안 함). arm_cfgs = {"left": arm, "right": arm}."""
    k = k or kind()
    mod, cls_name, cfg_name = k[f"bi_{role}"]
    cls, cfg_cls = _load(mod, cls_name), _load(mod, cfg_name)
    L, R = arm_cfgs["left"], arm_cfgs["right"]
    if role == "follower":
        arm_cls = _load(*k["arm_cfg"])
        mk = lambda a: arm_cls(port=P.resolve_serial_port(a["follower_port"]), max_relative_target=mrt,
                               use_degrees=k["use_degrees"], cameras=_cam_configs(a["cameras"]))
        return cls(cfg_cls(id=bimanual_base_id("follower", arm_cfgs), left_arm_config=mk(L),
                           right_arm_config=mk(R), cameras=cameras if cameras is not None else {}))
    arm_cls = _load(*k["leader_arm_cfg"])
    mk = lambda a: arm_cls(port=P.resolve_serial_port(a["leader_port"]))
    return cls(cfg_cls(id=bimanual_base_id("leader", arm_cfgs), left_arm_config=mk(L), right_arm_config=mk(R)))


def make_bus(role, port, *, k=None, calib_id=None):
    """포트 하나를 기종·역할에 맞는 모터 구성으로 여는 버스 객체(연결 안 함).
    lerobot 장치 클래스가 만드는 버스를 그대로 씁니다 (모터 ID·모델·정규화 방식이 lerobot 과 같아짐).
    calib_id 를 주면 그 캘리브레이션 파일이 버스에 실려 있습니다."""
    dev = make_arm(role, {f"{role}_id": calib_id or role}, k=k, port=port)
    return dev.bus


def kind3d(k=None):
    """브라우저 3D 용 기종 정보 — URDF, lerobot 관절 이름 → URDF 관절 이름, 단위 → 라디안.
    SO-ARM101: 관절값이 ° → ×π/180, 그리퍼 0~100 → URDF 그리퍼 한계 사이.
    OMX: 관절값이 -100~100 (0~4095 전체) → ×π/100. URDF 의 0 rad 가 엔코더 2048 이라고 가정합니다.
         그리퍼 0~100 이 실제 몇 rad 인지는 URDF 에 없어서(±2π) 추정값입니다 — 실기 확인 후 조정 (확인 필요)."""
    import math
    k = k or kind()
    if k is ROBOT_KINDS["omx"]:
        return {"urdf": "/urdf/" + k["urdf"], "scale": math.pi / 100,
                "map": {"shoulder_pan": "joint1", "shoulder_lift": "joint2", "elbow_flex": "joint3",
                        "wrist_flex": "joint4", "wrist_roll": "joint5", "gripper": "gripper_joint_1"},
                "sign": {}, "gripper": {"lo": 0.0, "hi": 0.9}, "motor_mat": None}
    return {"urdf": "/urdf/" + k["urdf"], "scale": math.pi / 180, "map": {j: j for j in CTL_JOINTS},
            "sign": {}, "gripper": None, "motor_mat": "sts3215"}


def robot_name():
    """lerobot 이 데이터셋 meta/info.json 의 robot_type 에 기록하는 이름."""
    return kind()["robot_type"]["bi" if BIMANUAL else "single"]


def robot_type_ok(rt):
    """데이터셋/체크포인트의 robot_type 이 지금 기종·모드와 맞는지. 비어 있으면(모름) 통과.
    예전 lerobot 은 so101_follower 로 기록했으므로 같은 계열로 봅니다."""
    if not rt:
        return True
    return rt in kind()["types"]["bi" if BIMANUAL else "single"]


def bimanual_base_id(role, arm_cfgs=None):
    """양팔에서 lerobot BiSO* 는 per-arm 캘리브레이션 id 를 '{id}_left' / '{id}_right' 로 만듭니다.
    설정의 follower_id 가 'X_left' / 'X_right' 면 BiSOFollowerConfig(id='X') 가 됩니다."""
    arm_cfgs = arm_cfgs or ARM_CFGS
    left = arm_cfgs["left"][f"{role}_id"]
    right = arm_cfgs["right"][f"{role}_id"]
    if not (left.endswith("_left") and right.endswith("_right") and left[:-5] == right[:-6] and left[:-5]):
        raise ValueError(f"양팔 {role} id 는 같은 이름에 _left / _right 를 붙여야 합니다 "
                         f"(예: {role}_left / {role}_right) — 현재 {left} / {right}")
    return left[:-5]


def _need_ports(role):
    for side, arm in ARM_CFGS.items():
        if not arm.get(f"{role}_port"):
            raise NotImplementedError(
                f"{side + ' ' if BIMANUAL else ''}{'팔로워' if role == 'follower' else '리더'} 포트가 "
                f"지정되지 않았습니다 — 로봇 › 포트·카메라에서 먼저 설정하세요")


def mrt_value(v):
    """max_relative_target 설정값 → float 또는 None.
    ensure_safe_goal_position 은 float 만 받습니다 (int 면 TypeError) — 반드시 캐스팅."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return float(v)
    return None


def robot_cli_args(cameras=True):
    """lerobot CLI(rollout) 용 --robot.* 인자. 기종·한팔/양팔에 따라 type 이 정해집니다
    (so101_follower / bi_so_follower / omx_follower / bi_omx_follower).
    cameras=False 는 에피소드 재생 — 카메라 없이 팔만 (카메라를 열다 실패할 일이 없고, 시작이 빠릅니다)."""
    cam = _cam_cli if cameras else (lambda _specs: "{}")
    _need_ports("follower")
    k = kind()
    # Control·Collect 와 같은 안전 제한을 롤아웃에도 겁니다 (정책 출력이 튀면 한 스텝 이동량을 자름)
    mrt = mrt_value(CFG.get("max_relative_target"))
    if BIMANUAL:
        L, R = ARM_CFGS["left"], ARM_CFGS["right"]
        args = [f"--robot.type={k['cli']['bi_follower']}",
                f"--robot.id={bimanual_base_id('follower')}",
                f"--robot.left_arm_config.port={P.resolve_serial_port(L['follower_port'])}",
                f"--robot.left_arm_config.cameras={cam(L['cameras'])}",
                f"--robot.right_arm_config.port={P.resolve_serial_port(R['follower_port'])}",
                f"--robot.right_arm_config.cameras={cam(R['cameras'])}",
                f"--robot.cameras={cam(CFG['cameras'])}"]
        if mrt is not None:
            args += [f"--robot.left_arm_config.max_relative_target={mrt}",
                     f"--robot.right_arm_config.max_relative_target={mrt}"]
        return args
    arm = ARM_CFGS[SIDES[0]]
    cams = dict(arm["cameras"])
    cams.update(CFG["cameras"])
    args = [f"--robot.type={k['cli']['follower']}",
            f"--robot.port={P.resolve_serial_port(arm['follower_port'])}",
            f"--robot.id={arm['follower_id']}",
            f"--robot.cameras={cam(cams)}"]
    if mrt is not None:
        args.append(f"--robot.max_relative_target={mrt}")
    return args


def teleop_cli_args():
    _need_ports("leader")
    k = kind()
    if BIMANUAL:
        L, R = ARM_CFGS["left"], ARM_CFGS["right"]
        return [f"--teleop.type={k['cli']['bi_leader']}",
                f"--teleop.id={bimanual_base_id('leader')}",
                f"--teleop.left_arm_config.port={P.resolve_serial_port(L['leader_port'])}",
                f"--teleop.right_arm_config.port={P.resolve_serial_port(R['leader_port'])}"]
    arm = ARM_CFGS[SIDES[0]]
    return [f"--teleop.type={k['cli']['leader']}",
            f"--teleop.port={P.resolve_serial_port(arm['leader_port'])}",
            f"--teleop.id={arm['leader_id']}"]


# ----------------------------- 작업(job) 관리 --------------------------------
def pid_alive(pid):
    return P.job_alive(pid)


def _proc_start(pid):
    """프로세스 시작 시각 표식. PID 가 재사용됐는지 가리는 데 씁니다."""
    return P.proc_start_time(pid)


def job_alive(j):
    """pid 가 살아 있고, 그 pid 가 이 작업을 시작할 때의 프로세스와 같은지까지 확인합니다.
    (끝난 작업의 pid 를 다른 프로세스가 물려받으면 '실행 중' 으로 보이고 중지 버튼이 남의 프로세스를 죽입니다)"""
    pid = j.get("pid")
    if not pid_alive(pid):
        return False
    st = j.get("pid_start")
    return st is None or _proc_start(pid) == st


_JOB_CACHE = {}       # 작업 파일 경로 -> (mtime_ns, 내용) — 화면마다(데이터셋·모델 줄마다) 다시 읽지 않게


def _load_job(jf):
    try:
        st = jf.stat()
    except OSError:
        return {}
    # mtime 만 보면 같은 시각 틱(NTFS ~15ms) 안에 연달아 쓴 작업 파일(빈 파일 → pid 없음 → pid)을 놓쳐
    # 실행 중인 작업이 '안 도는 것' 으로 남습니다. os.replace 로 쓰므로 inode·크기도 같이 봅니다
    m = (st.st_mtime_ns, st.st_size, st.st_ino)
    hit = _JOB_CACHE.get(jf)
    if hit and hit[0] == m:
        return dict(hit[1])
    j = load_json(jf, {})
    _JOB_CACHE[jf] = (m, j)
    return dict(j)


def jobs_index():
    idx = []
    files = sorted(JOB_DIR.glob("*.json"), reverse=True)
    if len(_JOB_CACHE) > 2 * len(files) + 50:
        _JOB_CACHE.clear()
    for jf in files:
        j = _load_job(jf)
        if j:
            j["alive"] = job_alive(j)
            idx.append(j)
    return idx


def job_uses_dataset(j, ds):
    """작업이 데이터셋 ds 를 쓰는지 — 녹화는 spec, 학습/편집은 CLI 인자로 정확히 비교합니다.
    (예전처럼 cmd 문자열에 이름이 들어 있는지로 보면 녹화 작업은 못 잡고, abc 가 abc_2 에도 걸립니다)"""
    root = os.path.realpath(DATA_ROOT / ds)
    spec = j.get("spec") or {}
    if spec.get("repo_id") == f"local/{ds}" or (spec.get("root") and os.path.realpath(spec["root"]) == root):
        return True
    args = j.get("argv") or (j.get("cmd") or "").split()
    for i, a in enumerate(args):
        k, sep, v = a.partition("=")
        if not sep and i + 1 < len(args):        # '--root X' 형태
            v = args[i + 1]
        if k in ("--dataset.repo_id", "--repo_id") and v == f"local/{ds}":
            return True
        if k in ("--dataset.root", "--root", "--new_root") and v and os.path.realpath(v) == root:
            return True
        if k == "--operation.roots" and v:          # 합치기의 원본들
            try:
                if any(os.path.realpath(r) == root for r in json.loads(v)):
                    return True
            except (ValueError, TypeError):
                pass
        # 에피소드 삭제(제자리 편집)는 원본을 <이름>_old 로 옮겨 놓고 거기서 읽습니다 — 그 폴더도 쓰는 중
        if j.get("kind") == "delete" and k == "--root" and v and os.path.realpath(v + "_old") == root:
            return True
    return False


_CLOUD_PUSHED = {}          # 작업 id → (로그에서 읽은 위치, 제출 줄을 찾았는지)
CLOUD_SUBMIT_MARK = b"[hub] HF Jobs \xec\xa0\x9c\xec\xb6\x9c"      # openmimic_hub.cloud_train 의 '[hub] HF Jobs 제출' (UTF-8)


def cloud_pushed(j):
    """클라우드 학습이 데이터셋 업로드를 끝내고 원격 작업을 제출했는지 — 그다음부터는 로컬 데이터셋을 읽지 않습니다.
    로그는 원격 학습 내내 길어지므로 지난번에 읽은 곳부터 새로 붙은 부분만 봅니다."""
    pos, found = _CLOUD_PUSHED.get(j["id"], (0, False))
    if found:
        return True
    start = max(0, pos - len(CLOUD_SUBMIT_MARK))          # 표시가 두 번 읽기 사이에 걸쳐도 찾게 조금 겹쳐 읽음
    try:
        with open(JOB_DIR / f"{j['id']}.log", "rb") as f:
            f.seek(start)
            chunk = f.read()
    except OSError:
        return False
    found = CLOUD_SUBMIT_MARK in chunk
    _CLOUD_PUSHED[j["id"]] = (start + len(chunk), found)
    return found


def dataset_busy(ds):
    # 클라우드 학습은 업로드하는 동안만 데이터셋을 씁니다 — 원격 학습(몇 시간) 내내 삭제·복구·이어 수집을 막지 않게
    return next((j for j in jobs_index() if j["alive"] and job_uses_dataset(j, ds)
                 and not (j.get("kind") == "cloudtrain" and cloud_pushed(j))), None)


def child_env():
    """lerobot 이 pynput 전역 리스너 대신 터미널(PTY) 리스너를 쓰도록 강제.
    pynput 쪽으로 붙으면 PTY 로 넣는 n/r/q 가 조용히 버려집니다."""
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["XDG_SESSION_TYPE"] = "tty"
    env.update(P.child_env_extra())
    return env


class JobStartError(RuntimeError):
    pass


def run_dir(jid):
    return RUN_DIR / jid


def _within(p, root):
    """p(이미 resolve 된 경로)가 root 안에 있는지. 문자열 접두사 비교는 outputs2 같은 형제 폴더도 통과시킵니다."""
    try:
        return Path(p).resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def start_job(kind, argv, cwd=None, spec=None):
    """argv 는 반드시 리스트 — shell=False 이므로 셸 인젝션이 불가능합니다.
    spec 은 worker 가 읽을 작업 명세(dict) — job json 에 같이 저장됩니다."""
    if shutil.which(argv[0]) is None:
        raise JobStartError(f"실행 파일을 찾을 수 없습니다: {argv[0]} — openmimic conda env 안에서 OpenMimic 을 띄웠는지 확인")
    base = f"{kind}_{time.strftime('%m%d_%H%M%S')}"
    jid, n = base, 2
    while True:      # 같은 초에 두 개 → 로그·pid 덮어쓰기 방지. 있는지 보고 쓰면 동시 요청이 같은 id 를 받으므로 배타적으로 만듭니다
        try:
            os.close(os.open(JOB_DIR / f"{jid}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            jid, n = f"{base}_{n}", n + 1
    log = JOB_DIR / f"{jid}.log"
    # worker 가 자기 job json 을 읽으므로 프로세스보다 먼저 써야 합니다
    argv = [str(a).replace("{jid}", jid) for a in argv]
    save_json(JOB_DIR / f"{jid}.json",
              {"id": jid, "kind": kind, "cmd": " ".join(argv), "argv": argv, "pid": None,
               "log": str(log), "started": time.strftime("%F %T"), "spec": spec})
    lf = open(log, "w")
    try:
        p = P.spawn_job(argv, env=child_env(), stdout=lf, cwd=cwd or str(HOME))
    except OSError as e:      # 못 띄웠으면 'pid 없는 끝난 작업' 기록이 남지 않게 지웁니다
        lf.close()
        for suffix in (".json", ".log"):
            try:
                P.unlink(JOB_DIR / f"{jid}{suffix}")
            except OSError:
                pass
        raise JobStartError(f"작업을 시작하지 못했습니다: {e}") from e
    finally:
        if not lf.closed:
            lf.close()      # 자식이 dup 를 들고 있으므로 부모 쪽은 닫습니다 (fd 누수 방지)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    j["pid"] = p.pid
    j["pid_start"] = _proc_start(p.pid)
    j["cmd"] = " ".join(argv)
    save_json(JOB_DIR / f"{jid}.json", j)
    return jid


def send_cmd(jid, key):
    """record worker 에 n/r/q 전달 — 파일 큐. OpenMimic 을 재시작해도 그대로 동작합니다."""
    if not safe_name(jid):
        return False
    rd = run_dir(jid)
    try:
        rd.mkdir(parents=True, exist_ok=True)
        # 키마다 새 파일(cmd.<시각>.k)을 완성한 뒤 이름만 바꿔 내놓습니다. 한 파일에 이어 쓰면 worker 가 가져가는(이름 바꾸고 읽고 지움)
        # 순간과 겹칠 때 지워진 파일에 써서 키가 사라질 수 있습니다 ('저장하고 다음' 이 안 먹음).
        name = f"cmd.{time.time_ns():020d}.{os.getpid()}"
        tmp = rd / (name + ".tmp")
        tmp.write_text(key)
        os.replace(tmp, rd / (name + ".k"))
        return True
    except OSError:
        return False


def record_status(jid):
    if not safe_name(jid):
        return {}
    return load_json(run_dir(jid) / "status.json", {})


def kill_job(jid, force=False):
    """force=False: 1 번째 정상 종료 요청(Linux SIGINT · Windows CTRL_BREAK), 2 번째부터 강제 종료.
    force=True : 곧바로 강제 종료. 프로세스 그룹 전체에 보냅니다
    (start_job 이 새 세션·프로세스 그룹으로 띄워 두므로 OpenMimic 자신은 안 맞습니다)."""
    if not safe_name(jid):
        return False
    jf = JOB_DIR / f"{jid}.json"
    j = load_json(jf, {})
    if not j.get("pid") or not job_alive(j):
        return False
    try:
        P.stop_job(j["pid"], force=bool(force or j.get("kill_requested")))
    except OSError:
        return False
    j["kill_requested"] = True
    save_json(jf, j)
    if j.get("kind") == "cloudtrain":
        # lerobot 은 Ctrl-C 를 '로그 분리' 로만 처리해 원격 학습이 계속 돌고 과금됩니다 — 원격도 취소
        threading.Thread(target=cancel_cloud, args=(j,), daemon=True).start()
    return True


def delete_job(jid):
    if not safe_name(jid):
        return False
    j = load_json(JOB_DIR / f"{jid}.json", {})
    if j and job_alive(j):
        return False
    for suffix in (".json", ".log"):
        try:
            P.unlink(JOB_DIR / f"{jid}{suffix}")
        except OSError:
            pass
    shutil.rmtree(run_dir(jid), ignore_errors=True)
    return True


_LOGREC_RE = re.compile(r"(?:INFO|WARNING|ERROR|DEBUG) \d{4}-\d\d-\d\d ")


def collapse_cr(text):
    """진행 막대(tqdm 등)는 줄바꿈 없이 \r 로 같은 줄을 덮어씁니다 — 터미널처럼 줄마다 마지막 내용만 남깁니다.
    lerobot 의 step 로그(INFO … step:200 …)는 막대 바로 뒤에 붙어 나오므로 떼어 내 따로 남깁니다."""
    out = []
    for line in text.split("\n"):
        if "\r" in line:
            logs, bar = [], ""
            for seg in line.split("\r"):
                m = _LOGREC_RE.search(seg)
                if m:
                    logs.append(seg[m.start():])
                    seg = seg[:m.start()]
                if seg.strip():
                    bar = seg
            out.extend(logs)
            line = bar
        out.append(line)
    return "\n".join(out)


def log_tail(jid, nbytes=65536):
    if not safe_name(jid):
        return ""
    j = load_json(JOB_DIR / f"{jid}.json", {})
    try:
        with open(j["log"], "rb") as f:
            f.seek(max(-nbytes, -os.path.getsize(j["log"])), 2)
            return collapse_cr(f.read().decode(errors="ignore"))[-3200:]
    except Exception:
        return ""


# ----------------------------- 팔 연결 · 해제 공용 -----------------------------
CONFIG_WRITE_RETRY = 3      # 설정 레지스터 쓰기 실패 시 더 시도할 횟수


@contextlib.contextmanager
def retrying_writes(bus, retry=CONFIG_WRITE_RETRY):
    """이 안에서 bus.write 가 실패하면 retry 번 더 시도합니다 (lerobot 기본은 다시 시도 없음 — num_retry=0).
    캘리브레이션 레지스터(Homing_Offset · Min/Max_Position_Limit)는 EEPROM 이라 쓴 직후 서보가 잠깐 응답을 못 하거나
    USB 지연(Windows 에서 더 큼)으로 상태 패킷이 늦어 'There is no status packet' 이 한 번씩 납니다.
    같은 값을 다시 쓰는 것이라 안전하고, 실패 하나로 저장 전체가 멈추지 않습니다.
    write_calibration · reset_calibration · calibrate 가 어느 레지스터를 쓰는지는 lerobot 그대로 둡니다."""
    orig = bus.write

    def write(data_name, motor, value, *, normalize=True, num_retry=0):
        return orig(data_name, motor, value, normalize=normalize, num_retry=max(num_retry, retry))

    bus.write = write
    try:
        yield bus
    finally:
        try:
            del bus.write               # 인스턴스에 붙인 것만 지우면 클래스의 원래 write 로 돌아갑니다
        except AttributeError:
            pass


def torque_off_all(bus):
    """모든 모터 Torque_Enable=0 (+ Lock=0). 한 모터가 실패해도 끝까지 갑니다. 반환: 실패한 모터 목록."""
    M.release_port(bus)
    failed = []
    for motor in bus.motors:
        if not M.write_nothrow(bus, motor, "Torque_Enable", 0):
            failed.append(motor)
        M.write_nothrow(bus, motor, "Lock", 0, tries=1)     # Feetech 만 (Dynamixel 은 건너뜀)
    return failed


def close_arm(dev, disable_torque=True):
    """SOFollower/SOLeader 하나를 최대한 닫습니다. 연결 도중 실패해 is_connected 가 False 여도
    (카메라 하나 실패 등) 열린 포트·카메라를 모두 정리합니다. 예외를 내지 않습니다."""
    bus = getattr(dev, "bus", None)
    try:
        if bus is not None and bus.is_connected:
            if disable_torque:
                torque_off_all(bus)
            M.close_port(bus)
    except Exception:
        pass
    for cam in (getattr(dev, "cameras", None) or {}).values():
        try:
            if cam.is_connected:
                cam.disconnect()
        except Exception:
            pass


def _snapshot_calib(bus, out):
    """out(dict)가 주어지면 지금 보드(EEPROM)의 캘리브레이션을 담습니다. 못 읽으면 비워 둡니다."""
    if out is None:
        return
    try:
        out.update(bus.read_calibration())
    except Exception:      # noqa: BLE001
        out.clear()


def connect_follower(dev, board_calib=None):
    """SOFollower.connect(calibrate=False) 와 같은 일을 하되 순서를 안전하게 바꿉니다.

    lerobot 원본은 configure() 를 'with bus.torque_disabled()' 안에서 돌리고, 빠져나올 때
    토크를 다시 켭니다 (+ Lock=1). 그러면 ① RAM 에 남은 이전 Goal_Position 으로 팔이 튀고
    ② 그 뒤에 쓰는 캘리브레이션(Homing_Offset)이 토크가 켜진 채로 들어가 기준점이 움직입니다.
    여기서는 토크를 끈 상태에서 캘리브레이션을 먼저 쓰고, Goal_Position=현재 위치로 맞춘 뒤 configure 합니다.
    끝나면 lerobot 과 똑같이 토크가 켜진 상태입니다. 실패하면 포트·카메라를 닫고 예외를 다시 던집니다.
    board_calib(dict)를 주면 파일 값을 쓰기 전의 보드 캘리브레이션을 담아 돌려줍니다 (캘리브레이션 취소 때 되돌릴 값)."""
    bus = dev.bus
    try:
        # lerobot bus.connect 는 핸드셰이크(모터 확인) 실패 때 포트를 연 채로 예외를 냅니다 — 여기서 같이 닫습니다
        bus.connect()
        torque_off_all(bus)
        _snapshot_calib(bus, board_calib)
        if dev.calibration and not bus.is_calibrated:
            with retrying_writes(bus):
                bus.write_calibration(dev.calibration)
        pos = bus.sync_read("Present_Position", normalize=False)
        bus.sync_write("Goal_Position", pos, normalize=False)
        for cam in dev.cameras.values():
            cam.connect()
        # 카메라 워밍업(1 초 이상) 동안 토크가 꺼져 있어 팔이 처질 수 있습니다 — configure 가 토크를 켜기 바로 전에
        # (모드·게인 쓰기가 끝난 뒤) Goal_Position = Present_Position 을 한 번 더 씁니다
        bus.enable_torque = _goal_then_torque(bus, bus.enable_torque)
        try:
            dev.configure()
        finally:
            del bus.enable_torque          # 인스턴스에 붙인 감싸기만 지우면 클래스 메서드로 돌아갑니다
    except Exception:
        close_arm(dev)
        raise


def _goal_then_torque(bus, orig):
    def enable_torque(motors=None, num_retry=0):
        names = [motors] if isinstance(motors, str) else motors
        pos = bus.sync_read("Present_Position", names, normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", pos, normalize=False, num_retry=3)
        return orig(motors, num_retry=num_retry)
    return enable_torque


def connect_leader(dev, board_calib=None):
    """리더 connect(calibrate=False) 와 같은 일을 connect_follower 처럼 '토크 끈 채 캘리브레이션 먼저' 순서로 합니다.
    OMX 리더의 configure() 는 끝에서 그리퍼 토크를 켜는데(손가락 트리거), Homing_Offset·Position_Limit 은 EEPROM 이라
    Dynamixel 은 토크가 켜져 있으면 쓰기를 거부합니다 — 그래서 configure 보다 먼저 씁니다. SO 리더는 configure 가 토크를 끕니다."""
    bus = dev.bus
    dxl = openmimic_health.bus_kind(bus) == "dynamixel"
    try:
        bus.connect()
        torque_off_all(bus)
        _snapshot_calib(bus, board_calib)
        if dev.calibration and not bus.is_calibrated:
            with retrying_writes(bus):
                bus.write_calibration(dev.calibration)
        dev.configure()
    except Exception:
        # SO 리더는 원래 토크가 없어 해제 재시도(전원 없으면 수 초)를 건너뛰고, OMX 리더는 그리퍼 토크를 끕니다
        close_arm(dev, disable_torque=dxl)
        raise


def power_gate(bus, role, arm_cfg):
    """연결된 버스로 시작 전 전원 점검. 막을 조건이면 RuntimeError, 아니면 경고 문장 목록."""
    try:
        p = openmimic_health.read_board_power(bus)
    except Exception as e:      # noqa: BLE001
        return [f"전압을 읽지 못했습니다 ({type(e).__name__})"]
    level, msgs = _power_judge(role, arm_cfg, p)
    if level == "block":
        raise RuntimeError("전원 점검 실패 — " + " / ".join(msgs))
    return msgs


# ----------------------------- 수동 제어 (제어 탭) -------------------------
class ArmCtl:
    """lerobot SOFollower 래퍼.

    SOFollower.connect() 안에서 configure() 가 돌면서 Operating_Mode / P·I·D 계수 /
    gripper 의 Max_Torque_Limit·Protection_Current·Overload_Torque 까지 세팅됩니다.
    (직접 FeetechMotorsBus 를 열면 이게 전부 빠집니다 — 그리퍼 소손 원인)

    cameras 는 비워 둡니다. SOFollower.is_connected 가 '버스 AND 모든 카메라' 라서
    카메라 하나가 빠지면 팔 제어·E-STOP 까지 같이 죽기 때문입니다.
    카메라는 CamStreamer 가 따로 담당합니다.
    """

    def __init__(self, arm_cfg):
        self.cfg = arm_cfg
        self.side = arm_cfg["side"]
        self.robot = None
        self.torque = False
        self.target = {}   # 사용자가 원하는 최종 목표 (슬라이더 / 리더)
        self.cmd = {}      # 명령 적분기 — target 을 향해 제한 속도로 이동, 엔코더와 안 섞음
        self.actual = {}   # 엔코더 실측 (표시/3D 전용)
        self.limits = {}
        self.err = ""
        self.follow = False
        self.track = {}    # 명령(cmd) 대비 실측 오차 — 서보가 실제로 따라오는지
        self.track_since = {}  # 관절별로 오차가 기준을 넘기 시작한 시각 (계속 넘는 동안만 유지)
        self.temp = {}     # 서보 온도(°C)
        self.ten = {}      # Torque_Enable 실제 값 (서보가 스스로 토크를 뺐는지)
        self.load = {}     # Present_Load — 버티는 중이면 큽니다
        self.power_warn = []   # 연결할 때 전원 점검 경고
        self.guard = None      # openmimic_health.HealthGuard — 온도·전압·보호 플래그
        self.health_stop = ""  # 감시가 멈춘 이유 (리더 팔로우를 끄고 그 자리에 멈춤)
        self._last_goal = {}
        self._last_temp = 0.0
        self.lock = threading.Lock()   # 시리얼은 스레드 안전하지 않음 — 루프/명령 직렬화
        self.leader = None
        self.running = False
        self.thread = None

    # --- 연결 ---------------------------------------------------------------
    @property
    def connected(self):
        return self.robot is not None

    def calib_path(self):
        return calib_file("follower", self.cfg["follower_id"])

    def connect(self):
        if not self.cfg.get("follower_port"):
            raise RuntimeError("팔로워 포트가 지정되지 않았습니다 — 로봇 › 포트·카메라에서 먼저 설정하세요")
        mrt = mrt_value(CFG.get("max_relative_target"))
        robot = make_arm("follower", self.cfg, mrt=mrt)     # 기종(SO-ARM101/OMX)에 맞는 lerobot 클래스
        if not robot.calibration:
            raise RuntimeError(
                f"캘리브레이션 파일이 없습니다: {robot.calibration_fpath} — 캘리브레이션 탭에서 만드세요")
        # 캘리브레이션 파일을 보드에 쓰고(어긋난 경우) configure 까지 — 토크가 켜진 채로 끝납니다
        connect_follower(robot)
        try:
            self.power_warn = power_gate(robot.bus, "follower", self.cfg)     # 막을 전원이면 여기서 예외
            self.health_stop = ""
            self.guard = openmimic_health.HealthGuard([("", robot.bus)])
            try:
                self.guard.start()
            except Exception:      # noqa: BLE001 — 감시를 못 켜도 제어는 됩니다
                self.guard = None
            # Control 은 '토크 꺼짐' 으로 시작합니다 (화면 표시와 실제를 일치시킴).
            # 켤 때는 set_torque 가 현재 위치를 목표로 쓰고 켭니다.
            failed = torque_off_all(robot.bus)
            if failed:
                raise RuntimeError(f"토크 해제 실패: {', '.join(failed)} — 전원·케이블 확인")
            self.robot = robot
            self._build_limits()
            self.actual = self.read()
        except Exception:
            self.robot = None
            close_arm(robot)
            raise
        self.target = dict(self.actual)
        self.cmd = dict(self.actual)
        self.track = dict.fromkeys(CTL_JOINTS, 0.0)
        self.track_since = {}
        self.temp = {}
        self.ten = {}
        self.load = {}
        self._last_goal = {}
        self._last_temp = 0.0

    def _build_limits(self):
        from lerobot.motors import MotorNormMode
        bus = self.robot.bus
        for name in CTL_JOINTS:
            mode = getattr(bus.motors.get(name), "norm_mode", None)
            if name == "gripper" or mode == MotorNormMode.RANGE_0_100:
                self.limits[name] = (0.0, 100.0)     # MotorNormMode.RANGE_0_100
                continue
            if mode == MotorNormMode.RANGE_M100_100:
                self.limits[name] = (-100.0, 100.0)  # OMX: 캘리브레이션 범위 전체가 -100~100
                continue
            c = bus.calibration.get(name)
            if c is None:
                self.limits[name] = (-170.0, 170.0)
                continue
            # lerobot MotorsBus._normalize(DEGREES) 와 동일한 식
            max_res = M.resolution(bus, bus.motors[name].model) - 1
            mid = (c.range_min + c.range_max) / 2
            lo = (c.range_min - mid) * 360 / max_res
            hi = (c.range_max - mid) * 360 / max_res
            if lo > hi:
                lo, hi = hi, lo
            self.limits[name] = (round(lo, 1), round(hi, 1))

    def disconnect(self):
        self.stop_loop()
        with self.lock:
            if self.robot is not None:
                close_arm(self.robot)           # 토크 해제(모터별로 끝까지) + 포트 닫기
            self.robot = None
            self.torque = False
            self.follow = False
            self.err = ""

    # --- 팔별 제어 스레드 (4단계) ---------------------------------------------
    # 팔마다 스레드 하나: 리더 읽기 → 적분기 step → 주기적 실측. 팔이 늘어도 왕복 지연이
    # 직렬로 쌓이지 않습니다. WebSocket 은 상태를 퍼가기만 합니다.
    def start_loop(self, leader):
        self.leader = leader
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, name=f"arm-{self.side}", daemon=True)
        self.thread.start()

    def stop_loop(self):
        self.running = False
        t, self.thread = self.thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.5)

    def _loop(self):
        last_fb = 0.0
        while self.running and self.connected:
            t0 = time.monotonic()
            try:
                with self.lock:
                    if self.robot is None:
                        break
                    ldr = self.leader
                    if self.follow and ldr is not None and ldr.connected:
                        for n, v in ldr.read().items():
                            if n in CTL_JOINTS:
                                self.target[n] = v
                    self.step()
                    if t0 - last_fb > 1.0 / FEEDBACK_HZ:
                        self.actual = self.read()
                        last_fb = t0
                        # 서보가 명령을 실제로 따라오는지. 벌어져 있으면 막혔거나
                        # 과부하 보호로 토크가 빠진 것입니다 (조용히 틀린 데이터를 쌓는 걸 막음)
                        self.track = {n: round(self.actual.get(n, 0.0)
                                               - self.cmd.get(n, self.actual.get(n, 0.0)), 1)
                                      for n in CTL_JOINTS}
                        # 한 번 벌어진 것으로는 경고하지 않습니다 — 리더를 빠르게 움직이면 서보가 명령보다
                        # 한두 주기 늦는 것이 정상이라, 순간 오차만 보면 양팔 모두 계속 경고가 뜹니다
                        for n, e in self.track.items():
                            if self.torque and abs(e) > track_limit(n):
                                self.track_since.setdefault(n, t0)
                            else:
                                self.track_since.pop(n, None)
                    if t0 - self._last_temp > TEMP_READ_S:
                        self._last_temp = t0
                        # 안 따라가는 원인을 가릅니다:
                        #   Torque_Enable=0 → 서보가 과부하 보호로 스스로 토크를 뺌
                        #   Torque_Enable=1 + 부하 큼 → 기계적으로 막힘 (곧 과열)
                        #   Torque_Enable=1 + 부하 ~0 → 명령 미도달 / 서보 이상
                        # Dynamixel(OMX) 에는 Present_Load 가 없어서 Present_Current 로 대신합니다
                        if self.guard is not None:
                            self.guard.poll(force=True)
                            self.temp = dict(self.guard.temp)
                            self.health_stop = self.guard.stopping
                            if self.health_stop:
                                # 제어 탭은 사람이 보고 있으므로 토크를 빼지 않고(팔이 떨어지지 않게)
                                # 정지 조건이 남아 있는 동안 리더 팔로우를 끄고 지금 명령 위치에 멈춥니다
                                self.follow = False
                                self.target = dict(self.cmd)
                        for names, dst in ((("Torque_Enable",), "ten"),
                                           (("Present_Load", "Present_Current"), "load")):
                            for name in names:
                                try:
                                    setattr(self, dst, {k: int(v) for k, v in self.robot.bus.sync_read(
                                        name, normalize=False).items()})
                                    break
                                except Exception:
                                    continue
                self.err = ""
            except Exception as e:
                self.err = str(e)
            time.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.monotonic() - t0)))

    # --- 입출력 (호출자가 lock 을 잡거나, 루프 스레드 안에서만) -------------------
    def read(self):
        obs = self.robot.get_observation()
        return {k[:-4]: float(v) for k, v in obs.items() if k.endswith(".pos")}

    def set_torque(self, on: bool, allow=None):
        """allow: 켤 때 잠금 안에서 확인하는 함수 — False 면 켜지 않습니다 (그사이 E-STOP 이 눌린 경우)."""
        with self.lock:
            if on and allow is not None and not allow():
                return
            if on:
                # 서보의 Goal_Position 은 이전 세션 값이 RAM 에 그대로 남아 있습니다.
                # 그 상태로 토크만 켜면 서보가 그 목표로 전속 이동합니다.
                # 기계적 스톱에 부딪히면 과부하 보호가 걸려 토크가 빠지고,
                # 보호가 풀릴 때까지 명령을 따르지 않습니다 (위치 명령 재전송으로 해제).
                # 그래서 반드시 '현재 위치를 목표로 먼저 쓰고' 토크를 켭니다.
                self.actual = self.read()
                self.target = dict(self.actual)
                self.cmd = dict(self.actual)
                self.robot.send_action({f"{k}.pos": v for k, v in self.actual.items()})
                self.track_since = {}
                try:
                    self.robot.bus.enable_torque()
                except Exception as e:
                    # 한 모터(과부하 보호 등)에서 멈추면 앞쪽 모터만 켜진 채로 남습니다 — 전부 다시 끕니다
                    torque_off_all(self.robot.bus)
                    self.torque = False
                    raise RuntimeError(f"토크 켜기 실패 — 전부 다시 껐습니다: {e}") from e
                self._last_goal = {}
            else:
                self.follow = False           # 토크 없이 팔로우만 남지 않게
                failed = torque_off_all(self.robot.bus)
                self.torque = False
                if failed:
                    raise RuntimeError(f"토크 해제 실패: {', '.join(failed)}")
            self.torque = on

    def step(self):
        """cmd 를 target 으로 제한 속도 이동. 엔코더 값은 절대 안 섞음(떨림 방지).
        변화가 없으면 쓰지 않음 — 도달 후엔 서보가 자체 유지."""
        if not (self.robot and self.torque):
            return
        goal = {}
        now = time.monotonic()
        # 상한은 ° 기준입니다. OMX(-100~100)는 1 단위가 약 1.8° 라 그만큼 나눠서 같은 실제 속도로 맞춥니다
        dpu = kind()["deg_per_unit"]
        cap = (FOLLOW_STEP_DEG if self.follow else MAX_STEP_DEG) / dpu
        for n in CTL_JOINTS:
            cur = self.cmd.get(n, self.actual.get(n, 0.0))
            lo, hi = self.limits[n]
            tgt = max(lo, min(hi, self.target.get(n, cur)))
            diff = tgt - cur
            if abs(diff) < 0.2 / (dpu if n != "gripper" else 1.0):   # 데드밴드: 도달로 간주
                self.cmd[n] = tgt
                # 도달했다고 쓰기를 영영 멈추면, 서보가 그 명령을 놓쳤을 때
                # (막힘·통신 유실·보호 동작) 영원히 어긋난 채로 남습니다.
                # 주기적으로 같은 목표를 다시 써서 복구 기회를 줍니다.
                if now - self._last_goal.get(n, 0.0) > GOAL_REFRESH_S:
                    goal[n] = tgt
                continue
            nxt = cur + max(-cap, min(cap, diff))
            self.cmd[n] = nxt
            goal[n] = nxt
        if goal:
            self.robot.send_action({f"{k}.pos": v for k, v in goal.items()})
            for n in goal:
                self._last_goal[n] = now


class LeaderCtl:
    """lerobot SOLeader 래퍼. connect() 안의 configure() 가 토크를 꺼 줍니다."""

    def __init__(self, arm_cfg):
        self.cfg = arm_cfg
        self.side = arm_cfg["side"]
        self.tele = None
        self.power_warn = []
        self.lock = threading.Lock()

    @property
    def connected(self):
        return self.tele is not None

    def connect(self):
        # 잠금 안에서 연결 — 연결 도중 제어 탭이 닫혀도 disconnect 가 연결이 끝나길 기다렸다 닫습니다
        # (아니면 아무도 모르는 리더 포트가 열린 채 남아, Windows 에서는 그 COM 을 다른 곳에서 못 엶)
        with self.lock:
            if self.tele is not None:
                return
            tele = make_arm("leader", self.cfg)
            if not tele.calibration:
                raise RuntimeError(
                    f"리더 캘리브레이션 파일이 없습니다: {tele.calibration_fpath} — 캘리브레이션 탭에서 만드세요")
            connect_leader(tele)
            try:
                self.power_warn = power_gate(tele.bus, "leader", self.cfg)
            except Exception:
                close_arm(tele, disable_torque=kind()["leader_torque"])
                raise
            self.tele = tele

    def read(self):
        with self.lock:
            if self.tele is None:
                return {}
            return {k[:-4]: float(v) for k, v in self.tele.get_action().items() if k.endswith(".pos")}

    def disconnect(self):
        with self.lock:
            if self.tele is not None:
                # SO 리더는 토크가 원래 꺼져 있어 해제 재시도(전원 없으면 수 초)를 건너뜁니다 — E-STOP 이 늦어지지 않게.
                # OMX 리더는 그리퍼에 토크가 걸려 있으므로 끕니다.
                close_arm(self.tele, disable_torque=kind()["leader_torque"])
            self.tele = None


class CamStreamer:
    """제어 탭 전용 MJPEG 소스. lerobot OpenCVCamera 를 쓰므로
    해상도/fps 가 record 설정과 동일하게 강제됩니다 (raw cv2 로는 기본값이 잡혔음)."""

    def __init__(self):
        self.on = False
        self.frames = {}     # name -> jpeg bytes
        self.cams = {}
        self.errors = {}     # name -> 열기 실패 사유 (UI 에 그대로 띄웁니다)
        self.thread = None

    def open(self):
        try:
            import cv2  # noqa: F401
            from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        except ImportError:
            return False
        self.close()          # 이전 스트림 스레드가 카메라를 다 놓을 때까지 기다립니다
        self.cams = {}
        self.errors = {}
        for name, spec in CAM_SPECS.items():
            cam = None
            try:
                idx, backend = P.resolve_camera(spec["index_or_path"])
                idx = idx if isinstance(idx, int) else Path(str(idx))
                cam = OpenCVCamera(OpenCVCameraConfig(
                    index_or_path=idx, fps=int(spec["fps"]), **cam_backend_kw(backend),
                    **cam_size_kw(spec),
                    color_mode="bgr",   # imencode 가 BGR 을 기대 — 변환 한 번 아낍니다
                    **cam_fourcc_kw(spec),
                ))
                cam.connect()
                self.cams[name] = cam
            except Exception as e:
                # lerobot connect 는 캡처를 열고 읽기 스레드를 띄운 '뒤에' 설정·워밍업에서 실패할 수 있습니다 — 닫지 않으면
                # 스레드가 카메라를 계속 잡아 다음 제어·수집에서 열리지 않습니다
                if cam is not None:
                    try:
                        cam.disconnect()
                    except Exception:      # noqa: BLE001
                        pass
                hint = failure_hint(str(e))
                self.errors[name] = f"{type(e).__name__}: {e}" + (f" — {hint}" if hint else "")
                print(f"[openmimic] 카메라 '{name}' 열기 실패: {e}")
        if not self.cams:
            return False
        self.on = True
        self.thread = threading.Thread(target=self._loop, args=(self.cams,), daemon=True)
        self.thread.start()
        return True

    def _loop(self, cams):
        # cams 는 이 스레드 몫의 로컬 참조 — 새 open() 이 만든 카메라를 옛 스레드가 지우지 않게
        import cv2
        while self.on and self.cams is cams:
            t0 = time.monotonic()
            for name, cam in cams.items():
                try:
                    frame = cam.read_latest(max_age_ms=1000)
                except Exception:
                    continue
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.frames[name] = buf.tobytes()
            time.sleep(max(0.0, 1.0 / CTL_STREAM_FPS - (time.monotonic() - t0)))
        for cam in cams.values():
            try:
                cam.disconnect()
            except Exception:
                pass
        if self.cams is cams:
            self.cams = {}
            self.frames = {}

    def close(self):
        self.on = False
        t, self.thread = self.thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)


CAMS = CamStreamer()
CTL_OWNER = None    # 현재 제어 탭을 점유한 WebSocket

_rebind(load_config())      # ArmCtl/LeaderCtl 정의 이후에 호출해야 합니다


def any_arm_connected():
    return any(a.connected for a in ARMS.values())


def ports_held():
    """제어 탭이 팔로워·리더 포트를 잡고 있는지 (리더만 열려 있는 경우 포함)."""
    return any_arm_connected() or any(ld.connected for ld in LEADERS.values())


# ----------------------------- 포트 / 카메라 탐색 (셋업 탭) -------------------
def serial_path_ok(p):
    """포트 문자열 검사 — 플랫폼별 실제 포트 모양."""
    return isinstance(p, str) and P.serial_port_ok(p)


def port_present(port):
    """지정한 포트가 지금 연결돼 있는지 (Windows 는 by-id·USB 위치로 COM 을 찾을 수 있는지)."""
    return P.port_exists(port)


def list_serial_ports():
    """시리얼 후보 나열. udev 심볼릭 링크가 전혀 없어도 동작합니다 (장치 목록은 openmimic_platform)."""
    used = {}
    for side, arm in ARM_CFGS.items():
        for role in ("follower", "leader"):
            p = arm.get(f"{role}_port")
            if p:
                used.setdefault(P.port_key(p), []).append(f"{side}/{role}" if BIMANUAL else role)
    out = []
    for e in P.list_serial_ports():
        dev, info = e["dev"], e["usb"]
        out.append({
            "dev": dev,
            "by_id": e["by_id"],
            "by_path": e["by_path"],
            "usb": info,
            "label": (f"{info.get('manufacturer', '')} {info.get('product', '')}".strip()
                      or os.path.basename(dev)),
            "used_by": used.get(dev, []),
        })
    return out


CAM_SNAPS = {}      # realpath(dev) -> jpeg bytes (셋업 탭 카메라 식별용 썸네일)


def _snap_key(dev):
    return P.camera_key(dev)


def camera_snapshot(dev, warm=6, width=320):
    """카메라를 잠깐 열어 한 장 찍습니다. 어느 장치가 어느 카메라인지 눈으로 확인하는 용도.
    자동 노출이 안정될 때까지 몇 장 버립니다."""
    try:
        import cv2
    except ImportError:
        return None
    d = str(dev)
    try:
        target, backend = P.resolve_camera(int(d) if d.isdigit() else d)
    except OSError:
        return None
    cap = cv2.VideoCapture(target) if backend is None else cv2.VideoCapture(target, backend)
    try:
        if not cap.isOpened():
            return None
        frame = None
        for _ in range(warm):
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, max(1, int(h * width / w))))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None
    except Exception:
        return None
    finally:
        cap.release()


def list_video_devices():
    """카메라 후보 (openmimic_platform.list_cameras) + 식별용 썸네일.
    같은 모델 카메라 2개(wrist ×2)는 시리얼 포트와 같은 규칙으로 시리얼 번호가 있을 때만 by-id,
    없으면 by-path(물리 USB 포트 고정) 를 씁니다."""
    found = P.list_cameras()
    CAM_SNAPS.clear()
    for f in found:
        jpg = camera_snapshot(f["dev"])
        if jpg:
            CAM_SNAPS[_snap_key(f["dev"])] = jpg
            for alias in (f["by_id"], f["by_path"]):
                if alias:
                    CAM_SNAPS[_snap_key(alias)] = jpg
        f["snap"] = bool(jpg)
    return found


def bus_class(k=None):
    return _load(*(k or kind())["bus"])        # FeetechMotorsBus (SO-ARM101) / DynamixelMotorsBus (OMX)


def probe_port(port, full=False):
    """포트에 붙은 모터 ID 를 나열합니다 (기종에 맞는 버스: Feetech / Dynamixel).
    full=False 면 기본 보드레이트(1 Mbps)만 — 웹에서 쓰기에 scan_port 는 너무 느립니다."""
    Bus = bus_class()
    port = P.resolve_serial_port(port)
    if full:
        # lerobot scan_port 는 중간에 오류가 나면 포트를 닫지 않습니다 (Windows 는 COM 을 한 곳만 열 수 있어 그 뒤로 못 씀)
        bus = Bus(port, {})
        M.open_port(bus)
        found = {}
        try:
            for baud in M.baudrates(bus):
                bus.set_baudrate(baud)
                ids_models = M.scan_ids(bus)
                if ids_models:
                    found[baud] = list(ids_models)
        finally:
            M.close_port(bus)
        return {"baudrates": {str(b): sorted(ids) for b, ids in found.items()}}
    bus = Bus(port, {})
    bus.connect(handshake=False)
    try:
        bus.set_baudrate(Bus.default_baudrate)
        ids_models = M.scan_ids(bus)
    finally:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:
            pass
    return {"baudrate": Bus.default_baudrate,
            "ids": sorted(ids_models),
            "models": {str(i): m for i, m in ids_models.items()}}


class PortWatcher:
    """여러 포트를 동시에 토크 OFF 로 열어 두고 Present_Position 을 읽습니다.
    사용자가 팔 하나를 손으로 움직이면 값이 변하는 포트가 그 팔입니다 —
    leader/follower 판별의 유일하게 확실한 방법(전기적으로는 구분 불가)."""

    def __init__(self):
        self.on = False
        self.state = {}          # port -> {"pos":{}, "span":{}, "err":str}
        self.threads = []

    def start(self, ports):
        self.stop()
        self.state = {p: {"pos": {}, "span": {}, "err": ""} for p in ports}
        self.on = True
        for p in ports:
            t = threading.Thread(target=self._loop, args=(p,), daemon=True)
            t.start()
            self.threads.append(t)

    def _loop(self, port):
        st = self.state[port]
        bus = None
        try:
            # 리더/팔로워 중 어느 쪽인지 모르니 두 모터 구성을 차례로 시험합니다.
            # SO-ARM101 은 둘 다 ID 1~6 이라 첫 번째에서 바로 맞고, OMX 는 리더 1~6 / 팔로워 11~16 입니다.
            last = None
            for role in ("leader", "follower"):
                bus = make_bus(role, port)
                bus.connect(handshake=False)
                try:
                    bus.sync_read("Present_Position", normalize=False)
                    break
                except Exception as e:
                    last = e
                    bus.disconnect(disable_torque=False)
                    bus = None
            if bus is None:
                raise last or RuntimeError("모터 응답 없음")
            torque_off_all(bus)           # 손으로 움직일 수 있게 (OMX 리더 그리퍼 토크 포함)
            lo, hi = {}, {}
            while self.on:
                pos = bus.sync_read("Present_Position", normalize=False)
                for k, v in pos.items():
                    lo[k] = min(lo.get(k, v), v)
                    hi[k] = max(hi.get(k, v), v)
                st["pos"] = {k: int(v) for k, v in pos.items()}
                st["span"] = {k: int(hi[k] - lo[k]) for k in pos}
                st["err"] = ""
                time.sleep(0.1)
        except Exception as e:
            st["err"] = str(e)
        finally:
            if bus is not None:
                try:
                    bus.disconnect(disable_torque=False)
                except Exception:
                    pass

    def stop(self):
        self.on = False
        for t in self.threads:
            t.join(timeout=1.5)
        self.threads = []


WATCH = PortWatcher()


class MotorSetupSession:
    """새 팔 모터 ID 세팅 — lerobot-setup-motors 의 웹 버전.

    새 STS3215 는 전부 ID 1 이라, 모터를 **한 개씩만** 보드에 연결하고 순서대로 ID 를 씁니다.
    lerobot 과 같은 순서(gripper=6 → … → shoulder_pan=1)로 bus.setup_motor(name) 을 부릅니다.
    setup_motor 는 응답한 첫 모터를 그냥 골라 쓰므로, 쓰기 전에 응답 ID 가 정확히 1개인지 따로 확인합니다."""

    ORDER = list(reversed(CTL_JOINTS))

    def __init__(self):
        self.lock = threading.Lock()
        self.role = "follower"
        self._reset()

    def _reset(self):
        self.bus = None
        self.port = ""
        self.stage = "idle"      # idle | running | done | error
        self.idx = 0
        self.done = []           # [{"name", "id", "from_id", "baud"}]
        self.err = ""
        self.last = ""

    @property
    def active(self):
        return self.stage == "running"

    @property
    def current(self):
        return self.ORDER[self.idx] if self.idx < len(self.ORDER) else None

    def start(self, port, role="follower"):
        if self.active:
            raise RuntimeError("이미 모터 ID 세팅 진행 중")
        self._reset()
        # 기종·역할별 모터 구성 (SO-ARM101: ID 1~6 sts3215 / OMX 팔로워: ID 11~16, 리더: ID 1~6 — lerobot 정의 그대로)
        bus = make_bus(role, port)
        bus.connect(handshake=False)     # 아직 ID 가 안 맞으니 handshake 는 하면 안 됨
        self.bus = bus
        self.role = role
        self.port = port
        self.stage = "running"

    def write_current(self, expect=None):
        """expect: 화면이 쓰려는 모터 이름 — 다른 이름이면(앞 요청이 이미 썼음) 쓰지 않습니다."""
        if not self.active:
            raise RuntimeError("진행 중이 아닙니다")
        # 쓰는 중에 또 누르면(보드레이트 탐색이 몇 초 걸림) 같은 모터를 다시 쓰고 순서가 하나 밀려
        # 다음 모터가 ID 1 로 남습니다 — 진행 중이면 기다리지 않고 거절합니다
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("ID 쓰는 중입니다 — 끝날 때까지 기다리세요")
        try:
            if not self.active:
                raise RuntimeError("진행 중이 아닙니다")
            name = self.current
            if expect and expect != name:
                raise RuntimeError(f"'{expect}' 는 이미 썼습니다 — 지금 차례: '{name}'")
            bus = self.bus
            target = bus.motors[name].id
            self._write_locked(bus, name, target)
        finally:
            self.lock.release()

    def _write_locked(self, bus, name, target):
        baud, cur_id = M.find_single_motor(bus, name)     # 보드레이트 전부 훑어 모터 1개 탐색
        bus.set_baudrate(baud)
        ids = M.scan_ids(bus)
        if len(ids) > 1:
            raise RuntimeError(f"모터가 {len(ids)}개 응답합니다 (ID {sorted(ids)}) — "
                               f"'{name}' 모터 하나만 보드에 연결하세요")
        bus.setup_motor(name, initial_baudrate=baud, initial_id=cur_id)
        bus.set_baudrate(bus.default_baudrate)
        after = M.scan_ids(bus)
        if target not in after:
            raise RuntimeError(f"ID {target} 기록 후 응답이 없습니다 — 전원/배선 확인 후 다시 시도")
        self.done.append({"name": name, "id": target, "from_id": int(cur_id), "baud": int(baud)})
        self.last = f"{name}: ID {cur_id} → {target} (baud {baud} → {bus.default_baudrate})"
        self.idx += 1
        if self.idx >= len(self.ORDER):
            self._close(locked=True)    # 포트를 먼저 닫고 '끝' 으로 — 끝으로 보이는 순간 다른 쪽이 같은 포트를 열 수 있음 (Windows)
            self.stage = "done"

    def _close(self, locked=False):
        bus, self.bus = self.bus, None
        if bus is not None:
            if not locked:
                self.lock.acquire()
            try:
                bus.disconnect(disable_torque=False)
            except Exception:
                pass
            finally:
                if not locked:
                    self.lock.release()

    def cancel(self):
        self._close()
        self.stage = "idle"

    def state(self):
        cur = self.current
        cid = None
        if cur is not None:
            cid = self.bus.motors[cur].id if self.bus is not None else len(self.ORDER) - self.idx
        return {"stage": self.stage, "port": self.port, "role": self.role, "order": self.ORDER,
                "idx": self.idx, "current": cur, "current_id": cid,
                "done": self.done, "err": self.err, "last": self.last}


MOTORSETUP = MotorSetupSession()


class ArmCheckSession:
    """셋업 탭 '팔 불량 점검'. 판정 로직은 tools_armcheck 를 그대로 씁니다.

    기본 점검은 서보에 아무것도 쓰지 않습니다. 쓸기를 고르면 Torque_Enable=0 만 씁니다.
    모터를 구동하는 시험은 없습니다."""

    def __init__(self):
        self.lock = threading.Lock()
        self.history = {}        # port -> 마지막 판정 요약 (셋업 마법사가 봅니다)
        self._reset()

    def _reset(self):
        self.io = None
        self.port = ""
        self.role = ""
        self.stage = "idle"      # idle | checking | sweeping | done | error
        self.rep = None
        self.tracker = None
        self.present = []
        self.err = ""
        self._run = False
        self._th = None

    @property
    def active(self):
        return self.stage in ("checking", "sweeping")

    @staticmethod
    def module():
        """기종별 점검 모듈 — 같은 함수 이름·결과 형식 (SO-ARM101: tools_armcheck, OMX: tools_dxlcheck)."""
        if kind()["bus"][1] == "DynamixelMotorsBus":
            import tools_dxlcheck as AC
        else:
            import tools_armcheck as AC
        return AC

    def start(self, port, role, sweep):
        AC = self.module()
        if self.active:
            raise RuntimeError("이미 점검 중")
        self._close()
        self._reset()
        self.AC = AC
        self.port, self.role, self.stage = port, role, "checking"
        try:
            # OMX 는 리더/팔로워 모터 ID 가 달라 역할이 필요합니다 (모르면 팔로워)
            self.io = AC.BusIO(port, role or "follower") if hasattr(AC, "MOTORS") else AC.BusIO(port)
        except Exception as e:
            raise RuntimeError(f"포트를 열 수 없습니다 ({type(e).__name__}: {e})")
        rep = AC.new_report(self.io) if hasattr(AC, "new_report") else AC.Report()
        present = AC.check_presence(self.io, rep)
        AC.check_static(self.io, rep, present, role=role or None)
        self.rep, self.present = rep, present
        if sweep and present:
            AC.torque_off(self.io, present)
            self.tracker = AC.SweepTracker(present)
            self.stage = "sweeping"
            self._run = True
            self._th = threading.Thread(target=self._sample, daemon=True)
            self._th.start()
        else:
            AC.finalize(rep)
            self._close()
            self.stage = "done"
            self._remember()

    def _remember(self):
        d = self.rep.as_dict()
        self.history[self.port] = {
            "verdict": d["verdict"], "code": d["code"], "power": d["power"],
            "role": self.role, "when": time.strftime("%H:%M"),
            "missing": [j for j, m in d["motors"].items() if m.get("model") is None],
            # 3D 에서 모터 색으로 보여 줄 관절별 판정
            "levels": {j: ("MISSING" if m.get("model") is None else m.get("level"))
                       for j, m in d["motors"].items()},
            # 모터 EEPROM 에 남아 있는 캘리브레이션 (lerobot write_calibration 이 쓰는 3개 레지스터)
            "eeprom": {j: {"homing_offset": m.get("homing"), "range_min": m.get("min_lim"),
                           "range_max": m.get("max_lim")}
                       for j, m in d["motors"].items() if m.get("model") is not None}}

    def _sample(self):
        AC = self.AC
        ids = getattr(self.io, "ids", None) or AC.IDS
        while self._run:
            for j in self.present:
                if not self._run:
                    break
                with self.lock:
                    v, err = self.io.read(ids[j], "Present_Position")
                if hasattr(AC, "MOTORS"):
                    if err & 0x80:            # Dynamixel: 응답 Error 는 Alert 비트만 의미가 같습니다
                        self.rep.alert[j] = True
                else:
                    self.rep.note_err(j, err)
                self.tracker.feed(j, v)
            time.sleep(0.01)

    def _stop_sampler(self):
        self._run = False
        th, self._th = self._th, None
        if th is not None:
            th.join(timeout=2)

    def finish(self):
        AC = self.AC
        if self.stage != "sweeping":
            raise RuntimeError("쓸기 중이 아닙니다")
        self._stop_sampler()
        self.tracker.judge(self.rep)
        AC.finalize(self.rep)
        self._close()
        self.stage = "done"
        self._remember()

    def fail(self, e):
        self._stop_sampler()
        self._close()
        self.stage = "error"
        self.err = str(e)

    def _close(self):
        io, self.io = self.io, None
        if io is not None:
            with self.lock:
                io.close()

    def cancel(self):
        self._stop_sampler()
        self._close()
        self._reset()

    def state(self):
        d = {"stage": self.stage, "port": self.port, "role": self.role, "err": self.err}
        if self.rep is not None and self.stage in ("sweeping", "done"):
            d["report"] = self.rep.as_dict()
            d["partial"] = self.stage != "done"
        if self.stage == "sweeping" and self.tracker is not None:
            d["live"] = self.tracker.live()
        return d


ARMCHECK = ArmCheckSession()


def calib_file(role, calib_id, k=None):
    """lerobot 이 쓰는 캘리브레이션 파일 경로. 기종마다 폴더가 다릅니다
    (robots/so_follower, robots/omx_follower ...) — 같은 id 라도 서로 섞이지 않습니다."""
    return CALIB_ROOT / (k or kind())["calib_dir"][role] / f"{calib_id}.json"


class VerifySession:
    """셋업 마법사 '확인' 단계. 캘리브레이션 파일로 정규화한 현재 관절값을 읽기만 합니다.
    서보에는 쓰지 않습니다 — '토크 끄기' 를 누를 때만 Torque_Enable=0.

    서보 EEPROM 의 Homing_Offset 이 파일과 다르면, 연결할 때 lerobot 이 파일 값을 써 넣습니다
    (write_calibration). 그때 보일 값을 미리 보여 주려고 그 차이만큼 보정해서 정규화합니다."""

    def __init__(self):
        self.lock = threading.Lock()
        self._reset()

    def _reset(self):
        self.bus = None
        self.side = self.role = ""
        self.on = False
        self.joints = {}
        self.torque = {}
        self.adj = {}
        self.warn = []
        self.err = ""
        self._th = None

    @property
    def active(self):
        return self.on or self.bus is not None

    def start(self, side, role):
        self.stop()
        arm = ARM_CFGS[side]
        port = arm.get(f"{role}_port") or ""
        f = calib_file(role, arm[f"{role}_id"])
        if not port:
            raise RuntimeError("포트가 지정되지 않았습니다")
        if not f.is_file():
            raise RuntimeError(f"캘리브레이션 파일이 없습니다: {f}")
        # lerobot 장치가 만드는 버스 — 모터 구성·정규화 방식·캘리브레이션 파일이 연결 때와 똑같습니다
        bus = make_bus(role, port, calib_id=arm[f"{role}_id"])
        cal = bus.calibration
        if set(cal) != set(CTL_JOINTS):
            raise RuntimeError(f"캘리브레이션 파일이 이 기종 형식이 아닙니다: {f}")
        bus.connect(handshake=False)
        try:
            eeprom = bus.sync_read("Homing_Offset", normalize=False)
            self.torque = {k: int(v) for k, v in bus.sync_read("Torque_Enable", normalize=False).items()}
        except Exception:
            bus.disconnect(disable_torque=False)
            raise
        # 연결 때 파일 값이 써지면 Present 가 얼마나 바뀌는지.
        # Feetech: Present = Actual - Homing → (EEPROM - 파일),  Dynamixel: Present = Actual + Homing → (파일 - EEPROM)
        sign = kind()["homing_sign"]
        self.adj = {n: sign * (int(eeprom[n]) - int(cal[n].homing_offset)) for n in CTL_JOINTS}
        diff = [n for n, v in self.adj.items() if v]
        self.warn = ([f"서보에 저장된 homing offset 이 파일과 다릅니다 ({', '.join(diff)}) — "
                      "Control·수집에서 연결할 때 파일 값이 써집니다. 아래 값은 그 기준입니다."] if diff else [])
        self.bus, self.side, self.role, self.err = bus, side, role, ""
        self.on = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        last_t = 0.0
        while self.on:
            try:
                with self.lock:
                    raw = self.bus.sync_read("Present_Position", normalize=False)
                    if time.monotonic() - last_t > 1.0:
                        self.torque = {k: int(v) for k, v in
                                       self.bus.sync_read("Torque_Enable", normalize=False).items()}
                        last_t = time.monotonic()
                ids = {self.bus.motors[n].id: int(v) + self.adj.get(n, 0) for n, v in raw.items()}
                norm = self.bus._normalize(ids)
                self.joints = {n: round(float(norm[self.bus.motors[n].id]), 1) for n in raw}
                self.err = ""
            except Exception as e:
                self.err = f"{type(e).__name__}: {e}"
            time.sleep(0.05)

    def torque_off(self):
        if not self.on:
            raise RuntimeError("확인 중이 아닙니다")
        with self.lock:
            failed = torque_off_all(self.bus)
            self.torque = {k: int(v) for k, v in self.bus.sync_read("Torque_Enable", normalize=False).items()}
        if failed:
            raise RuntimeError(f"토크 해제 실패: {', '.join(failed)}")

    def stop(self):
        self.on = False
        th, self._th = self._th, None
        if th is not None:
            th.join(timeout=2)
        bus = self.bus
        if bus is not None:
            try:
                bus.disconnect(disable_torque=False)     # 토크 상태는 건드리지 않습니다
            except Exception:
                pass
        self.bus = None                 # 닫은 뒤에 비웁니다 — active 가 그때까지 '사용 중' 으로 남게
        self._reset()

    def state(self):
        return {"on": self.on, "side": self.side, "role": self.role, "joints": self.joints,
                "torque_on": [k for k, v in self.torque.items() if v], "warn": self.warn, "err": self.err}


VERIFY = VerifySession()


ARM_JOB_KINDS = ("record", "rollout", "replay")     # 팔로워(시리얼)를 잡는 작업 종류


def busy_with(kinds):
    for j in jobs_index():
        if j["alive"] and j["kind"] in kinds:
            return j
    return None


def robot_busy(control=True):
    """팔(시리얼)을 쓰는 작업: record/rollout + 제어 탭 수동 제어 + Setup 포트 감시.
    학습은 팔·환경 설정을 쓰지 않으므로(모델은 시작할 때 프로젝트에 붙음) 셋업·캘리브레이션·환경 전환은 학습 중에도 됩니다.
    control=False 는 제어 탭 자신이 쓰는 검사 — 제어 탭의 점유는 빼고 봅니다."""
    if control and (ports_held() or CTL_OWNER is not None):     # 연결 중(약 1초)도 점유로 봅니다
        return {"id": "manual-control (제어 탭)", "kind": "control", "alive": True}
    if WATCH.on:
        return {"id": "port-watch (로봇 › 포트·카메라)", "kind": "setup", "alive": True}
    if CALIB.active:
        return {"id": "calibration (캘리브레이션 탭)", "kind": "calib", "alive": True}
    if MOTORSETUP.active:
        return {"id": "motor-id-setup (로봇 › 포트·카메라)", "kind": "setup", "alive": True}
    if ARMCHECK.active:
        return {"id": "arm-check (로봇 › 포트·카메라)", "kind": "setup", "alive": True}
    if VERIFY.active:
        return {"id": "verify (셋업 마법사)", "kind": "setup", "alive": True}
    return busy_with(ARM_JOB_KINDS)


def gpu_or_loop_busy():
    """학습 시작을 막아야 하는 작업 (Control 수동 제어는 학습과 동시 가능). 패키지 설치 중이면 반쯤 깔린 모듈을 읽으므로 같이 막습니다"""
    return busy_with((*ARM_JOB_KINDS, "train", "install"))


def busy_warn_html(busy, what, scope="all"):
    """'실행 중이라 못 함' 배지. 끝내는 방법을 함께 적고, 풀리면 페이지를 다시 불러 바로 시작할 수 있게 합니다.
    scope 는 /api/busy 가 볼 범위 — 페이지가 막힌 조건과 같아야 합니다 (all: 수집·추론, control: 제어 탭)."""
    if not busy:
        return ""
    how = ""
    if busy.get("kind") == "control":
        how = (" 제어 탭을 닫거나 다른 탭으로 옮기면 토크를 끄고 연결을 풉니다 (팔이 떨어지지 않게 받쳐 두세요). "
               "다른 기기·브라우저에 제어 탭이 열려 있으면 거기서 닫으세요.")
    elif busy.get("kind") in ("record", "rollout", "train"):
        how = ' <a href="/jobs">작업</a> 탭에서 중지할 수 있습니다.'
    return (f'<p class="badge b-warn" style="white-space:normal">실행 중: {esc(busy["id"])} — 끝나야 {what} 수 있습니다.{how}</p>'
            f'<script>(function(){{const t=setInterval(async()=>{{try{{const r=await (await fetch("/api/busy?scope={scope}",{{cache:"no-store"}})).json();'
            'if(!r.busy){clearInterval(t);location.reload();}}catch(e){}},2000);})();</script>')


@app.get("/api/busy")
def api_busy(scope: str = "all"):
    b = robot_busy(control=False) if scope == "control" else exclusive_busy()
    return {"busy": b["id"] if b else ""}


def exclusive_busy():
    """수집·추론 시작을 막는 작업 — 팔을 쓰는 작업 + 학습 (학습이 CPU·GPU 를 잡아 수집 주기가 밀림)"""
    return robot_busy() or busy_with(("train", "install"))


# ----------------------------- 화면 공통 ------------------------------------
CSS = WEB.render("css.html")


def need_html(title, desc, href, btn):
    """먼저 해야 할 일이 남아 그 화면의 시작 버튼을 막았을 때 띄우는 큰 안내 — 다음에 갈 곳을 버튼으로."""
    return (f'<div class="card needcard"><div class=needtxt><b>{title}</b><span class=muted>{desc}</span></div>'
            f'<a class="btnlink primary" href="{href}">{btn}</a></div>')


def setup_needed_html():
    """포트가 아직 지정되지 않았을 때 각 탭 상단에 띄우는 안내."""
    if ports_configured():
        return ""
    return need_html("먼저 팔을 연결하세요", "USB 포트가 아직 지정되지 않았습니다 — 셋업 마법사에서 팔(보드)을 하나씩 연결합니다.",
                     "/setup/wizard", "셋업 마법사 시작")


# 상단 작업 표시에 쓰는 작업 종류 이름 (영어 화면은 사전의 <span class=jobk>…</span> 항목으로 바뀝니다)
JOB_KIND_LABEL = {"record": "수집", "train": "학습", "cloudtrain": "클라우드 학습", "rollout": "실행", "replay": "재생", "control": "제어",
                  "setup": "포트 감시", "hub": "허브", "install": "설치", "ovconvert": "OpenVINO 변환",
                  "repair": "복구", "delete": "삭제", "dsedit": "데이터셋 편집"}


def row_menu(items):
    """목록 줄의 ⋯ 메뉴. items = [(이름, href 또는 None, onclick 또는 None, 위험 여부, title)]"""
    out = []
    for label, href, onclick, danger, title in items:
        cls = ' class=danger' if danger else ''
        tt = f' title="{esc(title)}"' if title else ''
        if href:
            out.append(f'<a href="{esc(href)}"{cls}{tt}>{label}</a>')
        else:
            out.append(f'<button type=button{cls}{tt} onclick="{onclick}">{label}</button>')
    return f'<details class=rowmenu><summary aria-label="더 보기 메뉴">⋯</summary><div class=menu>{"".join(out)}</div></details>'


# 큰 탭 → 하위 탭. (그룹 키, 큰 탭 이름, 큰 탭 주소, [(주소, 하위 탭 이름, 화면 키)]) — 화면 키는 각 페이지가 nav_html 에 넘기는 값
NAV_GROUPS = [
    ("robot", "로봇", "/setup", [("/setup/wizard", "셋업 마법사", "wz"), ("/setup", "포트·카메라", "st"),
                                 ("/calib", "캘리브레이션", "cb"), ("/control", "제어", "ct")]),
    ("data", "데이터", "/", [("/", "데이터셋", "ds"), ("/collect", "수집", "co"), ("/hub", "허브", "hb")]),
    ("train", "학습", "/train", [("/train", "새 학습", "tr"), ("/models", "모델", "md")]),
    ("run", "실행", "/rollout", [("/rollout", "실행", "ro")]),
]


# ----------------------------- 업데이트 알림 ---------------------------------
# 시작 1분 뒤와 그 뒤 6시간마다 git fetch 로 원격 브랜치에 새 커밋이 있는지만 봅니다 (받거나 바꾸지 않음).
# 인터넷이 없거나 git 설치가 아니면 조용히 넘어갑니다. 끄기: OPENMIMIC_UPDATE_CHECK=0
UPDATE = {"behind": 0, "branch": "", "checked": 0.0, "error": ""}
UPDATE_EVERY_S = 6 * 3600
UPDATE_CMD = "OpenMimic.bat update" if sys.platform == "win32" else "./openmimic.sh update"
UPDATE_DIR = Path(__file__).resolve().parent      # git 저장소인 OpenMimic 코드 폴더


def _git(*args, timeout=30):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "LC_ALL": "C"}
    return subprocess.run(["git", "-C", str(UPDATE_DIR), *args], capture_output=True,
                          text=True, timeout=timeout, env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # Windows 백그라운드 실행에서 콘솔 창이 뜨지 않게


def check_update():
    """원격 추적 브랜치(@{u})를 fetch 하고 HEAD 보다 앞선 커밋 수를 UPDATE 에 적습니다."""
    try:
        up = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if up.returncode or "/" not in up.stdout.strip():
            UPDATE.update(behind=0, branch="", error="원격 추적 브랜치 없음", checked=time.time())
            return UPDATE
        remote, branch = up.stdout.strip().split("/", 1)
        f = _git("fetch", "--quiet", "--no-tags", remote, branch, timeout=60)
        if f.returncode:
            UPDATE.update(error=(f.stderr.strip().splitlines() or ["git fetch 실패"])[-1][:200], checked=time.time())
            return UPDATE
        n = _git("rev-list", "--count", "HEAD..@{u}")
        UPDATE.update(behind=int(n.stdout.strip() or 0) if not n.returncode else 0, branch=branch, error="",
                      checked=time.time())
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        UPDATE.update(error=str(e)[:200], checked=time.time())
    return UPDATE


def start_update_checker():
    if os.environ.get("OPENMIMIC_UPDATE_CHECK", "1").strip().lower() in ("0", "off", "false", "no"):
        return

    def loop():
        time.sleep(60)
        while True:
            check_update()
            time.sleep(UPDATE_EVERY_S)
    threading.Thread(target=loop, name="update-check", daemon=True).start()


def update_chip():
    if UPDATE["behind"] <= 0:
        return ""
    tip = ("새 버전이 있습니다 — 실행 중인 작업이 없을 때 OpenMimic 을 켠 터미널(창)에서 Ctrl+C 로 끈 뒤 이 명령을 실행하세요: "
           f"{UPDATE_CMD} ({UPDATE['branch']} · +{UPDATE['behind']})")
    return (f'<a href="/jobs" title="{esc(tip)}" onclick="alert(this.title);return false">'
            f'<span class="badge b-warn">업데이트 있음</span></a>')


def nav_html(active=""):
    """상단바: 브랜드 · 큰 탭 4개 | 열린 프로젝트 칩 · (문제일 때만) 포트 미설정 · (실행 중일 때만) 작업 표시 · ☰ 메뉴.
    프로젝트 목록은 칩, 작업 목록·한/영·전체화면은 ☰ 메뉴, 허브는 데이터 › 허브 하위 탭에 있습니다."""
    running = [j for j in jobs_index() if j["alive"] and j["kind"] != "sim"]     # 예전 판의 가상 장치 작업은 숨김
    if any_arm_connected():
        running = [{"id": "manual-control", "kind": "control"}] + running
    pname, _ = active_project()
    arms = "양팔" if BIMANUAL else "한팔"
    right = (f'<a href="/projects" class=chip title="열린 프로젝트 — 누르면 프로젝트 목록 (장비 구성: {esc(env_name())})">'
             f'<span class="badge{" b-run" if pname else ""}">{esc(pname) if pname else "프로젝트 없음"}'
             f'<span class=chipsub> · {esc(kind()["label"])} {arms}</span></span></a>')
    if not ports_configured():         # 문제가 있을 때만 뜨는 칩
        right += '<a href="/setup/wizard" title="셋업 마법사에서 포트를 정하세요"><span class="badge b-warn">포트 미설정</span></a>'
    right += update_chip()             # 새 버전이 있을 때만
    if running:                        # 대기 중에는 아무것도 띄우지 않습니다
        j = running[0]
        extra = f' +{len(running) - 1}' if len(running) > 1 else ''
        label = JOB_KIND_LABEL.get(j["kind"], j["kind"])
        href = "/jobs" if j["kind"] == "control" else f'/jobs/{esc(j["id"])}'
        right += (f'<a href="{href}" class=jobtxt title="실행 중인 작업 — {esc(j["id"])}"><span class="dot live"></span>'
                  f'<span class=jobk>{esc(label)}</span><span class=jobid> · {esc(j["id"])}</span>{extra}</a>')

    def tab(href, label, key):
        return f'<a href="{href}"{" class=on" if key == active else ""}><span class=tl>{label}</span></a>'

    # 작업 순서대로 큰 탭 4개: 로봇 → 데이터 → 학습 → 실행. 같은 일의 화면은 아래 하위 탭으로 묶습니다
    group = next((g for g in NAV_GROUPS if active in [k for _, _, k in g[3]]), None)
    tabs = "".join(f'<a href="{g[2]}"{" class=on" if g is group else ""}><span class=tl>{g[1]}</span></a>' for g in NAV_GROUPS)
    sub = ""
    if group and len(group[3]) > 1:
        sub = ('<div class=subnav>' + "".join(tab(h, lb, k) for h, lb, k in group[3]) + '</div>')
    items = [f'<a href="{h}"{" class=on" if k == active else ""}><span class=tl>{lb}</span></a>'
             for h, lb, k in (("/projects", "프로젝트", "pj"), ("/jobs", "작업", "jb"))]
    if I18N_FILE.is_file():            # 영어 사전이 있을 때만 한/영 전환
        items.append('<a href="/lang">한국어 / English</a>')
    items.append('<button type=button onclick="toggleFS()"><span class=tl>전체화면</span></button>')
    menu = (f'<details class="navmore appmenu"{" data-on=1" if active in ("pj", "jb") else ""}>'
            f'<summary aria-label="더 보기 메뉴">☰</summary><div class=navmenu>{"".join(items)}</div></details>')
    return (f'<div class=appbar><div class=brand><a href="/">OpenMimic</a></div>'
            f'<div class=nav>{tabs}</div><div class=statuscluster>{right}</div>{menu}</div>' + sub
            + (f'<div class=warnbar>{esc(calib_root_warning())}</div>' if calib_root_warning() else ''))


# ----------------------------- PWA / 키오스크 -------------------------------
@app.get("/manifest.webmanifest")
def api_manifest():
    return JSONResponse({
        "name": "OpenMimic — Robot Arm Imitation Learning", "short_name": "OpenMimic",
        "start_url": "/", "scope": "/", "display": "fullscreen",
        "orientation": "landscape",
        "background_color": "#0f1216", "theme_color": "#161b21",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }, media_type="application/manifest+json")


@app.get("/icon-{size}.png")
def api_icon(size: int):
    size = max(16, min(1024, size))
    return Response(content=icon_png(size), media_type="image/png")


@app.get("/sw.js")
def api_sw():
    js_src = ("self.addEventListener('install',function(e){self.skipWaiting();});"
              "self.addEventListener('activate',function(e){self.clients.claim();});"
              "self.addEventListener('fetch',function(){});")
    return Response(content=js_src, media_type="application/javascript")


# ----------------------------- 페이지: 데이터셋 -------------------------------
# ----------------------------- 프로젝트 ---------------------------------------
def dataset_thumb(ds):
    """썸네일용: 첫 에피소드의 첫 카메라 영상 URL 과 시작 시각. 프레임은 브라우저가 뽑습니다
    (서버에서 디코딩하지 않으므로 AV1 등 코덱과 무관)."""
    try:
        segs = ep_video_segments(episodes_df(ds), 0)
    except Exception:
        return None
    if not segs:
        return None
    s0 = segs[0]
    return {"url": f"/videos/{ds}/{s0['path']}", "t": s0["from"]}


def projects_view():
    d = load_projects()
    dsets = {x["name"]: x for x in list_datasets()}
    ckpt_runs = {r.split("/checkpoints/")[0] for r in list_checkpoints()}
    runs = {p.name for p in OUT_ROOT.iterdir() if p.is_dir()} if OUT_ROOT.exists() else set()
    assigned = set()
    meta = load_dsmeta()
    envs = {e["name"]: e for e in list_envs()}
    out = []
    for name, pr in d["projects"].items():
        ds = [dsets[x] for x in pr["datasets"] if x in dsets]
        assigned.update(x["name"] for x in ds)
        latest = max(ds, key=lambda x: meta.get(x["name"], {}).get("created", ""), default=None)
        ei = envs.get(pr["env"]) or {}
        out.append({"name": name, "task": pr["task"], "env": pr["env"],
                    "env_robot": ei.get("robot", ""), "env_mode": ei.get("mode", ""),
                    "env_missing": bool(pr["env"]) and not ei,
                    "datasets": [{"name": x["name"], "episodes": x["episodes"]} for x in ds],
                    "episodes": sum(x["episodes"] for x in ds if isinstance(x["episodes"], int)),
                    "models": [{"name": m, "has_ckpt": m in ckpt_runs} for m in pr["models"] if m in runs],
                    "updated": pr.get("updated", ""), "created": pr.get("created", ""),
                    "thumb": dataset_thumb(latest["name"]) if latest else None})
    out.sort(key=lambda x: x["updated"], reverse=True)
    unassigned = [{"name": n, "episodes": x["episodes"]} for n, x in dsets.items() if n not in assigned]
    return {"active": d["active"], "projects": out, "unassigned": unassigned,
            "envs": list(envs), "env": env_name(),
            "robots": {k: v["label"] for k, v in ROBOT_KINDS.items()}, "robot_now": robot_key(),
            "all": {"datasets": len(dsets),
                    "episodes": sum(x["episodes"] for x in dsets.values() if isinstance(x["episodes"], int)),
                    "models": len(runs)}}


@app.get("/api/projects")
def api_projects():
    return projects_view()


@app.post("/api/projects/save")
async def api_project_save(req: Request):
    b = await jbody(req)
    name = bstr(b, "name")
    old = bstr(b, "old")
    if not safe_name(name):
        return JSONResponse({"error": "프로젝트 이름은 영문/숫자/._- 만"}, status_code=400)
    d = load_projects()
    if old and old not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {old}"}, status_code=400)
    if name != old and name in d["projects"]:
        return JSONResponse({"error": f"이미 있는 프로젝트: {name}"}, status_code=400)
    task = bstr(b, "task")[:300]
    # 프로젝트 = 환경 하나. 새 프로젝트는 같은 이름의 빈 환경을 만들고, 이름을 바꾸면 그 환경 이름도 같이 바꿉니다
    if not old or name != old:
        if _env_file(name).exists():
            return JSONResponse({"error": f"같은 이름의 환경 '{name}' 이 이미 있습니다 — 다른 프로젝트 이름을 쓰거나 "
                                          "로봇 › 포트·카메라 맨 아래 고급에서 그 구성을 지운 뒤 만드세요"}, status_code=400)
    busy = robot_busy()
    if busy and (b.get("activate") or (old and name != old and d["projects"][old].get("env") == env_name())):
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    if not old:
        robot = b.get("robot") or robot_key()
        mode = b.get("mode") or "single"
        if robot not in ROBOT_KINDS or mode not in ("single", "bimanual"):
            return JSONResponse({"error": "기종·구성 값이 잘못됐습니다"}, status_code=400)
        try:
            await asyncio.to_thread(create_env, name, robot, mode, task)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        pr = {"datasets": [], "models": [], "created": time.strftime("%Y-%m-%d %H:%M"), "env": name}
    else:
        pr = d["projects"].pop(old)
    pr["task"] = task
    _touch(pr)
    d["projects"][name] = pr
    if old and d["active"] == old:
        d["active"] = name
    if not old and b.get("activate"):
        d["active"] = name
    save_projects(d)
    try:
        if old and name != old and pr.get("env") == old and _env_file(old).exists():
            await asyncio.to_thread(rename_env, old, name)       # 프로젝트·데이터셋의 환경 기록도 같이 바뀝니다
        if not old and b.get("activate"):
            await asyncio.to_thread(activate_env, name)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return await asyncio.to_thread(projects_view)


@app.post("/api/projects/activate")
async def api_project_activate(req: Request):
    b = await jbody(req)
    name = bstr(b, "name")
    d = load_projects()
    if name and name not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {name}"}, status_code=400)
    env = d["projects"][name].get("env", "") if name else ""
    if env and env != env_name():
        # 프로젝트를 열면 그 프로젝트의 환경(포트·캘리브레이션·카메라)으로 바꿉니다. 환경 파일이 지워졌으면 빈 환경을 다시 만듭니다
        busy = robot_busy()
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 여세요 (프로젝트를 열면 환경이 바뀝니다)"},
                                status_code=400)
        try:
            if not _env_file(env).exists() and safe_name(env):
                await asyncio.to_thread(create_env, env, robot_key(), CFG["mode"], d["projects"][name].get("task", ""))
            await asyncio.to_thread(activate_env, env)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
    d["active"] = name
    save_projects(d)
    return await asyncio.to_thread(projects_view)


@app.post("/api/projects/delete")
async def api_project_delete(req: Request):
    b = await jbody(req)
    d = load_projects()
    name = bstr(b, "name")
    if name not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {name}"}, status_code=400)
    env = d["projects"][name].get("env", "")
    # 프로젝트 자기 환경(같은 이름, 다른 프로젝트가 안 씀)이면 같이 지웁니다. 캘리브레이션 파일·데이터셋·모델은 남깁니다
    own = (env == name and _env_file(env).exists()
           and not any(p.get("env") == env for n, p in d["projects"].items() if n != name))
    note = ""
    if own:
        busy = robot_busy() if env == env_name() else None
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지우세요"}, status_code=400)
        try:
            await asyncio.to_thread(delete_env, env)
        except ValueError as e:
            note = f"프로젝트는 지웠고 환경은 남겼습니다 ({env}): {e}"
    del d["projects"][name]
    if d["active"] == name:
        d["active"] = ""
    save_projects(d)
    v = await asyncio.to_thread(projects_view)
    v["note"] = note
    return v


@app.post("/api/projects/assign")
async def api_project_assign(req: Request):
    b = await jbody(req)
    kind = b.get("kind")
    item = bstr(b, "item")
    if kind not in ("datasets", "models") or not safe_name(item):
        return JSONResponse({"error": "잘못된 요청"}, status_code=400)
    try:
        assign_to_project(kind, item, bstr(b, "project"))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return await asyncio.to_thread(projects_view)


@app.get("/projects", response_class=HTMLResponse)
def projects_page():
    return CSS + nav_html("pj") + PROJECTS_HTML


GS_COOKIE = "openmimic_gs"            # "hide" = 시작하기 안내 숨김
WIZ_COOKIE = "openmimic_wiz"           # 셋업 마법사를 한 번이라도 연 브라우저 — 첫 실행 자동 이동은 한 번만


def getting_started():
    """처음 쓰는 사람용 5단계 — (이름, 설명, 링크, 버튼 글, 완료 여부)."""
    cal = calib_status()
    return [
        ("셋업", "팔(보드)을 USB 에 꽂고 리더·팔로워 포트를 정합니다",
         "/setup/wizard", "셋업 마법사", ports_configured()),
        ("캘리브레이션", "관절을 손으로 움직여 범위를 기록합니다 — 셋업 마법사에서 이어서 합니다", "/setup/wizard", "캘리브레이션",
         all(c["ok"] for sd in cal.values() for c in sd.values())),
        ("수집", "리더 팔로 시연해 데이터셋을 만듭니다 (보통 에피소드 50개 안팎)", "/collect", "수집하러 가기",
         any(isinstance(d["episodes"], int) and d["episodes"] > 0 for d in list_datasets())),
        ("학습", "모은 데이터셋으로 정책(ACT 등)을 학습합니다", "/train", "학습하러 가기", bool(list_checkpoints())),
        ("실행", "학습한 모델로 팔을 자율 구동하고 성공률을 기록합니다", "/rollout", "실행하러 가기",
         any(j["kind"] == "rollout" for j in jobs_index())),
    ]


def getting_started_html(request):
    steps = getting_started()
    done = sum(1 for st in steps if st[4])
    if done == len(steps):
        return ""
    if request.cookies.get(GS_COOKIE) == "hide":
        return ('<p class=muted style="margin:-8px 0 14px"><a href="#" onclick="document.cookie=\'openmimic_gs=; path=/; max-age=0\';'
                'location.reload();return false">시작하기 안내 다시 보기</a></p>')
    nxt = next(i for i, st in enumerate(steps) if not st[4])
    lis = ""
    for i, (name, desc, href, btn, ok) in enumerate(steps):
        state = "done" if ok else ("next" if i == nxt else "todo")
        mark = "✓" if ok else str(i + 1)
        action = (f'<a class="btnlink{" primary" if state == "next" else ""}" href="{href}">{btn}</a>'
                  if not ok else '<span class="badge b-ok">완료</span>')
        lis += (f'<li class={state}><span class=gsn>{mark}</span><div class=gst><b class=gsname>{name}</b>'
                f'<span class=muted>{desc}</span></div>{action}</li>')
    return (f'<div class="card gs"><div class=gshead><b>시작하기</b><span class=muted>{done} / {len(steps)} 완료 — '
            f'위에서부터 차례로 하면 됩니다</span><button class=gshide onclick="document.cookie=\'openmimic_gs=hide; path=/; '
            f'max-age=31536000\';location.reload()">숨기기</button></div><ol class=gsteps>{lis}</ol></div>')


@app.get("/", response_class=HTMLResponse)
def index(request: Request, all: int = 0):
    # 처음 실행(포트 미설정 · 데이터셋·모델 없음)이고 이 브라우저가 셋업 마법사를 연 적이 없으면 마법사부터
    if (not request.cookies.get(WIZ_COOKIE) and not ports_configured()
            and not list_datasets() and not list_checkpoints()):
        return RedirectResponse("/setup/wizard", status_code=303)
    pname, pr = active_project()
    projects = load_projects()["projects"]
    owner = {x: n for n, pj in projects.items() for x in pj["datasets"]}
    dsets = list_datasets()
    show_all = bool(all) or not pname
    view = dsets if show_all else [d for d in dsets if owner.get(d["name"]) == pname]
    for d in view:                         # 크기는 보이는 줄만 셉니다
        d["bytes"], d["files"] = dir_size(DATA_ROOT / d["name"])
    cur_env = env_name()

    def _row(d):
        n = d["name"]
        mismatch = ' <span class="badge b-warn">모드 불일치</span>' \
            if not robot_type_ok(d["robot_type"]) else ""
        broken = dataset_unfinalized(n)
        if broken:
            # 문제 표시와 고치는 버튼을 한 덩어리로 — 줄마다 버튼이 하나 더 늘지 않게
            mismatch += (f' <button class="badge b-bad fixbadge" onclick="repairDs({jsattr(n)})" '
                         f'title="녹화가 끊겨 에피소드 색인이 없습니다 — 열리지 않습니다. 누르면 복구">마무리 안 됨 · 복구</button>')
        if d["version"] != "v3.0":           # 예전 형식만 표시 (v3.0 이 기본)
            mismatch += f' <span class="badge b-warn">{esc(d["version"])}</span>'
        projcell = ""
        if show_all and projects:
            opts = "".join(f'<option value="{esc(x)}"{" selected" if owner.get(n) == x else ""}>{esc(x)}</option>'
                           for x in projects)
            projcell = (f'<td><select onchange="moveDs({jsattr(n)},this.value)">'
                        f'<option value="">미분류</option>{opts}</select></td>')
        menu = row_menu([("리뷰", f"/ds/{n}", None, False, ""),
                         ("다운로드", f"/api/download/{n}", None, False, f"폴더를 그대로 tar 로 내려받습니다 ({d['files']}개 파일)"),
                         ("삭제", None, f"delDs({jsattr(n)})", True, "")])
        return (f'<tr><td><a href="/ds/{esc(n)}" class=mono>{esc(n)}</a></td>'
                f'<td class=num>{esc(d["episodes"])}</td>'
                f'<td class=num title="{esc(d["fps"])} fps">{esc(d["frames"])}</td>'
                f'<td class=mono style="color:var(--muted)">{esc(d["robot_type"])}{mismatch}</td>{projcell}'
                f'<td class=num style="color:var(--muted)">{esc(human_bytes(d["bytes"]))}</td>'
                f'<td style="text-align:right;white-space:nowrap">{menu}</td></tr>')
    rows = "".join(_row(d) for d in view)
    ncol = 6 + (1 if show_all and projects else 0)
    if rows:
        empty = ""
    elif show_all:
        empty = f'<tr><td colspan={ncol} class=muted>데이터셋이 없습니다 — 수집 탭에서 수집을 시작하세요</td></tr>'
    else:
        empty = (f'<tr><td colspan={ncol} class=muted>이 프로젝트에 데이터셋이 없습니다 — 수집에서 수집하면 자동으로 들어옵니다. '
                 f'기존 데이터셋은 <a href="/?all=1">전체 보기</a>에서 옮기세요.</td></tr>')
    if pname:
        head = (f'<p class=eyebrow>프로젝트 · {esc(pname)}</p><h2>데이터셋</h2>'
                f'<p class=muted>{esc(pr["task"]) or "<i>태스크 설명 없음</i>"}'
                + (f' <span class="badge b-warn">지금 환경은 {esc(cur_env)}</span>' if pr["env"] and pr["env"] != cur_env else "")
                + (' · <a href="/">이 프로젝트만 보기</a>' if show_all else ' · <a href="/?all=1">전체 보기</a>')
                + ' · <a href="/projects">프로젝트 목록</a></p>')
    else:
        head = ('<p class=eyebrow>전체 데이터셋</p><h2>데이터셋</h2>'
                '<p class=muted>프로젝트 구분 없이 모두 보는 중입니다 — <a href="/projects">프로젝트</a>를 열면 그 프로젝트 기준으로 보입니다.</p>')
    projhead = '<th>프로젝트</th>' if show_all and projects else ''
    return f"""{CSS}{nav_html('ds')}<div class=wrap>
    {head}{getting_started_html(request)}
    <div class=card><table>
    <tr><th>이름</th><th class=num>에피소드</th><th class=num>프레임</th>
    <th>로봇</th>{projhead}<th class=num>크기</th><th></th></tr>
    {rows}{empty}</table></div>
    <details class=more><summary>데이터셋 가져오기 · 파일 형식</summary>
    <div class=card style="margin-top:8px"><div class=formgrid>
      <label class=f style="min-width:320px">데이터셋 가져오기 (.tar / .zip)
        <input type=file id=upf accept=".tar,.gz,.tgz,.zip"></label>
      <button class=primary onclick="upload('dataset')">가져오기</button><span class=muted id=upmsg></span></div>
      <p class=muted style="margin:6px 0 0">다른 OpenMimic 에서 다운로드한 파일이나 meta/info.json 이 든 LeRobot 데이터셋 폴더를 묶은 파일. 같은 이름이 있으면 _2 를 붙입니다.</p>
      <p class=muted style="margin:6px 0 0">다운로드 파일은 <b>LeRobotDataset v3.0</b> 폴더를 그대로 tar 로 감싼 것입니다 (압축 없음).
      <span class=mono>tar xf 이름_v3.0.tar</span> 로 풀면 lerobot 에서
      <span class=mono>LeRobotDataset(repo_id, root=풀린폴더)</span> 로 바로 열립니다.</p></div></details>
    </div>
    <script>
    {UPLOAD_JS}
    async function repairDs(name){{
      if(!confirm('"'+name+'" 를 복구합니다.\\n남아 있는 온전한 에피소드로 색인을 다시 만듭니다 (끊긴 마지막 에피소드는 잃을 수 있습니다).\\n고치기 전 meta·data 를 백업합니다. 계속할까요?')) return;
      const r=await fetch('/api/dataset/repair/'+encodeURIComponent(name),{{method:'POST'}}); const d=await r.json();
      if(d.error) alert(d.error); else location.href='/jobs/'+d.job;
    }}
    async function delDs(name){{
      const typed = prompt('데이터셋 "'+name+'" 을 통째로 삭제합니다.\\n확인을 위해 이름을 그대로 입력하세요:');
      if(typed !== name){{ if(typed!==null) alert('이름 불일치 — 취소됨'); return; }}
      const r = await fetch('/api/delete_dataset/'+encodeURIComponent(name), {{method:'POST'}});
      const d = await r.json();
      if(d.error) alert(d.error); else location.reload();
    }}
    async function moveDs(name, project){{
      const r = await fetch('/api/projects/assign', {{method:'POST', headers:{{'Content-Type':'application/json'}},
        body: JSON.stringify({{kind:'datasets', item:name, project:project}})}});
      const d = await r.json();
      if(d.error) alert(d.error);
    }}
    </script>"""


@app.post("/api/delete_dataset/{ds}")
def api_delete_dataset(ds: str):
    if not safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    p = (DATA_ROOT / ds).resolve()
    if not _within(p, DATA_ROOT) or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    if not (p / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 폴더가 아님"}, status_code=400)
    j = dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    try:
        P.remove_dir(p)
    except OSError as e:
        return JSONResponse({"error": f"지우지 못했습니다 — 이 데이터셋을 보는 화면(영상)을 닫고 다시 하세요 ({e})"}, status_code=400)
    m = load_marks()
    m.pop(ds, None)
    save_marks(m)
    meta = load_dsmeta()
    if meta.pop(ds, None) is not None:
        save_dsmeta(meta)
    assign_to_project("datasets", ds, "")
    return {"ok": True}


# ----------------------------- 데이터셋 내려받기 ------------------------------
# OpenMimic 이 수집한 데이터셋은 이미 LeRobotDataset v3.0 레이아웃입니다
# (meta/info.json 의 codebase_version 이 v3.0). 변환할 게 없으므로 폴더를
# 그대로 tar 로 감싸 스트리밍합니다. mp4 / parquet 는 이미 압축된 포맷이라
# gzip 을 걸면 CPU 만 먹고 크기는 거의 안 줄어듭니다.
_TAR_CHUNK = 1 << 20          # 1 MiB 씩 읽어 흘립니다 (파일 전체를 메모리에 올리지 않음)
_TAR_RECORD = 10240           # tar 표준 레코드 크기


def _tar_files(root: Path, skip=()):
    """root 아래 일반 파일만, 경로 정렬해서 (실제경로, tar 내부경로) 로 돌려줍니다.
    skip: 빼낼 하위 폴더 (root 기준 상대경로, 예: 'openvino/cache')"""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = [d for d in dirnames if (f"{rel_dir}/{d}" if rel_dir != "." else d) not in skip
                       and not P.is_link(Path(dirpath) / d)]      # Windows 정션(checkpoints/last)은 같은 파일이라 뺌
        dirnames.sort()
        for name in sorted(filenames):
            f = Path(dirpath) / name
            if f.is_symlink() or not f.is_file():
                continue
            yield f, f.relative_to(root).as_posix()


def _tar_stream(root: Path, arc_root: str, skip=()):
    """tarfile 객체 대신 블록을 직접 만들어 흘립니다.
    tarfile.addfile 은 파일을 통째로 버퍼에 복사해서, 수 GB 짜리 영상이 들어간
    데이터셋에서는 메모리를 그만큼 먹습니다."""
    total = 0
    for path, rel in _tar_files(root, skip):
        try:
            st = path.stat()
        except OSError:
            continue
        ti = tarfile.TarInfo(f"{arc_root}/{rel}")
        ti.size = st.st_size
        ti.mtime = int(st.st_mtime)
        ti.mode = 0o644
        ti.type = tarfile.REGTYPE
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        # PAX 포맷이면 100 자를 넘는 경로도 tobuf 가 확장 헤더까지 만들어 줍니다.
        head = ti.tobuf(tarfile.PAX_FORMAT)
        total += len(head)
        yield head
        written = 0
        try:
            with path.open("rb") as fh:
                while written < ti.size:
                    b = fh.read(min(_TAR_CHUNK, ti.size - written))
                    if not b:
                        break
                    written += len(b)
                    total += len(b)
                    yield b
        except OSError:
            pass
        if written < ti.size:
            # 스트리밍 도중 파일이 잘렸습니다. 헤더에 적은 크기만큼은 채워야
            # tar 구조가 깨지지 않습니다.
            pad = b"\0" * (ti.size - written)
            total += len(pad)
            yield pad
        pad = -ti.size % 512
        if pad:
            total += pad
            yield b"\0" * pad
    tail = b"\0" * 1024
    total += len(tail)
    yield tail
    pad = -total % _TAR_RECORD
    if pad:
        yield b"\0" * pad


@app.get("/api/download/{ds}")
def api_download_dataset(ds: str):
    if not safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    root = (DATA_ROOT / ds).resolve()
    if not _within(root, DATA_ROOT) or not root.is_dir():
        return JSONResponse({"error": "not found"}, status_code=404)
    info = load_json(root / "meta/info.json", {})
    if not info:
        return JSONResponse({"error": "meta/info.json 이 없습니다 — 데이터셋 폴더가 아님"}, status_code=400)
    # 수집 중인 데이터셋은 tar 를 뜨는 동안 파일이 계속 자라 무결성이 깨집니다.
    rec = dataset_busy(ds)
    if rec and rec.get("kind") in ("record", "delete", "repair", "dsedit"):
        return JSONResponse({"error": f"{rec['id']} 가 이 데이터셋을 쓰는 중 — 끝난 뒤 받으세요"},
                            status_code=409)
    ver = str(info.get("codebase_version", "unknown")).replace("/", "_")
    fname = f"{ds}_{ver}.tar"
    return StreamingResponse(
        _tar_stream(root, ds),
        media_type="application/x-tar",
        headers={"Content-Disposition": f'attachment; filename="{fname}"',
                 "X-Dataset-Version": ver,
                 "Cache-Control": "no-store"})


def _feature_names(info, key):
    f = (info.get("features") or {}).get(key) or {}
    names = f.get("names")
    if isinstance(names, dict):                      # {"motors": [...]} 형식
        names = next(iter(names.values()), [])
    return list(names) if isinstance(names, (list, tuple)) else []


def dataset_review_info(ds):
    root = DATA_ROOT / ds
    info = load_json(root / "meta/info.json", {})
    df = episodes_df(ds)
    fps = float(info.get("fps") or 30)
    eps = []
    for _, r in df.iterrows():
        ep = int(r["episode_index"])
        segs = [{"cam": sg["cam"], "url": f"/videos/{ds}/{sg['path']}", "from": sg["from"], "to": sg["to"]}
                for sg in ep_video_segments(df, ep)]
        length = int(r.get("length", 0) or 0)
        tasks = r.get("tasks", "")
        if hasattr(tasks, "tolist"):
            tasks = tasks.tolist()
        if isinstance(tasks, (list, tuple)):
            tasks = " / ".join(str(t) for t in tasks)
        dur = (segs[0]["to"] - segs[0]["from"]) if segs else (length / fps if fps else 0)
        eps.append({"ep": ep, "length": length, "dur": round(dur, 2), "task": str(tasks or "")})
        eps[-1]["segs"] = segs
    lens = sorted(e["length"] for e in eps if e["length"])
    med = lens[len(lens) // 2] if lens else 0
    for e in eps:                                     # 불량 후보 힌트: 중앙값의 절반도 안 되는 에피소드
        e["short"] = bool(med and e["length"] < med * 0.5)
    state = _feature_names(info, "observation.state")
    return {"name": ds, "fps": fps, "robot_type": info.get("robot_type", ""),
            "version": info.get("codebase_version", ""), "episodes": eps,
            "state_names": state, "action_names": _feature_names(info, "action"),
            "bimanual": any(n.startswith("left_") for n in state),
            "marks": load_marks().get(ds, []), "env": load_dsmeta().get(ds, {}).get("env", ""),
            "project": project_of("datasets", ds)}


@app.get("/api/ds/{ds}/info")
def api_ds_info(ds: str):
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    return dataset_review_info(ds)


@app.get("/api/ds/{ds}/ep/{ep}/data")
def api_ep_data(ds: str, ep: int):
    """관절 그래프·3D 재생용 — observation.state / action 을 에피소드 하나만."""
    if not safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    df = episodes_df(ds)
    row = df[df["episode_index"] == ep] if not df.empty else df
    if row.empty:
        return JSONResponse({"error": "에피소드 없음"}, status_code=404)
    row = row.iloc[0]
    f = (DATA_ROOT / ds / "data" / f"chunk-{int(row['data/chunk_index']):03d}"
         / f"file-{int(row['data/file_index']):03d}.parquet")
    info = load_json(DATA_ROOT / ds / "meta/info.json", {})
    cols = [c for c in ("episode_index", "frame_index", "timestamp", "observation.state", "action")]
    try:
        d = pd.read_parquet(f, columns=cols, filters=[("episode_index", "==", ep)])
    except Exception:
        d = pd.read_parquet(f)
        d = d[d["episode_index"] == ep]
    d = d.sort_values("frame_index")

    def mat(col):
        if col not in d:
            return []
        return [[round(float(x), 2) for x in v] for v in d[col]]
    t = [round(float(x), 4) for x in d["timestamp"]] if "timestamp" in d else []
    t0 = t[0] if t else 0.0
    return {"fps": float(info.get("fps") or 30), "t": [round(x - t0, 4) for x in t],
            "state_names": _feature_names(info, "observation.state"),
            "action_names": _feature_names(info, "action"),
            "state": mat("observation.state"), "action": mat("action")}


@app.post("/api/rename_dataset/{ds}")
async def api_rename_dataset(ds: str, req: Request):
    b = await jbody(req)
    new = bstr(b, "new")
    if not safe_name(ds) or not safe_name(new):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    src, dst = DATA_ROOT / ds, DATA_ROOT / new
    if not (src / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    if dst.exists():
        return JSONResponse({"error": f"이미 있는 이름: {new}"}, status_code=400)
    j = dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    try:
        await asyncio.to_thread(P.move_dir, src, dst)
    except OSError as e:
        return JSONResponse({"error": f"이름을 바꾸지 못했습니다 — 이 데이터셋을 보는 화면(영상)을 닫고 다시 하세요 ({e})"},
                            status_code=400)
    m = load_marks()
    if ds in m:
        m[new] = m.pop(ds)
        save_marks(m)
    meta = load_dsmeta()
    if ds in meta:
        meta[new] = meta.pop(ds)
        save_dsmeta(meta)
    rename_in_projects("datasets", ds, new)
    return {"ok": True, "name": new}


@app.get("/ds/{ds}", response_class=HTMLResponse)
def dataset_page(ds: str):
    if not safe_name(ds):
        return HTMLResponse(f"{CSS}{nav_html('ds')}<div class=wrap>잘못된 데이터셋 이름</div>", 400)
    if not (DATA_ROOT / ds / "meta/info.json").exists():
        return HTMLResponse(f"{CSS}{nav_html('ds')}<div class=wrap>데이터셋 없음: {esc(ds)}</div>", 404)
    views = {sd: (a.get("view") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}) for sd, a in ARM_CFGS.items()}
    # 3D 는 데이터셋을 찍은 기종으로 (지금 기종과 다를 수 있음)
    rt = load_json(DATA_ROOT / ds / "meta/info.json", {}).get("robot_type", "")
    k = next((v for v in ROBOT_KINDS.values() if rt in v["types"]["single"] | v["types"]["bi"]), kind())
    k3 = kind3d(k)
    return (CSS + nav_html("ds")
            + f"<script>const DS={js(ds)}, URDF_OK={js((URDF_DIR / k3['urdf'][len('/urdf/'):]).exists())}, "
              f"VIEWS_CFG={js(views)}, K3={js(k3)};</script>"
            + REVIEW_HTML)


@app.get("/ds/{ds}/ep/{ep}")
def episode_page(ds: str, ep: int):
    """예전 링크 호환 — 리뷰 화면의 해당 에피소드로 보냅니다."""
    if not safe_name(ds):
        return HTMLResponse("잘못된 데이터셋 이름", 400)
    return RedirectResponse(f"/ds/{ds}?ep={int(ep)}")


@app.post("/api/mark/{ds}/{ep}")
def api_mark(ds: str, ep: int):
    if not safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    with META_LOCK:
        m = load_marks()
        lst = set(m.get(ds, []))
        lst.symmetric_difference_update({ep})
        m[ds] = sorted(lst)
        save_marks(m)
    return {"ok": True, "marks": m[ds]}


@app.post("/api/delete/{ds}")
def api_delete(ds: str):
    if not safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    marks = load_marks().get(ds, [])
    if not marks:
        return JSONResponse({"error": "no marks"}, status_code=400)
    root = DATA_ROOT / ds
    if not root.exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    j = dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    # lerobot 은 원본을 <ds>_old 로 옮긴 '뒤에' 번호를 검사합니다 — 잘못된 번호나 전부 지우기면 작업이 실패하고
    # 데이터셋이 목록에서 사라진 채 _old 에만 남으므로 여기서 먼저 막습니다
    total = load_json(root / "meta/info.json", {}).get("total_episodes")
    if not isinstance(total, int) or total <= 0:
        return JSONResponse({"error": "에피소드 수를 읽지 못했습니다 (meta/info.json) — 데이터셋 탭에서 복구부터 하세요"},
                            status_code=400)
    bad = [e for e in marks if not isinstance(e, int) or not 0 <= e < total]
    if bad:
        return JSONResponse({"error": f"없는 에피소드 번호가 표시돼 있습니다: {bad} — 표시를 풀고 다시 고르세요"}, status_code=400)
    if len(set(marks)) >= total:
        return JSONResponse({"error": "모든 에피소드를 지울 수는 없습니다 — 데이터셋 자체를 지우려면 데이터셋 삭제를 쓰세요"},
                            status_code=400)
    # --new_root 를 같은 폴더로 줘야 '제자리 편집' 이 됩니다. 안 주면 HF_HOME 설정에 따라
    # ~/.cache 쪽에 결과가 생기고 원본은 그대로 남습니다. 제자리 편집이면 lerobot 이 원본을
    # <ds>_old 로 옮겨 백업합니다 (이미 있으면 lerobot 이 지우고 새로 만듦).
    old = DATA_ROOT / f"{ds}_old"
    # lerobot 은 <이름>_old 가 있으면 말없이 지우고 새 백업을 만듭니다. OpenMimic 이 만든 이 데이터셋의 백업이면 괜찮지만,
    # 가져오기·허브로 받은 같은 이름의 다른 데이터셋이면 사라지므로, 백업 표시가 없으면 막습니다.
    if old.exists() and load_dsmeta().get(f"{ds}_old", {}).get("backup_of") != ds:
        return JSONResponse({"error": f"{ds}_old 라는 데이터셋이 따로 있습니다 — lerobot 이 백업하면서 지워버리므로 "
                                      f"먼저 이름을 바꾸세요"}, status_code=400)
    argv = ["lerobot-edit-dataset",
            "--repo_id", f"local/{ds}",
            "--root", str(root),
            "--new_root", str(root),
            "--operation.type", "delete_episodes",
            "--operation.episode_indices", str(sorted(marks))]
    try:
        jid = start_job("delete", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    meta = load_dsmeta()          # 이 데이터셋의 백업이라는 표시 — 다음 삭제 때 lerobot 이 덮어써도 되는 폴더인지 가립니다
    meta[f"{ds}_old"] = {"backup_of": ds, "env": meta.get(ds, {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M")}
    save_dsmeta(meta)
    # 표시는 바로 지웁니다 — 삭제가 끝나면 에피소드 번호가 당겨져 남은 표시가 엉뚱한 에피소드를 가리킵니다
    m = load_marks()
    m[ds] = []
    save_marks(m)
    return {"ok": True, "job": jid}


# ----------------------------- 데이터셋 편집: 태스크 설명 · 합치기 -----------------
def _old_backup_ok(ds):
    """<ds>_old 를 새 백업으로 바꿔도 되는지 — OpenMimic 이 만든 이 데이터셋의 백업이거나 없을 때만 (삭제와 같은 규칙)."""
    old = DATA_ROOT / f"{ds}_old"
    return not old.exists() or load_dsmeta().get(f"{ds}_old", {}).get("backup_of") == ds


def _backup_old(ds):
    """lerobot modify_tasks 는 제자리에서 고치고 백업을 남기지 않습니다 — 먼저 <ds>_old 로 백업합니다.
    고쳐지는 meta/·data/ 는 복사하고, 읽기만 하는 영상(videos/)은 하드링크로 (수 GB 를 다시 쓰지 않게, 안 되면 복사)."""
    src, old = DATA_ROOT / ds, DATA_ROOT / f"{ds}_old"
    tmp = DATA_ROOT / f".{ds}_old.tmp"
    for d in (tmp,):
        if d.exists():
            P.remove_dir(d)

    def link_or_copy(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)

    for sub in sorted(src.iterdir()):
        dst = tmp / sub.name
        if sub.is_dir():
            shutil.copytree(sub, dst, copy_function=link_or_copy if sub.name == "videos" else shutil.copy2)
        else:
            tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sub, dst)
    if old.exists():
        P.remove_dir(old)
    os.replace(tmp, old)
    meta = load_dsmeta()
    meta[f"{ds}_old"] = {"backup_of": ds, "env": meta.get(ds, {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M")}
    save_dsmeta(meta)


def _ds_edit_check(ds):
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return "데이터셋 없음"
    j = dataset_busy(ds)
    if j:
        return f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"
    if load_json(DATA_ROOT / ds / "meta/info.json", {}).get("codebase_version") != "v3.0":
        return "v3.0 데이터셋만 편집할 수 있습니다"
    if dataset_unfinalized(ds):
        return "마무리 안 된 데이터셋입니다 — 데이터셋 탭에서 복구부터 하세요"
    return ""


@app.post("/api/dataset/tasks/{ds}")
async def api_dataset_tasks(ds: str, req: Request):
    """태스크 설명 바꾸기 — episodes 를 주면 그 에피소드만, 없으면 전체. 원본은 <ds>_old 로 백업."""
    b = await jbody(req)
    err = _ds_edit_check(ds)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    task = bstr(b, "task").strip()
    if not task or len(task) > 500 or "\n" in task or "\r" in task:
        return JSONResponse({"error": "태스크 설명은 한 줄, 500자 이하"}, status_code=400)
    total = int(load_json(DATA_ROOT / ds / "meta/info.json", {}).get("total_episodes") or 0)
    eps = b.get("episodes")
    if eps is not None:
        if (not isinstance(eps, list) or not eps
                or any(not isinstance(e, int) or isinstance(e, bool) or not 0 <= e < total for e in eps)):
            return JSONResponse({"error": f"에피소드 번호가 잘못됐습니다 (0~{total - 1})"}, status_code=400)
    if not _old_backup_ok(ds):
        return JSONResponse({"error": f"{ds}_old 라는 데이터셋이 따로 있습니다 — 백업이 그 폴더를 덮어쓰므로 먼저 이름을 바꾸세요"},
                            status_code=400)
    try:
        await asyncio.to_thread(_backup_old, ds)
    except OSError as e:
        return JSONResponse({"error": f"백업 실패 — 바꾸지 않았습니다: {e}"}, status_code=500)
    # draccus 는 값을 YAML 로 읽습니다 — JSON(ASCII 이스케이프)은 YAML 이라 따옴표·쉼표·한글이 그대로 들어갑니다
    op = ([f"--operation.episode_tasks={json.dumps({str(e): task for e in sorted(set(eps))})}"] if eps is not None
          else [f"--operation.new_task={cli_str(task)}"])
    argv = ["lerobot-edit-dataset", f"--repo_id=local/{ds}", f"--root={DATA_ROOT / ds}",
            "--operation.type=modify_tasks"] + op
    try:
        jid = start_job("dsedit", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "backup": f"{ds}_old"}


def _merge_sig(info):
    """합칠 수 있는지 가르는 값 — lerobot validate_all_metadata 와 같은 기준(fps · robot_type · 특징의 dtype/shape/names)."""
    feats = info.get("features") or {}
    return (info.get("fps"), info.get("robot_type"),
            {k: (f.get("dtype"), list(f.get("shape") or []), f.get("names")) for k, f in feats.items() if isinstance(f, dict)})


@app.get("/api/dataset/merge_candidates/{ds}")
def api_merge_candidates(ds: str):
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    me = _merge_sig(load_json(DATA_ROOT / ds / "meta/info.json", {}))
    out = []
    for d in list_datasets():
        if d["name"] == ds or d["version"] != "v3.0":
            continue
        ok = _merge_sig(load_json(DATA_ROOT / d["name"] / "meta/info.json", {})) == me
        out.append({"name": d["name"], "episodes": d["episodes"], "ok": ok,
                    "why": "" if ok else "fps·기종·카메라·관절 구성이 다름"})
    return {"candidates": out}


@app.post("/api/dataset/merge")
async def api_dataset_merge(req: Request):
    """여러 데이터셋을 새 데이터셋 하나로 — 원본은 그대로 둡니다."""
    b = await jbody(req)
    srcs, name = b.get("sources"), bstr(b, "name").strip()
    if not isinstance(srcs, list) or len(srcs) < 2 or len(set(srcs)) != len(srcs):
        return JSONResponse({"error": "합칠 데이터셋을 2개 이상 고르세요"}, status_code=400)
    for d in srcs:
        err = _ds_edit_check(d) if isinstance(d, str) else "잘못된 이름"
        if err:
            return JSONResponse({"error": f"{d}: {err}"}, status_code=400)
    sigs = [_merge_sig(load_json(DATA_ROOT / d / "meta/info.json", {})) for d in srcs]
    bad = [d for d, sg in zip(srcs, sigs) if sg != sigs[0]]
    if bad:
        return JSONResponse({"error": f"{srcs[0]} 과 fps·기종·카메라·관절 구성이 다릅니다: {', '.join(bad)}"}, status_code=400)
    if not safe_name(name) or name.endswith("_old"):
        return JSONResponse({"error": "새 데이터셋 이름은 영문/숫자/._- 만 (_old 로 끝나지 않게)"}, status_code=400)
    if (DATA_ROOT / name).exists():
        return JSONResponse({"error": f"이미 있는 이름: {name}"}, status_code=400)
    argv = ["lerobot-edit-dataset", f"--new_repo_id=local/{name}", f"--new_root={DATA_ROOT / name}",
            "--operation.type=merge",
            f"--operation.repo_ids={json.dumps([f'local/{d}' for d in srcs])}",
            f"--operation.roots={json.dumps([str(DATA_ROOT / d) for d in srcs])}"]
    try:
        jid = start_job("dsedit", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    meta = load_dsmeta()
    meta[name] = {"env": meta.get(srcs[0], {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M"),
                  "merged_from": srcs}
    save_dsmeta(meta)
    pname, _ = active_project()
    if pname:
        assign_to_project("datasets", name, pname)
    return {"ok": True, "job": jid, "name": name}


# ----------------------------- 페이지: 수집 (Collect) ------------------------
@app.get("/collect", response_class=HTMLResponse)
def collect_page(resume: str = ""):
    rec = next((j for j in jobs_index() if j["kind"] == "record" and j["alive"]), None)
    if rec:
        return (CSS + nav_html("co") + f"<script>const JID={js(rec['id'])};</script>" + COLLECT_RUN_HTML)
    busy = exclusive_busy()
    busywarn = busy_warn_html(busy, "수집을 시작할") + setup_needed_html()
    pname, pr = active_project()
    mine = set(pr["datasets"]) if pr else set()
    dsets = sorted(list_datasets(), key=lambda d: (d["name"] not in mine, d["name"]))
    resume_opts = "".join(
        f'<option value="{esc(d["name"])}" {"" if robot_type_ok(d["robot_type"]) else "disabled"}>'
        f'{esc(d["name"])} ({esc(d["episodes"])}ep{"" if robot_type_ok(d["robot_type"]) else " · " + esc(d["robot_type"]) + " — 모드 불일치"})'
        f'{" · 다른 프로젝트/미분류" if pname and d["name"] not in mine else ""}</option>'
        for d in dsets)
    task0 = (pr["task"] if pr and pr["task"] else CFG["default_task"])
    name_hint = f"{pname}_v{len(mine) + 1}" if pname else "pick_place_v2"
    if pname:
        projline = (f'<p class=muted>프로젝트 <b class=mono>{esc(pname)}</b>'
                    f' — 새 데이터셋은 이 프로젝트에 자동으로 들어갑니다.</p>')
        if pr["env"] and pr["env"] != env_name():
            projline += (f'<p class="badge b-warn">이 프로젝트의 환경은 {esc(pr["env"])} 인데 지금은 {esc(env_name())} 입니다 — '
                         f'<a href="/projects">프로젝트</a>에서 다시 열면 그 환경으로 바뀝니다.</p>')
    else:
        projline = ('<p class=muted>프로젝트 없이 수집합니다 — '
                    '<a href="/projects">프로젝트</a>를 열면 태스크 설명과 이름이 채워지고 데이터셋이 묶입니다.</p>')
    return WEB.render(
        "collect.html",
        CSS=CSS,
        nav_html=nav_html('co'),
        kind_label=esc(kind()["label"]),
        robot_line="양팔 " + kind()["cli"]["bi_follower"] if BIMANUAL else "한팔 " + kind()["cli"]["follower"],
        busywarn=busywarn,
        projline=projline,
        name_hint=esc(name_hint),
        name_value=esc(name_hint) if pname else '',
        resume_opts=resume_opts,
        task0=esc(task0),
        start_disabled='' if ports_configured() and not busy else 'disabled',
        stream_checked='checked' if CFG.get("streaming_encoding", P.STREAMING_ENCODING_DEFAULT) else '',
        cam_list=esc(", ".join(CAM_SPECS)) or '없음 — <a href="/setup#cameras">로봇 › 포트·카메라</a>에서 등록',
        resume=js(resume if safe_name(resume) else ""))


def _preflight_ports():
    """설정된 팔로워/리더 포트를 실제로 열어 모터 응답을 확인합니다.
    블로킹이므로 호출 쪽에서 스레드로 돌릴 것."""
    bad = []
    for side, arm in ARM_CFGS.items():
        for role in ("follower", "leader"):
            port = arm.get(f"{role}_port") or ""
            tag = f"{side}/{role}" if BIMANUAL else role
            if not port_present(port):
                bad.append(f"{tag}: {port or '(미지정)'} 가 없습니다 — USB 를 다시 꽂고 로봇 › 포트·카메라에서 재지정")
                continue
            try:
                ids = probe_port(port).get("ids") or []
            except Exception as e:
                bad.append(f"{tag}: {port} 를 열 수 없습니다 ({type(e).__name__}: {e}) — "
                           f"{P.TEXT['port_open_fail']}")
                continue
            if not ids:
                bad.append(f"{tag}: {port} 에서 모터 응답이 없습니다 — 전원과 케이블을 확인하세요")
    return bad


POWER_MEM = openmimic_health.PowerMemory(PROJ / "openmimic_power.json")


def _power_judge(role, arm_cfg, p):
    """(수준, 문장 목록) — 지난번 전압 기억과 비교하고, 막지 않았으면 이번 값을 기억합니다."""
    key = f"{role}:{arm_cfg.get(f'{role}_id', '')}"
    level, msgs = openmimic_health.judge_power(robot_key(), role, p, POWER_MEM.get(key))
    if level != "block" and p.get("median"):
        try:
            POWER_MEM.put(key, p["median"])
        except OSError:
            pass
    return level, msgs


def power_preflight(roles=("follower", "leader")):
    """시작 전 전원 점검 — (막을 이유 목록, 경고 목록). 포트를 잠깐 열어 서보 전압만 읽습니다 (아무것도 쓰지 않음).
    블로킹이므로 호출 쪽에서 스레드로 돌릴 것."""
    bad, warns = [], []
    for side, arm in ARM_CFGS.items():
        for role in roles:
            port = arm.get(f"{role}_port") or ""
            if not port or not port_present(port):
                continue                       # 없는 포트는 _preflight_ports 가 따로 막습니다
            tag = f"{side}/{role}" if BIMANUAL else role
            try:
                if robot_key() == "omx":
                    import tools_dxlcheck as M
                    io = M.BusIO(port, role)
                else:
                    import tools_armcheck as M
                    io = M.BusIO(port)
                try:
                    p = openmimic_health.read_board_power(io.bus)
                finally:
                    io.close()
            except Exception as e:      # noqa: BLE001 — 전압 읽기 실패로 막지는 않습니다 (모터 응답은 따로 점검)
                warns.append(f"{tag}: 전압을 읽지 못했습니다 ({type(e).__name__}) — 어댑터를 눈으로 확인하세요")
                continue
            level, msgs = _power_judge(role, arm, p)
            (bad if level == "block" else warns).extend(f"{tag}: {m}" for m in msgs)
    return bad, warns


@app.post("/api/record")
async def api_record(req: Request):
    busy = exclusive_busy()   # control 포함 — 제어 탭이 팔을 잡고 있으면 차단
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await jbody(req)
    task = (b.get("task") or CFG["default_task"]).strip()
    neps = _clamp_int(b.get("num_episodes"), 50, 1, 100000)
    ept = _clamp_int(b.get("episode_time_s"), 30, 1, 3600)
    rst = _clamp_int(b.get("reset_time_s"), 0, 0, 600)
    try:
        _need_ports("follower")
        _need_ports("leader")
        if BIMANUAL:
            bimanual_base_id("follower")
            bimanual_base_id("leader")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/{role}" for side, roles in calib_status().items()
               for role, c in roles.items() if not c["ok"]]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    if not CAM_SPECS:
        return JSONResponse({"error": "카메라가 등록되지 않았습니다 — 로봇 › 포트·카메라에서 추가하세요"}, status_code=400)
    # 워커를 띄우기 전에 포트를 먼저 열어 봅니다. 여기서 안 걸러내면 워커가
    # connect 단계에서 막히고, 화면에는 "준비 중…" 만 남습니다.
    # probe_port 는 시리얼을 실제로 여는 블로킹 호출이라 반드시 스레드로 —
    # async 핸들러에서 그냥 부르면 이벤트 루프가 멈춰 웹 전체가 먹통이 됩니다.
    bad = await asyncio.to_thread(_preflight_ports)
    if bad:
        return JSONResponse({"error": "포트 점검 실패\n\n" + "\n".join(bad)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(power_preflight)
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = exclusive_busy()      # 점검하는 몇 초 사이에 Control 등이 포트를 잡았을 수 있습니다
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    if b.get("mode") == "resume":
        ds = bstr(b, "resume_ds")
        if not safe_name(ds):
            return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
        root = DATA_ROOT / ds
        if not (root / "meta/info.json").exists():
            return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
        rt = load_json(root / "meta/info.json", {}).get("robot_type", "")
        if not robot_type_ok(rt):
            return JSONResponse({"error": f"데이터셋은 {rt} 로 수집됨 — 현재 모드({robot_name()})와 다릅니다"},
                                status_code=400)
        j = dataset_busy(ds)
        if j:
            return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
        resume, name = True, ds
    else:
        name = bstr(b, "name")
        if not safe_name(name):
            return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
        if (DATA_ROOT / name).exists():
            return JSONResponse({"error": f"이미 있는 데이터셋: {name} — 다른 이름을 쓰거나 '기존에 이어서' 선택"},
                                status_code=400)
        resume = False
    spec = {"robot": robot_key(), "mode": CFG["mode"], "arms": json.loads(json.dumps(CFG["arms"])),
            "cameras": json.loads(json.dumps(CFG["cameras"])), "fps": int(CFG["fps"]),
            "task": task, "num_episodes": neps, "episode_time_s": ept, "reset_time_s": rst,
            "repo_id": f"local/{name}", "root": str(DATA_ROOT / name), "resume": resume,
            "streaming_encoding": bool(b.get("streaming_encoding", CFG.get("streaming_encoding", P.STREAMING_ENCODING_DEFAULT))),
            "max_relative_target": mrt_value(CFG.get("max_relative_target"))}
    try:
        jid = start_job("record", [sys.executable, str(Path(__file__).resolve()), "--worker", "record", "{jid}"],
                        spec=spec)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    if not resume:
        meta = load_dsmeta()
        meta[name] = {"env": env_name(), "created": time.strftime("%Y-%m-%d %H:%M")}
        save_dsmeta(meta)
        pname, _ = active_project()
        if pname:
            assign_to_project("datasets", name, pname)
    return {"ok": True, "job": jid, "warn": pwarn}


@app.get("/api/record_status/{jid}")
def api_record_status(jid: str):
    if not safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    return JSONResponse({"status": record_status(jid), "tail": log_tail(jid),
                         "alive": job_alive(j)})


@app.post("/api/sendkey/{jid}/{key}")
def api_sendkey(jid: str, key: str):
    if key not in ("s", "n", "r", "q", "p"):
        return JSONResponse({"error": "허용되지 않은 키"}, status_code=400)
    ok = send_cmd(jid, key)
    return {"ok": ok} if ok else JSONResponse({"error": "키 전달 실패"}, status_code=400)


@app.get("/api/joblog/{jid}")
def api_joblog(jid: str):
    if not safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    return JSONResponse({"tail": log_tail(jid), "alive": job_alive(j)})


# ----------------------------- OpenVINO (Intel NPU · GPU · CPU) --------------
# 변환·검증·롤아웃 본체는 openmimic_ov.py 입니다. 여기는 화면과 API 만 둡니다.
OV_PY = Path(__file__).resolve().parent / "openmimic_ov.py"
OV_DEVICES = ("NPU", "GPU", "CPU")
_OV_DEV = {"t": 0.0, "v": None}


def ov_devices(refresh=False):
    """{"ok", "devices": [{id, name}], "error"} — openvino 는 별도 프로세스에서 조회합니다
    (OpenMimic 프로세스가 NPU 를 붙잡고 있지 않게). 2분 캐시."""
    now = time.monotonic()
    if not refresh and _OV_DEV["v"] is not None and now - _OV_DEV["t"] < 120:
        return _OV_DEV["v"]
    try:
        r = subprocess.run([sys.executable, str(OV_PY), "devices"], capture_output=True, text=True, timeout=60)
        v = json.loads((r.stdout.strip().splitlines() or ["{}"])[-1])
        if "ok" not in v:
            v = {"ok": False, "error": (r.stderr.strip().splitlines() or ["조회 실패"])[-1][:200]}
    except Exception as e:       # noqa: BLE001 — 화면은 떠야 합니다
        v = {"ok": False, "error": f"조회 실패: {type(e).__name__}"}
    _OV_DEV.update(t=now, v=v)
    return v


def ov_families():
    """{"NPU": "Intel(R) AI Boost", ...} — 장치 계열별 이름"""
    d = ov_devices()
    out = {}
    for x in d.get("devices", []) if d.get("ok") else []:
        out.setdefault(x["id"].split(".")[0], x["name"])
    return out


def ov_ckpt_ok(rel):
    """요청의 체크포인트 상대경로 → 절대경로 (검증 실패 시 None)"""
    ck = (OUT_ROOT / (rel or "")).resolve()
    if not rel or not _within(ck, OUT_ROOT) or not (ck / "config.json").is_file():
        return None
    return ck


LANG_POLICIES = {"smolvla", "pi0", "pi0_fast", "pi05", "groot", "multi_task_dit"}
# 입력 영상을 정책이 스스로 resize 하는 종류 — 카메라 해상도가 학습 때와 달라도 됩니다
RESIZING_POLICIES = {"smolvla", "pi0", "pi0_fast", "pi05", "groot", "multi_task_dit"}
GPU_POLICIES = {"pi0", "pi0_fast", "pi05", "groot"}


def rollout_rename_map(rel):
    """롤아웃용 카메라 이름 매핑 {내 카메라 키: 정책 카메라 키} 와 설명.
    1) 학습 때 --rename_map 을 썼으면 train_config.json 의 것을 그대로 씁니다.
    2) 정책 카메라 이름이 셋업에 없고 개수가 충분하면(허브에서 받은 모델 등) 전경 → 손목 순으로 연결합니다."""
    ck = OUT_ROOT / rel
    cfg = load_json(ck / "config.json", {})
    pre = "observation.images."
    mine = [pre + c for c in CAM_SPECS]
    tc = load_json(ck / "train_config.json", {})
    rmap = {k: v for k, v in (tc.get("rename_map") or {}).items() if k.startswith(pre) and k in mine}
    if rmap:
        return rmap, ""
    want = [k for k in (cfg.get("image_keys") or []) if k.startswith(pre)] or \
        [k for k, f in (cfg.get("input_features") or {}).items() if k.startswith(pre) and (f or {}).get("type") == "VISUAL"]
    if not want or not mine or all(k in mine for k in want) or len(mine) < len(want):
        return {}, ""
    # 이름이 같은 카메라는 그대로 두고, 남은 것끼리 양쪽 모두 전경 → 손목 순으로 맞춥니다
    # (한쪽만 정렬하면 [wrist, front] 정책에 [top, wrist] 셋업이 top→wrist, wrist→front 로 뒤바뀝니다)
    rest = [k for k in want if k not in mine]
    spare = [k for k in mine if k not in want]
    if len(spare) < len(rest):
        return {}, ""
    rmap = dict(zip(cam_order(spare), cam_order(rest)))
    note = "카메라 연결: " + ", ".join(f"{a[len(pre):]} → {b[len(pre):]}" for a, b in rmap.items())
    return rmap, note


def policy_needs_task(rel):
    return load_json(OUT_ROOT / rel / "config.json", {}).get("type") in LANG_POLICIES


def policy_fit(rel):
    """체크포인트가 기대하는 입력(카메라 이름·해상도, 관절 수)과 지금 셋업을 대조 — 팔이 움직이기 전에.
    (errors, warnings). 가져온 모델처럼 학습 데이터셋 정보가 없어도 config.json 만으로 판단합니다."""
    cfg = load_json(OUT_ROOT / rel / "config.json", {})
    ptype = cfg.get("type")
    feats = cfg.get("input_features") or {}
    errs, warns = [], []
    pre = "observation.images."
    rmap, note = rollout_rename_map(rel)
    inv = {v: k[len(pre):] for k, v in rmap.items()}          # 정책 카메라 키 → 내 카메라 이름
    if note:
        warns.append(note)
    # SmolVLA 는 smolvla_base 의 입력 칸(camera1~3, 관절 6개)을 그대로 물려받습니다. 비어 있는 카메라 칸은 건너뛰고
    # 관절 값은 max_state_dim 까지 0 으로 채워 쓰므로, 카메라가 하나라도 연결되면 나머지 칸이 비어도 실행됩니다.
    # 관절 수는 데이터셋에서 정해지는 동작(action) 크기로 대조합니다.
    pads = isinstance(cfg.get("max_state_dim"), int)
    mapped = sum(1 for k in feats if k.startswith(pre) and inv.get(k, k[len(pre):]) in CAM_SPECS)
    want = len(CTL_JOINTS) * len(SIDES)
    for key, f in feats.items():
        shape = list(f.get("shape") or [])
        if key.startswith(pre):
            cam = inv.get(key, key[len(pre):])
            spec = CAM_SPECS.get(cam)
            if spec is None and pads and mapped:
                warns.append(f"정책의 카메라 칸 '{cam}' 는 비워 두고 실행합니다 (학습 때도 비어 있던 칸이면 문제없습니다)")
            elif spec is None:
                errs.append(f"정책이 카메라 '{cam}' 를 씁니다 — 지금 셋업에 없습니다 (있는 것: {', '.join(CAM_SPECS) or '없음'})")
            elif ptype not in RESIZING_POLICIES and len(shape) == 3 and list(cam_out_wh(spec))[::-1] != shape[1:]:
                w, h = cam_out_wh(spec)
                warns.append(f"카메라 '{cam}' 해상도 {w}x{h}{' (회전 뒤)' if cam_rotation(spec) else ''} ≠ 학습 {shape[2]}x{shape[1]}")
        elif key == "observation.state" and shape and not pads:
            if shape[0] != want:
                errs.append(f"정책의 관절 수 {shape[0]}개 ≠ 지금 구성 {want}개 ({'양팔' if BIMANUAL else '한팔'}) — "
                            "한팔/양팔 또는 기종이 학습 때와 다릅니다")
    act = list(((cfg.get("output_features") or {}).get("action") or {}).get("shape") or [])
    if pads and act and act[0] != want:
        errs.append(f"정책의 관절 수 {act[0]}개 ≠ 지금 구성 {want}개 ({'양팔' if BIMANUAL else '한팔'}) — "
                    "한팔/양팔 또는 기종이 학습 때와 다릅니다")
    if pads and want > cfg["max_state_dim"]:
        errs.append(f"관절 수가 이 정책의 최대치를 넘습니다 ({want} > {cfg['max_state_dim']})")
    if ptype in GPU_POLICIES and not local_cuda().get("ok"):
        warns.append(f"{ptype} 은 CUDA GPU 용입니다 — 이 기기에서 GPU 를 찾지 못해 매우 느리거나 메모리가 부족할 수 있습니다")
    if ptype == "diffusion" and (cfg.get("num_inference_steps") or cfg.get("num_train_timesteps") or 100) > 20 \
            and not (local_cuda().get("ok") or local_cuda().get("xpu")):
        warns.append(f"Diffusion 디노이징 {cfg.get('num_inference_steps') or cfg.get('num_train_timesteps') or 100}회 — GPU 없이 CPU 로는 "
                     "동작 묶음 하나에 수 초~수십 초 걸립니다. 학습 때 '빠른 추론 (DDIM 10회)' 를 켜세요")
    return errs, warns


# 롤아웃 실패 로그 → 사람이 읽을 원인 (위에서부터 처음 맞는 것)
FAILURE_HINTS = [
    (r"Overload|overload", "모터 과부하 — 팔이 막혔거나 너무 무거운 걸 들었습니다. 전원을 껐다 켜고 제어에서 토크를 끈 뒤 확인하세요."),
    (r"motor check failed|Missing motor|missing motors|There is no status packet",
     "모터가 응답하지 않습니다 — 케이블·전원·모터 ID 를 확인하세요 (로봇 › 포트·카메라 → 팔 불량 점검)."),
    (P.TEXT["perm_regex"], P.TEXT["perm_hint"]),
    (r"could not open port|No such file or directory: '/dev|Failed to open port|SerialException",
     "시리얼 포트를 열지 못했습니다 — 포트 경로(로봇 › 포트·카메라), USB 연결, 다른 프로그램(제어 탭 등)이 잡고 있는지 확인하세요."),
    (r"failed to set (capture_(width|height)|fps)", "카메라가 그 해상도/fps 를 지원하지 않습니다 — 로봇 › 포트·카메라에서 카메라 설정을 바꾸세요."),
    (r"failed to set fourcc", "카메라가 그 형식(MJPG 등)을 지원하지 않습니다 — 로봇 › 포트·카메라에서 그 카메라의 형식을 '자동' 으로 바꾸세요."),
    (r"OpenCVCamera.*(read failed|Timed out|timeout|not connected)|frames? too old|Failed to capture",
     "카메라 프레임을 못 받았습니다 — 카메라 연결, USB 대역폭(허브에 여러 대), 다른 프로그램 점유를 확인하세요."),
    (r"Mismatch between calibration|EOFError", "캘리브레이션 파일과 모터 값이 다릅니다 — 캘리브레이션 탭에서 다시 캘리브레이션하세요."),
    (r"CUDA out of memory|OutOfMemoryError", "GPU 메모리 부족 — 학습 등 다른 GPU 작업을 멈추세요."),
    (r"shape .* ≠ 변환 시", "카메라 해상도·관절 수가 OpenVINO 변환 때와 다릅니다 — 맞추거나 다시 변환하세요."),
    (r"ConnectionError|Connection refused|Tunnel connection failed|URLError",
     "네트워크 접속이 필요했지만 실패했습니다 (모델 구성요소 다운로드 등)."),
]


def failure_hint(text):
    for rx, hint in FAILURE_HINTS:
        if re.search(rx, text or ""):
            return hint
    return ""


def ov_shape_problem(rel):
    """변환 때 고정한 카메라 입력과 지금 셋업의 카메라(이름·해상도)가 맞는지 — 팔이 움직이기 전에 거릅니다.
    NPU 는 정적 shape 라 해상도가 다르면 첫 추론에서 멈춥니다."""
    meta = openmimic_ov.load_meta(OUT_ROOT / rel) or {}
    pre = "observation.images."
    have = {pre + n: [1, 3, *cam_out_wh(s)[::-1]] for n, s in CAM_SPECS.items()}
    for i in meta.get("inputs", []):
        if not i["name"].startswith(pre):
            continue
        cam = i["name"][len(pre):]
        if i["name"] not in have:
            return f"카메라 '{cam}' 가 지금 셋업에 없습니다 (학습 데이터에는 있던 카메라)"
        if have[i["name"]] != i["shape"]:
            h, w = have[i["name"]][2:]
            return (f"카메라 '{cam}' 해상도 {w}x{h} ≠ 학습 {i['shape'][3]}x{i['shape'][2]} — "
                    "셋업에서 해상도를 맞추거나 다시 변환하세요")
    return None


def ov_label(rel):
    st = openmimic_ov.status(OUT_ROOT / rel)
    return {"ok": " · OV✓", "stale": " · OV(다시 변환 필요)"}.get(st["state"], "")


def ov_last_job(rel):
    j = next((j for j in jobs_index() if j["kind"] == "ovconvert" and (j.get("spec") or {}).get("ckpt") == rel), None)
    return {"id": j["id"], "alive": j["alive"], "tail": log_tail(j["id"])} if j else None


@app.get("/api/ov/status")
def api_ov_status(ckpt: str = "", refresh: int = 0):
    ck = ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    st = openmimic_ov.status(ck)
    return {"status": st, "devices": ov_devices(bool(refresh)), "job": ov_last_job(ckpt),
            "fps": CFG["fps"], "shape_problem": ov_shape_problem(ckpt) if st["state"] != "none" else None}


@app.post("/api/ov/convert")
async def api_ov_convert(req: Request):
    b = await jbody(req)
    rel = b.get("ckpt", "")
    ck = ov_ckpt_ok(rel)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음 — 목록에서 고르세요"}, status_code=400)
    ptype = load_json(ck / "config.json", {}).get("type")
    if ptype not in ("act", "act2"):
        return JSONResponse({"error": f"OpenVINO 변환은 ACT·ACT2 만 지원합니다 (이 체크포인트: {ptype})"}, status_code=400)
    d = await asyncio.to_thread(ov_devices, True)      # 장치 목록은 별도 파이썬을 띄워 수 초 — 이벤트 루프(제어 탭 E-STOP)를 막지 않게
    if not d.get("ok"):
        return JSONResponse({"error": f"OpenVINO 를 쓸 수 없습니다 ({d.get('error')}) — Intel 기기에서 "
                                      f"{P.TEXT['ov_install']}pip install openvino nncf"}, status_code=400)
    # 추론 중엔 NPU·CPU 를 같이 써서 지연 측정이 틀어지고, 같은 IR 을 덮어쓰게 됩니다
    busy = busy_with(("rollout", "ovconvert"))
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 변환하세요"}, status_code=400)
    argv = [sys.executable, str(OV_PY), "convert", f"--ckpt={ck}", f"--fps={CFG['fps']}"]
    if b.get("int8"):
        argv.append("--int8")
    try:
        jid = start_job("ovconvert", argv, spec={"ckpt": rel})
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


# 두 화면(Training·Rollout)이 같이 쓰는 결과 표
OV_JS = WEB.render("ov.js")


# ----------------------------- 페이지: 학습 ----------------------------------
# 학습 가능한 정책. lerobot e40b58a 의 정책을 그대로 씁니다 (롤아웃도 lerobot-rollout 이 정책 종류를 알아서 처리).
# OpenVINO 변환·NPU 추론은 ACT·ACT2 만 지원합니다. 정책별로 데이터셋에 맞춰 붙는 인자는 policy_train_args() 에서 만듭니다.
#   steps : 화면 기본 step 수   opts : 화면에 보이는 선택지
TRAIN_POLICIES = {
    "act": {"label": "ACT", "args": ["--policy.type=act"], "needs": [], "extra": "", "steps": 80000,
            "opts": ["nobb"],
            "hint": "ACT — 기본. 데모 50개 안팎으로도 잘 배우고 가볍습니다. OpenVINO(NPU) 변환 가능."},
    "act2": {"label": "ACT2 (개선 ACT · 실험)", "args": ["--policy.type=act2"], "needs": [], "extra": "", "steps": 80000,
             "opts": ["aug", "interp", "dino", "flow", "nobb"],
             "hint": "ACT2 — ACT 에 선택지를 붙인 실험 정책 (plugins/lerobot_policy_act2). 아무것도 안 켜면 ACT 와 같은 모델. "
                     "증강·청크 보간은 비용이 거의 없고, DINOv2 백본은 적은 데이터에서 시각 일반화가 좋아지며 백본을 고정해 학습이 가볍습니다. "
                     "flow 헤드는 L1 회귀 대신 flow matching 으로 동작 묶음을 생성합니다(여러 갈래 동작). OpenVINO 변환 가능 (flow 는 실측 전)."},
    "diffusion": {"label": "Diffusion", "args": ["--policy.type=diffusion"], "needs": ["diffusers"], "extra": "diffusion",
                  "pip": ["diffusers>=0.27.2,<0.36.0"], "steps": 80000, "opts": ["ddim", "nobb"],
                  "hint": "Diffusion Policy — 동작이 여러 갈래인 태스크에 강하지만 추론이 느립니다(디노이징 반복). "
                          "카메라 해상도가 모두 같아야 합니다. OpenVINO 변환은 ACT·ACT2 만 됩니다."},
    "smolvla": {"label": "SmolVLA (사전학습 미세조정)", "args": ["--policy.path=lerobot/smolvla_base"],
                "needs": ["transformers", "num2words"], "extra": "smolvla", "steps": 20000,
                "pip": ["transformers>=5.4.0,<5.6.0", "num2words>=0.5.14,<0.6.0", "accelerate>=1.14.0,<2.0.0"],
                "hint": "SmolVLA — 450M 비전-언어-행동 모델을 미세조정합니다. 태스크 설명(언어)을 씁니다. "
                        "처음 한 번 HuggingFace 에서 lerobot/smolvla_base 를 내려받고(인터넷 필요), GPU 메모리를 많이 씁니다. "
                        "롤아웃 때도 SmolVLM 설정을 HuggingFace 캐시에서 읽으므로 처음 한 번은 인터넷이 필요합니다."},
}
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
# 롤아웃 때 정책 카메라 이름이 Setup 과 다르면 전경 카메라부터 연결합니다 (rollout_rename_map)
FRONT_CAMS = ("top", "overview", "front", "scene", "side")


def policy_missing(pol):
    """정책에 필요한 파이썬 패키지 중 없는 것 — lerobot 이 학습 시작 수십 초 뒤에야 ImportError 로 죽기 전에 알려 줍니다."""
    import importlib
    import importlib.util
    importlib.invalidate_caches()        # 설치 작업 직후에도 OpenMimic 재시작 없이 보이게
    return [m for m in TRAIN_POLICIES[pol]["needs"] if importlib.util.find_spec(m) is None]


def cam_order(keys):
    """카메라 키 정렬: 전경(top 등) → 나머지(손목). 미세조정형 정책의 '주 시점' 이 앞에 오게."""
    short = lambda k: k.rsplit(".", 1)[-1]
    return sorted(keys, key=lambda k: (0 if short(k) in FRONT_CAMS or short(k).endswith(FRONT_CAMS) else 1, short(k)))


_CUDA = {"t": 0.0, "v": None}


def local_cuda(refresh=False):
    """이 기기 학습 장치 — {"ok"(CUDA), "name", "vram_gb", "xpu"(Intel GPU), "xpu_name"} (torch 를 별도 프로세스에서
    한 번 조회해 10분 캐시). OpenMimic 본체는 torch 를 import 하지 않으므로 하위 프로세스로 묻습니다.
    lerobot-train 은 CUDA → XPU → CPU 순으로 알아서 고릅니다 (Accelerate 자동 감지)."""
    if not refresh and _CUDA["v"] is not None and time.time() - _CUDA["t"] < 600:
        return _CUDA["v"]
    code = ("import json,torch;ok=torch.cuda.is_available();p=torch.cuda.get_device_properties(0) if ok else None;"
            "x=(not ok) and hasattr(torch,'xpu') and torch.xpu.is_available();"
            "print(json.dumps({'ok':ok,'name':p.name if p else '','vram_gb':round(p.total_memory/2**30,1) if p else 0,"
            "'xpu':bool(x),'xpu_name':torch.xpu.get_device_name(0) if x else '','torch':torch.__version__}))")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        v = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:      # noqa: BLE001
        v = {"ok": False, "name": "", "vram_gb": 0, "xpu": False, "xpu_name": "", "error": str(e)[:200]}
    _CUDA.update(t=time.time(), v=v)
    return v


def resnet_cached():
    """torchvision ResNet18 ImageNet 가중치가 이 기기 캐시에 있는지 (ACT·Diffusion 첫 학습 때 받는 파일)."""
    home = os.environ.get("TORCH_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "torch")
    f = Path(home) / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    # 크기도 봅니다 — 빈·잘린 파일이 남아 있으면 '받아 둠' 으로 보고 넘어갔다가 학습이 EOFError 로 죽습니다 (정상 약 44.7 MB)
    try:
        return f.stat().st_size > 40_000_000
    except OSError:
        return False


def policy_train_args(pol, ds_root, opts=None):
    """정책·데이터셋에 맞춘 lerobot-train 인자 → (args, error, warnings).
    lerobot 이 학습 시작 수십 초~수 분 뒤(모델 다운로드 후)에야 내는 오류를 시작 전에 걸러 냅니다."""
    opts = set(opts or ())
    spec = TRAIN_POLICIES[pol]
    args, warns = list(spec["args"]), []
    info = load_json(Path(ds_root) / "meta" / "info.json", {})
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    cams = cam_order([k for k, f in feats.items() if k.startswith("observation.images.")
                      and isinstance(f, dict) and f.get("dtype") in ("video", "image")])
    shapes = {k: tuple(feats[k].get("shape") or ()) for k in cams}
    if not cams:
        return None, "이 데이터셋에 카메라 영상이 없습니다 — 정책 학습에는 카메라가 1대 이상 필요합니다", warns
    if pol == "diffusion" and len(set(shapes.values())) > 1:
        # lerobot DiffusionConfig.validate_features 가 resize 여부와 관계없이 거부합니다
        detail = ", ".join(f"{k.rsplit('.', 1)[-1]} {s[1]}x{s[0]}" for k, s in shapes.items() if len(s) == 3)
        return None, (f"Diffusion 은 카메라 해상도가 모두 같아야 합니다 ({detail}) — 셋업에서 해상도를 맞춰 다시 수집하거나 "
                      "ACT 를 쓰세요"), warns
    if "ddim" in opts and "ddim" in spec.get("opts", ()):
        args += ["--policy.noise_scheduler_type=DDIM", "--policy.num_inference_steps=10"]
    if pol == "act2":
        import importlib.util
        importlib.invalidate_caches()
        if importlib.util.find_spec("lerobot_policy_act2") is None:
            return None, ("ACT2 플러그인이 설치돼 있지 않습니다 — 터미널에서: "
                          f"pip install --no-deps -e plugins/lerobot_policy_act2 ({P.TEXT['reinstall']})"), warns
        if "aug" in opts:
            args += ["--policy.aug_shift=0.06", "--policy.aug_color=0.2", "--policy.state_dropout=0.1"]
        if "interp" in opts:
            args += ["--policy.n_action_steps=30", "--policy.interp_steps=10"]
        if "dino" in opts:
            if importlib.util.find_spec("transformers") is None:
                return None, "DINOv2 백본은 transformers 패키지가 필요합니다 — SmolVLA 의 '필요한 패키지 설치' 를 먼저 누르세요", warns
            args += ["--policy.vision_backbone=dinov2_small", "--policy.image_size=224"]
            if "nobb" not in opts:
                warns.append("DINOv2 가중치(facebook/dinov2-small, 약 90MB)를 처음 한 번 HuggingFace 에서 받습니다 — 인터넷 필요")
        if "flow" in opts:
            args += ["--policy.action_head=flow", "--policy.use_vae=false", "--policy.flow_steps=5"]
    if pol == "smolvla":
        # lerobot/smolvla_base 의 영상 입력은 observation.images.camera1~3 입니다. 이름이 다르면
        # lerobot 의 validate_visual_features_consistency 가 학습 시작 때 거부하므로 전경 → 손목 순으로 연결합니다.
        # 매핑은 train_config.json 에 남아 롤아웃(rollout_rename_map)이 그대로 다시 씁니다.
        slots = [f"observation.images.camera{i}" for i in (1, 2, 3)]
        if not all(c in slots for c in cams):
            if len(cams) > len(slots):
                warns.append(f"SmolVLA 는 카메라 {len(slots)}대까지 씁니다 — "
                             + ", ".join(c.rsplit(".", 1)[-1] for c in cams[len(slots):]) + " 는 학습에 안 씁니다")
            args.append("--rename_map=" + json.dumps(dict(zip(cams, slots))))
    if "nobb" in opts and "nobb" in spec.get("opts", ()):
        args.append("--policy.pretrained_backbone_weights=null")
    elif "nobb" in spec.get("opts", ()) and not resnet_cached() and not (pol == "act2" and "dino" in opts):
        warns.append("처음 학습이라 ResNet18 ImageNet 가중치(약 45MB)를 download.pytorch.org 에서 받습니다 — "
                     "인터넷이 없으면 'ImageNet 백본 없이' 를 켜세요")
    return args, "", warns


@app.post("/api/install/{pol}")
def api_install_policy(pol: str):
    """정책 extra 설치 (pip). torch·torchvision 은 지금 버전으로 고정해 CUDA 휠이 CPU 휠로 바뀌지 않게 합니다."""
    if pol not in TRAIN_POLICIES or not TRAIN_POLICIES[pol].get("pip"):
        return JSONResponse({"error": "설치할 것이 없는 정책"}, status_code=400)
    busy = busy_with(("record", "rollout", "train", "install", "ovconvert"))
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
    cons = PROJ / "openmimic_pip_constraint.txt"
    _atomic_write(cons, "\n".join(pins) + "\n")
    # lerobot[extra] 대신 그 extra 의 패키지만 설치합니다 (lerobot e40b58a pyproject 의 범위 그대로).
    # 'lerobot[...]' 로 설치하면 소스 설치가 아닌 환경에서 PyPI 의 다른 lerobot 버전이 덮어쓸 수 있습니다.
    argv = [sys.executable, "-m", "pip", "install", "-c", str(cons), *TRAIN_POLICIES[pol]["pip"]]
    try:
        jid = start_job("install", argv, spec={"policy": pol})
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


@app.get("/train", response_class=HTMLResponse)
def train_page():
    pname, pr = active_project()
    mine = set(pr["datasets"]) if pr else set()
    dsets = sorted(list_datasets(), key=lambda d: (d["name"] not in mine, d["name"]))
    ds_opts = "".join(f'<option value="{esc(d["name"])}">{esc(d["name"])} ({esc(d["episodes"])}ep)'
                      f'{" · 다른 프로젝트/미분류" if pname and d["name"] not in mine else ""}</option>'
                      for d in dsets)
    projline = (f'<p class=muted>프로젝트 <b class=mono>{esc(pname)}</b> — 이 프로젝트의 데이터셋이 위에 오고, '
                f'학습 출력은 이 프로젝트의 모델로 들어갑니다.</p>' if pname else "")
    nods = "" if dsets else need_html("먼저 데이터를 수집하세요", "학습할 데이터셋이 없습니다 — 수집 탭에서 시연을 녹화하거나, "
                                        "데이터셋 탭에서 다른 기기의 데이터셋을 가져오세요.", "/collect", "수집하러 가기")
    running = [j for j in jobs_index() if j["kind"] == "train" and j["alive"]]
    run_html = "".join(
        f'<div class=runbar><span class="badge b-run">running</span> '
        f'<span class=mono>{esc(j["id"])}</span> '
        f'<button class=danger onclick="stopJob({jsattr(j["id"])})">중지</button></div>'
        for j in running)
    return WEB.render(
        "train.html",
        CSS=CSS,
        nav_html=nav_html('tr'),
        projline=projline,
        run_html=run_html,
        nods=nods,
        ds_opts=ds_opts,
        policy_html=''.join(f'<option value="{k}">{esc(v["label"])}{" — 패키지 미설치" if policy_missing(k) else ""}</option>' for k, v in TRAIN_POLICIES.items()),
        start_disabled='' if dsets else 'disabled',
        pol=js({k: v["hint"] for k, v in TRAIN_POLICIES.items()}),
        miss=js({k: policy_missing(k) for k in TRAIN_POLICIES}),
        polopts=js({k: v.get("opts", []) for k, v in TRAIN_POLICIES.items()}),
        polsteps=js({k: v["steps"] for k, v in TRAIN_POLICIES.items()}),
        optlab=js({k: list(v) for k, v in TRAIN_OPT_LABELS.items()}))


def ds_train_shape(info):
    """데이터셋 info.json → (카메라 수, 동작 차원, 첫 카메라 (H, W) 또는 None) — 학습 메모리·시간 예상용."""
    feats = info.get("features") or {}
    cams = [f for k, f in feats.items() if k.startswith("observation.images.") and f.get("dtype") in ("video", "image")]
    hw = None
    if cams:
        sh, names = list(cams[0].get("shape") or []), list(cams[0].get("names") or [])
        if len(sh) == 3:
            hw = (sh[names.index("height")], sh[names.index("width")]) if {"height", "width"} <= set(names) else (sh[0], sh[1])
    act = list((feats.get("action") or {}).get("shape") or [0])
    return len(cams), int(act[0] if act else 0), hw


@app.get("/api/train/check")
def api_train_check(dataset: str = "", policy: str = "act", opts: str = "", target: str = "local",
                    batch: str = "8", steps: str = ""):
    """학습 시작 전 점검 — 화면에서 데이터셋·정책·선택지·배치·step 을 바꿀 때마다 부릅니다.
    이 기기 학습이면 메모리·시간 예상(openmimic_bench)도 돌려줍니다."""
    if policy not in TRAIN_POLICIES or not safe_name(dataset) or not (DATA_ROOT / dataset / "meta/info.json").is_file():
        return {"error": "", "warnings": [], "estimate": None}
    ol = [o for o in opts.split(",") if o]
    _, err, warns = policy_train_args(policy, DATA_ROOT / dataset, ol)
    est = None
    if not err and target == "local":
        cu = local_cuda()
        if cu.get("ok"):
            warns.append(f"GPU: {cu.get('name')} · {cu.get('vram_gb')} GiB")
        elif cu.get("xpu"):
            warns.append(f"Intel GPU(XPU) {cu.get('xpu_name')} 로 학습합니다 — 내장 GPU 라 CUDA GPU 보다 많이 느립니다. "
                         "긴 학습은 실행 위치를 HF 작업으로 고르세요")
        else:
            warns.append("이 기기에는 학습 가속 장치가 없어 CPU 로 학습합니다 — 매우 느립니다. 실행 위치를 HF 작업으로 고르세요")
        cams, dim, hw = ds_train_shape(load_json(DATA_ROOT / dataset / "meta/info.json", {}))
        est = BENCH.estimate(policy, ol, cams, dim, _clamp_int(batch, 8, 1, 4096),
                             _clamp_int(steps, TRAIN_POLICIES[policy]["steps"], 1, 100000000), cu, OUT_ROOT, hw=hw)
    return {"error": err, "warnings": warns, "estimate": est}


@app.post("/api/train")
async def api_train(req: Request):
    b = await jbody(req)
    target = b.get("target") or "local"
    if target != "local":
        if (b.get("policy") or "act") == "act2":       # HF Jobs 이미지(lerobot-gpu)에는 ACT2 플러그인이 없어 원격에서 설정을 못 읽습니다
            return JSONResponse({"error": "ACT2 는 이 기기에서만 학습할 수 있습니다 — HF Jobs 는 ACT·Diffusion·SmolVLA 를 쓰세요"},
                                status_code=400)
        return await asyncio.get_running_loop().run_in_executor(None, _cloud_train, b, target)
    busy = gpu_or_loop_busy()   # Control 수동 제어는 학습과 동시 가능
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    ds = bstr(b, "dataset")
    if not safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    pol = b.get("policy") or "act"
    if pol not in TRAIN_POLICIES:
        return JSONResponse({"error": f"정책은 {', '.join(TRAIN_POLICIES)} 중 하나"}, status_code=400)
    name = (b.get("name") or f"{pol}_{ds}").strip()
    if not safe_name(name):
        return JSONResponse({"error": "출력 이름은 영문/숫자/._- 만"}, status_code=400)
    steps = _clamp_int(b.get("steps"), TRAIN_POLICIES[pol]["steps"], 1, 100000000)
    batch = _clamp_int(b.get("batch"), 8, 1, 4096)
    miss = policy_missing(pol)
    if miss:
        return JSONResponse({"error": f"{TRAIN_POLICIES[pol]['label']} 에 필요한 패키지가 없습니다 ({', '.join(miss)}) — 터미널에서: "
                                      + P.TEXT["pip_extra"].format(extra=TRAIN_POLICIES[pol]['extra'])},
                            status_code=400)
    root = DATA_ROOT / ds
    if not root.exists():
        return JSONResponse({"error": "dataset not found"}, status_code=400)
    busy = dataset_busy(ds)      # 에피소드 삭제·복구·업로드 중인 데이터셋으로 학습하면 중간 상태를 읽습니다
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    pargs, perr, _ = policy_train_args(pol, root, b.get("opts"))
    if perr:
        return JSONResponse({"error": perr}, status_code=400)
    # lerobot 는 output_dir 가 이미 있으면 FileExistsError 로 즉사합니다.
    # 같은 데이터셋으로 두 번째 학습을 돌리는 건 흔한 일이라 이름을 자동으로 비켜 줍니다.
    out = OUT_ROOT / name
    if out.exists():
        for i in range(2, 1000):
            cand = OUT_ROOT / f"{name}_{i}"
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
        jid = start_job("train", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    pname, _ = active_project()
    if pname:
        assign_to_project("models", name, pname)
    return {"ok": True, "job": jid, "name": name}


def _cloud_train(b, flavor):
    """HF 작업으로 학습. 로컬 데이터셋은 openmimic_hub.py 가 내 계정 비공개 repo 로 먼저 올립니다.
    이 기기 GPU 를 쓰지 않으므로 수집·추론·로컬 학습과 동시에 돌 수 있습니다."""
    ds = bstr(b, "dataset")
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    pol = b.get("policy") or "act"
    if pol not in TRAIN_POLICIES:
        return JSONResponse({"error": f"정책은 {', '.join(TRAIN_POLICIES)} 중 하나"}, status_code=400)
    pargs, perr, _ = policy_train_args(pol, DATA_ROOT / ds, b.get("opts"))
    if perr:
        return JSONResponse({"error": perr}, status_code=400)
    st = _hub().status(refresh=True)
    if not st.get("ok"):
        return JSONResponse({"error": "HF Jobs 는 Hugging Face 로그인이 필요합니다 — 허브 탭에서 토큰을 넣으세요"},
                            status_code=400)
    try:
        names = {f["name"] for f in _hub().flavors()}
    except Exception as e:     # noqa: BLE001
        return JSONResponse({"error": f"HF Jobs 하드웨어 목록을 못 받았습니다: {e}"}, status_code=400)
    if flavor not in names:
        return JSONResponse({"error": f"알 수 없는 하드웨어: {flavor}"}, status_code=400)
    busy = dataset_busy(ds)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    steps = _clamp_int(b.get("steps"), TRAIN_POLICIES[pol]["steps"], 1, 100000000)
    batch = _clamp_int(b.get("batch"), 8, 1, 4096)
    name = bstr(b, "name")
    argv = [sys.executable, str(HUB_PY), "cloud-train", f"--root={DATA_ROOT / ds}", f"--name={ds}",
            f"--flavor={flavor}", "--", *pargs, f"--steps={steps}", f"--batch_size={batch}",
            "--num_workers=4", "--save_freq=10000", "--log_freq=50"]
    if safe_name(name):
        argv.append(f"--job_name={name}")          # Hub 모델 repo 이름의 앞부분
    if b.get("amp"):
        argv.append("--policy.use_amp=true")
    try:
        jid = start_job("cloudtrain", argv, spec={"runner": "hf", "flavor": flavor, "dataset": ds, "policy": pol})
    except JobStartError as e:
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
    trains = [j for j in jobs_index() if j["kind"] in ("train", "cloudtrain")]
    if not trains:
        return JSONResponse({"points": [], "tail": "", "current": None})
    j = next((t for t in trains if t["alive"]), trains[0])
    try:
        pts, extra, sps = _trainlog_points(j["log"])
    except Exception:
        pts, extra, sps = [], [], None
    status = "running" if job_alive(j) else "finished"
    # 진행률·남은 시간: --steps 목표와 마지막 처리 속도(samples/s ÷ batch)
    args = dict(a.split("=", 1) for a in (j.get("argv") or []) if a.startswith("--") and "=" in a)
    target = _clamp_int(args.get("--steps"), 0, 0, 10 ** 9)
    batch = _clamp_int(args.get("--batch_size"), 0, 0, 10 ** 6)
    prog = None
    tail = log_tail(j["id"])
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


# ----------------------------- 모델 (모델 탭) · 내보내기/가져오기 · 이어서 학습 ---------
# outputs/<run>/checkpoints/<step>/pretrained_model 하나가 '모델' 하나입니다.
# 학습 기기(Thor)에서 내보낸 tar 를 추론 기기(Intel)에서 그대로 가져오는 흐름을 염두에 뒀습니다.
IMPORT_DISK_SHARE = 0.45         # 업로드 파일 + 풀린 내용이 같이 들어가야 하므로 여유 공간의 절반 이하만


def _train_jobs_for_run(run):
    """outputs/<run> 에 쓰는 train 작업들 (최신 먼저) — 처음 학습과 이어서 학습 모두"""
    rp = os.path.realpath(OUT_ROOT / run)
    out = []
    for j in jobs_index():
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
    rd = OUT_ROOT / run
    trials = trials if trials is not None else load_trials()
    cks = []
    cdir = rd / "checkpoints"
    for st in sorted(cdir.iterdir()) if cdir.is_dir() else []:
        pm = st / "pretrained_model"
        if st.name == "last" or P.is_link(st) or not (pm / "config.json").is_file():
            continue
        rel = f"{run}/checkpoints/{st.name}/pretrained_model"
        cks.append({"step": st.name, "rel": rel, "ov": openmimic_ov.status(OUT_ROOT / rel)["state"],
                    "trials": trial_summary(rel, trials), "robot_type": checkpoint_robot_type(rel)})
    tc = load_json(OUT_ROOT / cks[-1]["rel"] / "train_config.json", {}) if cks else {}
    pol = (tc.get("policy") or {}).get("type") or load_json(OUT_ROOT / cks[-1]["rel"] / "config.json", {}).get(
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
    done_step = load_json(last_state / "training_step.json", {}).get("step")
    if done_step is None and cks and cks[-1]["step"].isdigit():
        done_step = int(cks[-1]["step"])          # last 링크가 없으면(가져온 모델 등) 마지막 체크포인트 이름으로
    return {"run": run, "policy": pol, "dataset": ((tc.get("dataset") or {}).get("repo_id") or "").split("/", 1)[-1],
            "steps": tc.get("steps"), "batch": tc.get("batch_size"), "checkpoints": cks, "alive": alive,
            "step": step, "loss": loss, "duration": _fmt_dur(dur) if dur else "", "done_step": done_step,
            "resumable": last_state.is_dir() and not alive,
            "imported": load_json(rd / "openmimic_import.json", {}).get("imported", ""),
            "job": jobs[0]["id"] if jobs else ""}


def list_runs():
    return sorted((d.name for d in OUT_ROOT.iterdir()
                   if d.is_dir() and not d.name.startswith(".") and (d / "checkpoints").is_dir()),
                  key=lambda r: -(OUT_ROOT / r).stat().st_mtime) if OUT_ROOT.exists() else []


@app.get("/models", response_class=HTMLResponse)
def models_page():
    pname, pr = active_project()
    mine = set(pr["models"]) if pr else set()
    trials = load_trials()
    runs = sorted(list_runs(), key=lambda r: r not in mine)     # 안정 정렬 — 최근 순서는 유지
    cards = ""
    for r in runs:
        ri = run_info(r, trials)
        badges = (f'<span class=badge>{esc(ri["policy"])}</span> '
                  + ('<span class="badge b-run">학습 중</span> ' if ri["alive"] else '')
                  + (f'<span class=badge title="{esc(ri["imported"])}">가져옴</span> ' if ri["imported"] else '')
                  + ('<span class="badge b-run">이 프로젝트</span> ' if r in mine else ''))
        meta = " · ".join(x for x in [
            f'데이터셋 <span class=mono>{esc(ri["dataset"])}</span>' if ri["dataset"] else "",
            f'step {esc(ri["done_step"] or ri["step"] or "?")} / {esc(ri["steps"] or "?")}',
            f'batch {esc(ri["batch"])}' if ri["batch"] else "",
            f'마지막 loss <span class=mono>{ri["loss"]:.4f}</span>' if ri["loss"] is not None else "",
            f'학습 시간 {esc(ri["duration"])}' if ri["duration"] else ""] if x)
        rows = ""
        for c in reversed(ri["checkpoints"]):
            t = c["trials"]
            ov = {"ok": '<span class="badge b-ok">OV✓</span>', "stale": '<span class="badge b-warn">OV 다시 변환</span>'}.get(c["ov"], '<span class=muted>-</span>')
            bad = not robot_type_ok(c["robot_type"])
            rate = f'{t["rate"]}% ({t["ok"]}/{t["n"]})' if t["n"] else "-"
            menu = row_menu(([] if bad else [("OpenVINO 변환", None, f"ovPick({jsattr(c['rel'])})", False, "")])
                            + [("내보내기", f"/api/model/download?ckpt={c['rel']}", None, False, "다른 기기로 옮길 파일 (.tar)"),
                               ("삭제", None, f"delCk({jsattr(c['rel'])},'step')", True, "")])
            rows += (f'<tr><td class=mono>{esc(c["step"])}</td><td>{ov}</td>'
                     f'<td class=num>{rate}</td>'
                     f'<td style="text-align:right;white-space:nowrap">'
                     + (f'<span class="badge b-warn">{esc(c["robot_type"])} — 모드 불일치</span> ' if bad else
                        f'<a class=btnlink href="/rollout?ckpt={esc(c["rel"])}">실행</a> ')
                     + f'{menu}</td></tr>')
        acts = ""
        if ri["resumable"]:
            acts += (f'<button onclick="resume({jsattr(r)},{jsattr(ri["done_step"] or 0)},{jsattr(ri["steps"] or 0)})">'
                     f'이어서 학습</button> ')
        if ri["alive"]:
            acts += '<a class=btnlink href="/train">학습 화면</a> '
        last_rel = ri["checkpoints"][-1]["rel"] if ri["checkpoints"] else r + "/checkpoints/x"
        acts += row_menu([("모델 전체 삭제", None, f"delCk({jsattr(last_rel)},'run',{jsattr(r)})", True, "")])
        cards += (f'<div class=card style="margin-bottom:12px"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
                  f'<b class=mono style="font-size:15px">{esc(r)}</b> {badges}<span style="flex:1"></span>{acts}</div>'
                  f'<p class=muted style="margin:6px 0 8px">{meta}</p>'
                  f'<table><tr><th>체크포인트</th><th>OpenVINO</th><th class=num>실기 성공률</th><th></th></tr>{rows}</table></div>')
    empty = '' if runs else ('<div class=card><p class=muted style="margin:0">학습된 모델이 없습니다 — '
                             '<a href="/train">새 학습</a>을 시작하거나, 아래에서 다른 기기의 모델을 가져오세요.</p></div>')
    pmodels = mine
    ov_cks = sorted(list_checkpoints(), key=lambda c: c.split("/checkpoints/")[0] not in pmodels)
    ov_opts = "".join(f'<option value="{esc(c)}">{esc(c)}{esc(ov_label(c))}</option>' for c in ov_cks)
    return WEB.render(
        "models.html",
        CSS=CSS,
        nav_html=nav_html('md'),
        empty=empty,
        cards=cards,
        ov_opts=ov_opts,
        ov_disabled='disabled' if not ov_cks else '',
        no_ckpt_note='' if ov_cks else '<p class=muted>체크포인트가 없습니다 — 학습을 먼저 완료하세요</p>',
        UPLOAD_JS=UPLOAD_JS,
        OV_JS=OV_JS)


# 업로드 공용 (Models·Datasets): 원본 바이트를 그대로 POST — python-multipart 의존성 없이 스트리밍
UPLOAD_JS = r"""
function upload(what){
  const f=document.getElementById('upf').files[0], msg=document.getElementById('upmsg');
  if(!f){ alert('파일을 고르세요'); return; }
  const x=new XMLHttpRequest();
  x.open('POST','/api/import/'+what+'?filename='+encodeURIComponent(f.name));
  x.setRequestHeader('Content-Type','application/octet-stream');
  x.upload.onprogress=e=>{ if(e.lengthComputable) msg.textContent='올리는 중 '+Math.round(100*e.loaded/e.total)+'%'; };
  x.onload=()=>{ let d={}; try{ d=JSON.parse(x.responseText); }catch(e){}
    if(d.error||x.status>=400){ msg.textContent=''; alert(d.error||d.detail||('업로드 실패 (HTTP '+x.status+')')); return; }
    msg.textContent='완료: '+(d.items||[]).join(', '); setTimeout(()=>location.reload(),900); };
  x.onerror=()=>{ msg.textContent=''; alert('업로드 실패 (연결 끊김)'); };
  msg.textContent='올리는 중…'; x.send(f);
}
"""


@app.get("/api/model/download")
def api_model_download(ckpt: str = ""):
    ck = ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    # 받는 쪽에서 같은 폴더 구조(<run>/checkpoints/<step>/pretrained_model)로 풀리도록 tar 안 경로를 맞춥니다.
    # OpenVINO 컴파일 캐시는 장치별이라 뺍니다.
    run, _, rest = ckpt.partition("/checkpoints/")
    step = rest.split("/")[0]
    return StreamingResponse(_tar_stream(ck, ckpt, skip=("openvino/cache",)), media_type="application/x-tar",
                             headers={"Content-Disposition": f'attachment; filename="{run}_{step}.tar"',
                                      "Cache-Control": "no-store"})


def _safe_extract(arc, out):
    """tar/zip 을 out 에 풉니다. 절대경로·'..'·링크·장치 파일은 거부하고, 풀린 총량이 디스크 여유를 넘으면 거부."""
    free = shutil.disk_usage(out).free
    total = 0
    if tarfile.is_tarfile(arc):
        with tarfile.open(arc, "r:*") as t:
            for m in t.getmembers():
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise ValueError(f"위험한 경로: {m.name}")
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f"링크·특수 파일은 받지 않습니다: {m.name}")
                total += m.size
            if total > free * 0.9:
                raise ValueError("풀린 크기가 디스크 여유 공간보다 큽니다")
            t.extractall(out, filter="data")
    elif zipfile.is_zipfile(arc):
        with zipfile.ZipFile(arc) as z:
            todo = []
            for i in z.infolist():
                # Windows PowerShell 5.1 의 Compress-Archive 는 경로 구분자를 '\' 로 씁니다 — '/' 로 바꾼 뒤 검사하고,
                # extractall 대신 직접 풀어 Linux 에서도 'meta\info.json' 같은 이름의 파일 하나가 되지 않게 합니다
                n = i.filename.replace("\\", "/")
                parts = [x for x in n.split("/") if x not in ("", ".")]
                # ':' 는 어느 칸에 있어도 거부합니다 — Windows 에서 'ds/D:/x' 를 이어 붙이면 D 드라이브 쪽으로 빠집니다
                if n.startswith("/") or ".." in parts or any(":" in x for x in parts):
                    raise ValueError(f"위험한 경로: {i.filename}")
                if (i.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"링크는 받지 않습니다: {i.filename}")
                total += i.file_size
                if parts:
                    todo.append((i, parts, n.endswith("/")))
            if total > free * 0.9:
                raise ValueError("풀린 크기가 디스크 여유 공간보다 큽니다")
            base = Path(out).resolve()
            for i, parts, is_dir in todo:
                dst = Path(out).joinpath(*parts)
                if not dst.resolve().is_relative_to(base):
                    raise ValueError(f"위험한 경로: {i.filename}")
                if is_dir:
                    dst.mkdir(parents=True, exist_ok=True)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
    else:
        raise ValueError("tar 또는 zip 파일이 아닙니다")


def _clean_name(s, fallback):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", s or "").strip("._-")[:80]
    return s if safe_name(s) else fallback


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
            runs[orig_run] = _free_name(OUT_ROOT, orig_run)
            (OUT_ROOT / runs[orig_run] / "checkpoints").mkdir(parents=True)
            save_json(OUT_ROOT / runs[orig_run] / "openmimic_import.json",
                      {"imported": time.strftime("%F %T"), "from": filename, "original_name": orig_run})
        dest = OUT_ROOT / runs[orig_run] / "checkpoints" / step
        if dest.exists():
            raise ValueError(f"같은 체크포인트가 두 번 들어 있습니다: {orig_run}/{step}")
        dest.mkdir(parents=True)
        shutil.move(str(pm), str(dest / "pretrained_model"))
        if pm.name == "pretrained_model" and (pm.parent / "training_state").is_dir():
            shutil.move(str(pm.parent / "training_state"), str(dest / "training_state"))
        # 묶음 안의 OpenVINO 변환본은 같은 가중치에서 나온 것으로 봅니다 (크기가 같을 때만).
        # 압축을 풀면 파일 시각이 바뀌어 '다시 변환 필요' 로 보이는 것을 막습니다.
        mp = dest / "pretrained_model" / openmimic_ov.OV_SUBDIR / openmimic_ov.META
        meta = load_json(mp, None)
        if meta and (meta.get("source") or {}).get("size") == (dest / "pretrained_model" / "model.safetensors").stat().st_size:
            meta["source"] = openmimic_ov.fingerprint(dest / "pretrained_model")
            save_json(mp, meta)
        placed.append(f"{runs[orig_run]}/{step}")
    pname, _ = active_project()
    if pname:
        for r in runs.values():
            assign_to_project("models", r, pname)
    return placed


def _place_datasets(tmp, stem):
    roots = sorted({p.parent.parent for p in tmp.rglob("meta/info.json")}, key=lambda p: len(p.parts))
    tops = [r for r in roots if not any(o != r and r.is_relative_to(o) for o in roots)]
    if not tops:
        raise ValueError("데이터셋이 없습니다 — meta/info.json 이 들어 있는 LeRobot 데이터셋 폴더여야 합니다")
    placed = []
    for r in tops:
        name = _free_name(DATA_ROOT, _clean_name(r.name if r != tmp else stem, stem))
        shutil.move(str(r), str(DATA_ROOT / name))
        placed.append(name)
    pname, _ = active_project()
    if pname:
        for n in placed:
            assign_to_project("datasets", n, pname)
    return placed


@app.post("/api/import/{what}")
async def api_import(what: str, req: Request, filename: str = ""):
    if what not in ("model", "dataset"):
        return JSONResponse({"error": "model 또는 dataset"}, status_code=400)
    root = OUT_ROOT if what == "model" else DATA_ROOT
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
            _safe_extract(arc, out)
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
    b = await jbody(req)
    run = b.get("run", "")
    if not safe_name(run) or not (OUT_ROOT / run / "checkpoints").is_dir():
        return JSONResponse({"error": "모델 없음"}, status_code=400)
    busy = gpu_or_loop_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    last = OUT_ROOT / run / "checkpoints" / "last"
    tc = last / "pretrained_model" / "train_config.json"
    if not tc.is_file() or not (last / "training_state").is_dir():
        return JSONResponse({"error": "이어서 학습할 체크포인트가 없습니다 (last/training_state 없음 — 가져온 모델은 학습 상태가 빠져 있을 수 있습니다)"},
                            status_code=400)
    done = load_json(last / "training_state" / "training_step.json", {}).get("step") or 0
    steps = _clamp_int(b.get("steps"), 0, 1, 100000000)
    if steps <= done:
        return JSONResponse({"error": f"목표 step 은 지금({done})보다 커야 합니다"}, status_code=400)
    argv = [sys.executable, *P.LEROBOT_TRAIN, f"--config_path={tc}", "--resume=true",
            f"--steps={steps}", f"--output_dir={OUT_ROOT / run}"]
    # 학습에 쓴 데이터셋 — train_config 에 적힌 경로는 학습한 기기 기준이라, 이 기기의 데이터셋 폴더로 바로잡고 쓰는 중이면 막습니다
    dcfg = load_json(tc, {}).get("dataset") or {}
    repo = str(dcfg.get("repo_id") or "")
    if repo.startswith("local/"):
        ds = repo.split("/", 1)[1]
        root = DATA_ROOT / ds
        if not safe_name(ds) or not (root / "meta/info.json").is_file():
            return JSONResponse({"error": f"학습에 쓴 데이터셋({ds})이 이 기기에 없습니다 — 데이터셋을 가져온 뒤 이어서 학습하세요"},
                                status_code=400)
        busy = dataset_busy(ds)
        if busy:
            return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
        # 경로가 같아도 늘 붙입니다 — 이 인자로 job_uses_dataset 이 '이 데이터셋을 쓰는 중' 을 알아봐
        # 학습 중에 삭제·이름 바꾸기·복구·에피소드 삭제를 막습니다
        argv.append(f"--dataset.root={root}")
    try:
        jid = start_job("train", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid}


# ----------------------------- Hugging Face Hub · HF Jobs 클라우드 학습 -------------
# 본체는 openmimic_hub.py. 업로드·다운로드·클라우드 학습은 작업(job)으로 띄워 로그로 진행을 봅니다.
# 클라우드 학습 작업 종류는 'cloudtrain' — 이 기기의 GPU·팔을 쓰지 않으므로 수집·추론·학습과 배타가 아닙니다.
HUB_PY = Path(__file__).resolve().parent / "openmimic_hub.py"
_HF_JOB_RE = re.compile(r"Job submitted:\s*(\S+)")
_HF_PAGE_RE = re.compile(r"Job page:\s*(\S+)")
_HF_REPO_RE = re.compile(r"Model repo:\s*https://huggingface\.co/(\S+)")


def _hub():
    import openmimic_hub
    return openmimic_hub


def cloud_job_info(j):
    """클라우드 학습 작업 로그에서 HF 작업 id·페이지·모델 repo"""
    out = {"hf_job": None, "page": None, "repo": None}
    try:
        with open(j["log"], errors="ignore") as f:
            head = f.read(200_000)
    except OSError:
        return out
    for key, rx in (("hf_job", _HF_JOB_RE), ("page", _HF_PAGE_RE), ("repo", _HF_REPO_RE)):
        m = rx.search(head)
        if m:
            out[key] = m.group(1)
    return out


def cancel_cloud(j):
    """로컬 제출 프로세스를 멈춰도 원격 작업은 계속 돕니다(lerobot 은 Ctrl-C 를 '분리' 로 처리). 원격도 취소합니다."""
    hid = cloud_job_info(j)["hf_job"]
    if not hid:
        return False
    try:
        _hub().cancel_job(hid)
        return True
    except Exception as e:     # noqa: BLE001 — 이미 끝난 작업이면 404
        print(f"[hub] cancel {hid}: {e}", file=sys.stderr)
        return False


@app.get("/api/hub/state")
def api_hub_state(refresh: int = 0):
    try:
        return _hub().status(bool(refresh))
    except Exception as e:     # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/api/hub/flavors")
def api_hub_flavors():
    try:
        return {"flavors": _hub().flavors()}
    except Exception as e:     # noqa: BLE001 — 오프라인이면 빈 목록 (이 기기 학습만)
        return {"flavors": [], "error": f"하드웨어 목록을 못 받았습니다: {type(e).__name__}"}


@app.post("/api/hub/login")
async def api_hub_login(req: Request):
    b = await jbody(req)
    try:
        return await asyncio.get_running_loop().run_in_executor(None, _hub().login, b.get("token", ""))
    except Exception as e:     # noqa: BLE001
        return JSONResponse({"error": f"로그인 실패: {str(e)[:200]}"}, status_code=400)


@app.post("/api/hub/logout")
def api_hub_logout():
    _hub().logout()
    return {"ok": True}


@app.get("/api/hub/mine")
def api_hub_mine():
    st = _hub().status()
    if not st.get("ok"):
        return {"datasets": [], "models": []}
    try:
        return {"datasets": _hub().list_mine(st["user"], "datasets"), "models": _hub().list_mine(st["user"], "models")}
    except Exception as e:     # noqa: BLE001
        return {"datasets": [], "models": [], "error": f"{type(e).__name__}: {e}"}


_HUB_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


@app.post("/api/hub/push")
async def api_hub_push(req: Request):
    b = await jbody(req)
    ds = b.get("dataset", "")
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    busy = dataset_busy(ds)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 가 이 데이터셋을 쓰는 중"}, status_code=400)
    st = await asyncio.to_thread(_hub().status, True)       # 네트워크(whoami) — 이벤트 루프를 막지 않게
    if not st.get("ok"):
        return JSONResponse({"error": "Hugging Face 로그인이 필요합니다"}, status_code=400)
    owner = b.get("owner") or st["user"]
    if owner != st["user"] and owner not in st.get("orgs", []):
        return JSONResponse({"error": "내 계정이나 소속 조직에만 올릴 수 있습니다"}, status_code=400)
    argv = [sys.executable, str(HUB_PY), "push-dataset", f"--root={DATA_ROOT / ds}", f"--repo={owner}/{ds}"]
    if b.get("public"):
        argv.append("--public")
    try:
        return {"ok": True, "job": start_job("hub", argv, spec={"op": "push", "dataset": ds, "repo": f"{owner}/{ds}"})}
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/hub/pull")
async def api_hub_pull(req: Request):
    b = await jbody(req)
    what, repo = b.get("kind"), bstr(b, "repo").removeprefix("https://huggingface.co/")
    repo = repo.removeprefix("datasets/").strip("/")
    if what not in ("dataset", "model") or not _HUB_REPO_RE.fullmatch(repo):
        return JSONResponse({"error": "repo id 는 '조직/이름' 형식입니다 (예: lerobot/svla_so101_pickplace)"}, status_code=400)
    if what == "dataset":
        argv = [sys.executable, str(HUB_PY), "pull-dataset", f"--repo={repo}", f"--dest={DATA_ROOT}"]
    else:
        argv = [sys.executable, str(HUB_PY), "pull-model", f"--repo={repo}", f"--dest={OUT_ROOT}"]
        step = bstr(b, "step")
        if step:
            if not safe_name(step):
                return JSONResponse({"error": "체크포인트 이름이 잘못됐습니다"}, status_code=400)
            argv.append(f"--step={step}")
    try:
        return {"ok": True, "job": start_job("hub", argv, spec={"op": "pull", "kind": what, "repo": repo})}
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/hub/cancel/{jid}")
def api_hub_cancel(jid: str):
    if not safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    if j.get("kind") != "cloudtrain":
        return JSONResponse({"error": "클라우드 학습 작업이 아닙니다"}, status_code=400)
    kill_job(jid)
    ok = cancel_cloud(j)
    return {"ok": True, "remote_cancelled": ok}


@app.get("/hub", response_class=HTMLResponse)
def hub_page():
    dsets = list_datasets()
    ds_opts = "".join(f'<option value="{esc(d["name"])}">{esc(d["name"])} ({esc(d["episodes"])}ep)</option>' for d in dsets)
    hubjobs = [j for j in jobs_index() if j["kind"] in ("hub", "cloudtrain")][:12]
    rows = ""
    for j in hubjobs:
        sp = j.get("spec") or {}
        if j["kind"] == "cloudtrain":
            ci = cloud_job_info(j)
            what = f'클라우드 학습 · {esc(sp.get("flavor", ""))} · {esc(sp.get("dataset", ""))}'
            links = ((f'<a href="{esc(ci["page"])}" target=_blank rel=noopener>HF 작업</a> ' if ci["page"] else '')
                     + (f'<a href="https://huggingface.co/{esc(ci["repo"])}" target=_blank rel=noopener>모델 repo</a> '
                        f'<button onclick="pull(\'model\',{jsattr(ci["repo"])})">모델 받기</button> ' if ci["repo"] else '')
                     + (f'<button class=danger onclick="cancelCloud({jsattr(j["id"])})">원격 취소</button>' if ci["hf_job"] else ''))
        else:
            what = f'{"올리기" if sp.get("op") == "push" else "받기"} · {esc(sp.get("repo", ""))}'
            links = ''
        run = '<span class="badge b-run">진행 중</span>' if j["alive"] else ""
        rows += (f'<tr><td><a class=mono href="/jobs/{esc(j["id"])}">{esc(j["id"])}</a></td><td>{what}</td>'
                 f'<td>{run}</td><td style="text-align:right">{links}</td></tr>')
    jobs_html = (f'<p class=eyebrow style="margin-top:20px">Hub 작업</p><div class=card><table>{rows}</table></div>'
                 if rows else "")
    return WEB.render(
        "hub.html",
        CSS=CSS,
        nav_html=nav_html('hb'),
        ds_opts=ds_opts,
        jobs_html=jobs_html)


# ----------------------------- 페이지: 추론 (Rollout) ------------------------
# ----------------------------- 롤아웃 실시간 모니터 · 시도 기록 -------------------
# 롤아웃은 openmimic_rollout.py 로 띄웁니다. 그 프로세스가 RUN_DIR/<jid>/ 에 status.json · cam_*.jpg 를 씁니다.
# 시도 기록(성공/실패)은 openmimic_trials.json 에 체크포인트별로 쌓습니다 — 실기 성공률로 모델을 비교하려고.
ROLLOUT_PY = Path(__file__).resolve().parent / "openmimic_rollout.py"
TRIALS_FILE = PROJ / "openmimic_trials.json"
TRIAL_RESULTS = ("success", "fail")


def job_ckpt_rel(j):
    """롤아웃 작업 → 체크포인트 상대경로 (outputs 기준). 모르면 ''."""
    for a in j.get("argv") or []:
        if a.startswith("--policy.path="):
            p = Path(a.split("=", 1)[1])
            try:
                return p.resolve().relative_to(OUT_ROOT.resolve()).as_posix()     # 목록·모델 화면과 같은 '/' 키
            except ValueError:
                return ""
    return ""


def load_trials():
    t = load_json(TRIALS_FILE, {})
    # 예전 Windows 판이 '\' 로 저장한 키를 '/' 로 (Linux 키에는 '\' 가 없음)
    return {k.replace("\\", "/"): v for k, v in t.items()} if any("\\" in k for k in t) else t


def trial_summary(rel, trials=None):
    t = (trials if trials is not None else load_trials()).get(rel) or []
    ok = sum(1 for x in t if x.get("result") == "success")
    n = len(t)
    return {"n": n, "ok": ok, "fail": n - ok, "rate": round(100 * ok / n) if n else None}


def trial_label(rel, trials=None):
    s = trial_summary(rel, trials)
    return f" · 성공 {s['ok']}/{s['n']}" if s["n"] else ""


@app.get("/api/rollout/check")
def api_rollout_check(ckpt: str = ""):
    ck = ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    errs, warns = policy_fit(ckpt)
    return {"errors": errs, "warnings": warns, "needs_task": policy_needs_task(ckpt),
            "policy": load_json(ck / "config.json", {}).get("type", "?")}


@app.get("/api/rollout/status/{jid}")
def api_rollout_status(jid: str):
    if not safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    if j.get("kind") != "rollout":
        return JSONResponse({"error": "롤아웃 작업이 아닙니다"}, status_code=404)
    rel = job_ckpt_rel(j)
    trials = load_trials()
    mine = [x for x in trials.get(rel, []) if x.get("job") == jid]
    alive = job_alive(j)
    st = load_json(run_dir(jid) / "status.json", {})
    if not alive and st.get("phase") not in ("done", "error"):
        st["phase"] = "ended"           # 강제 종료 등으로 마지막 상태를 못 쓴 경우
    tail = log_tail(jid)
    hint = failure_hint(tail) if (not alive and st.get("phase") in ("error", "ended")) or st.get("phase") == "error" else ""
    return {"alive": alive, "status": st, "tail": tail, "ckpt": rel, "hint": hint,
            "engine": rollout_engine_label(j), "started": j.get("started"),
            "trials": {"run": {"n": len(mine), "ok": sum(1 for x in mine if x["result"] == "success")},
                       "ckpt": trial_summary(rel, trials)}}


@app.get("/api/runstream/{jid}/{cam}")
def api_runstream(jid: str, cam: str):
    if not safe_name(jid) or not safe_name(cam):
        return JSONResponse({"error": "잘못된 이름"}, status_code=400)
    return _mjpeg_from_files(jid, cam)


@app.post("/api/rollout/trial")
async def api_rollout_trial(req: Request):
    b = await jbody(req)
    jid, res = b.get("job", ""), b.get("result", "")
    if not safe_name(jid) or res not in TRIAL_RESULTS + ("undo",):
        return JSONResponse({"error": "잘못된 요청"}, status_code=400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    rel = job_ckpt_rel(j) if j.get("kind") == "rollout" else ""
    if not rel:
        return JSONResponse({"error": "체크포인트를 알 수 없는 작업"}, status_code=400)
    with META_LOCK:
        trials = load_trials()
        lst = trials.setdefault(rel, [])
        if res == "undo":
            idx = next((i for i in range(len(lst) - 1, -1, -1) if lst[i].get("job") == jid), None)
            if idx is None:
                return JSONResponse({"error": "이 실행에서 기록한 시도가 없습니다"}, status_code=400)
            lst.pop(idx)
        else:
            lst.append({"t": time.strftime("%F %T"), "result": res, "job": jid,
                        "engine": rollout_engine_label(j), "env": env_name()})
        save_json(TRIALS_FILE, trials)
    return {"ok": True, "ckpt": trial_summary(rel, trials)}


# IMPORTMAP_HTML · ARM3D_JS 는 파일 뒤쪽에 정의되므로 조립은 rollout_run_page() 에서 합니다
ROLLOUT_RUN_BODY = WEB.render("rollout_run_body.html")
ROLLOUT_RUN_JS = WEB.render("rollout_run.js")


def rollout_run_page(j):
    k3 = kind3d()
    views = {sd: (a.get("view") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}) for sd, a in ARM_CFGS.items()}
    ro = {"jid": j["id"], "fps": CFG["fps"], "sides": SIDES, "views": views, "k3": k3,
          "urdf_ok": (URDF_DIR / k3["urdf"][len("/urdf/"):]).exists()}
    return (CSS + nav_html("ro") + f"<script>const RO={js(ro)};</script>" + ROLLOUT_RUN_BODY + IMPORTMAP_HTML
            + '<script type="module">' + ARM3D_JS + ROLLOUT_RUN_JS + "</script>")


def rollout_engine_label(j):
    for a in j.get("argv") or []:
        if a.startswith("--ov.device="):
            prec = next((x.split("=", 1)[1] for x in j["argv"] if x.startswith("--ov.precision=")), "fp16")
            return f"OpenVINO · {a.split('=', 1)[1]} · {prec}"
    return "PyTorch"


@app.get("/rollout", response_class=HTMLResponse)
def rollout_page(job: str = "", ckpt: str = ""):
    ro = next((j for j in jobs_index() if j["kind"] == "rollout" and j["alive"]), None)
    if ro:
        return rollout_run_page(ro)
    if job and safe_name(job):
        j = load_json(JOB_DIR / f"{job}.json", {})
        if j.get("kind") == "rollout":
            return rollout_run_page(j)
    busy = exclusive_busy()
    busywarn = busy_warn_html(busy, "추론을 시작할") + setup_needed_html()
    pname, pr = active_project()
    mine = set(pr["models"]) if pr else set()
    ckpts = sorted(list_checkpoints(), key=lambda c: c.split("/checkpoints/")[0] not in mine)   # 안정 정렬
    ck_opts = ""
    trials = load_trials()
    for c in ckpts:
        rt = checkpoint_robot_type(c)
        bad = not robot_type_ok(rt)
        other = pname and c.split("/checkpoints/")[0] not in mine
        ck_opts += (f'<option value="{esc(c)}" {"disabled" if bad else ""} {"selected" if c == ckpt and not bad else ""}>{esc(c)}'
                    f'{" · " + esc(rt) + " — 모드 불일치" if bad else (" · " + esc(rt) if rt else "")}'
                    f'{" · 다른 프로젝트/미분류" if other else ""}{esc(ov_label(c))}{esc(trial_label(c, trials))}</option>')
    recent = [j for j in jobs_index() if j["kind"] == "rollout"][:6]
    recent_html = "".join(
        f'<tr><td><a href="/rollout?job={esc(j["id"])}" class=mono>{esc(j["id"])}</a></td>'
        f'<td class=mono>{esc(job_ckpt_rel(j).replace("/pretrained_model", ""))}</td><td>{esc(rollout_engine_label(j))}</td>'
        f'<td class=num>{sum(1 for x in trials.get(job_ckpt_rel(j), []) if x.get("job") == j["id"] and x["result"] == "success")}'
        f' / {sum(1 for x in trials.get(job_ckpt_rel(j), []) if x.get("job") == j["id"])}</td></tr>'
        for j in recent)
    recent_html = (f'<p class=eyebrow style="margin-top:22px">최근 실행</p><div class=card><table>'
                   f'<tr><th>작업</th><th>체크포인트</th><th>엔진</th><th class=num>성공 / 시도</th></tr>{recent_html}</table></div>'
                   if recent else "")
    ovd = ov_devices()
    fams = ov_families()
    eng_opts = '<option value=torch>PyTorch (기본)</option>'
    if ovd.get("ok"):
        for dev in OV_DEVICES:
            eng_opts += (f'<option value="ov:{dev}" {"" if dev in fams else "disabled"}>OpenVINO · {dev}'
                         f'{" — " + esc(fams[dev]) if dev in fams else " — 없음"}</option>')
    else:
        eng_opts += f'<option disabled>OpenVINO — {esc(ovd.get("error") or "사용 불가")} (Intel 기기 전용)</option>'
    empty = "" if ckpts else need_html("먼저 모델을 학습하세요", "실행할 체크포인트가 없습니다 — 학습 탭에서 학습하거나, "
                                       "모델 탭에서 다른 기기에서 내보낸 모델을 가져오세요.", "/train", "학습하러 가기")
    return WEB.render(
        "rollout.html",
        CSS=CSS,
        nav_html=nav_html('ro'),
        kind_label=esc(kind()["label"]),
        robot_line="양팔 " + kind()["cli"]["bi_follower"] if BIMANUAL else "한팔 " + kind()["cli"]["follower"],
        busywarn=busywarn,
        empty=empty,
        projline=f'<p class=muted>프로젝트 <b class=mono>{esc(pname)}</b> — 이 프로젝트의 모델이 위에 옵니다.</p>' if pname else '',
        ck_opts=ck_opts,
        eng_opts=eng_opts,
        task_value=esc(pr["task"] if pr and pr["task"] else CFG['default_task']),
        start_disabled='disabled' if not ckpts or not ports_configured() or busy else '',
        recent_html=recent_html,
        OV_JS=OV_JS)


@app.post("/api/rollout")
async def api_rollout(req: Request):
    busy = exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await jbody(req)
    rel = b.get("ckpt", "")
    ck = (OUT_ROOT / rel).resolve()
    if not rel or not _within(ck, OUT_ROOT) or not (ck / "config.json").is_file():
        return JSONResponse({"error": "체크포인트 없음 — 목록에서 고르세요"}, status_code=400)
    dur = _clamp_int(b.get("duration"), 60, 0, 86400)
    task = (b.get("task") or CFG["default_task"]).strip()
    rt = checkpoint_robot_type(rel)
    if not robot_type_ok(rt):
        return JSONResponse({"error": f"체크포인트는 {rt} 데이터로 학습됨 — 현재 모드({robot_name()})와 다릅니다"},
                            status_code=400)
    errs, _warns = policy_fit(rel)
    if errs:
        return JSONResponse({"error": " / ".join(errs)}, status_code=400)
    # 수집 시작과 같은 확인 — 팔로워 캘리브레이션 파일이 없으면 lerobot 이 처음부터 캘리브레이션하려다(입력 대기) 멈춥니다
    try:
        _need_ports("follower")
        if BIMANUAL:
            bimanual_base_id("follower")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/follower" for side, roles in calib_status().items()
               if not roles.get("follower", {}).get("ok")]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    if policy_needs_task(rel) and not bstr(b, "task"):
        return JSONResponse({"error": "이 정책은 태스크 설명(언어 지시)을 씁니다 — 태스크 설명을 넣으세요"}, status_code=400)
    miss = plugin_missing() if BIMANUAL else []
    if miss:
        # OpenMimic 자신은 plugins/ 를 직접 읽지만, lerobot CLI 는 설치된 패키지만 찾습니다
        return JSONResponse({"error": "양팔 OMX 플러그인이 설치돼 있지 않습니다 — 터미널에서: "
                                      "pip install --no-deps " + " ".join(f"-e plugins/{m}" for m in miss)},
                            status_code=400)
    engine = b.get("engine") or "torch"
    # 어느 엔진이든 openmimic_rollout.py 로 띄웁니다 — lerobot-rollout 을 그대로 돌리면서 실시간 화면용 상태를 씁니다
    mon = [sys.executable, str(ROLLOUT_PY), f"--openmimic.run_dir={RUN_DIR}/{{jid}}"]
    if engine == "torch":
        head = mon + ["--openmimic.engine=torch"]
    else:
        dev = engine[3:] if engine.startswith("ov:") else ""
        prec = b.get("precision") or "fp16"
        if dev not in OV_DEVICES or prec not in openmimic_ov.PRECISIONS:
            return JSONResponse({"error": "추론 엔진 값이 잘못됐습니다"}, status_code=400)
        st = openmimic_ov.status(ck)
        if st["state"] == "none":
            return JSONResponse({"error": "OpenVINO 변환이 없습니다 — 모델 탭에서 먼저 변환하세요"}, status_code=400)
        if st["state"] == "stale":
            return JSONResponse({"error": "변환 이후 체크포인트가 바뀌었습니다 — 모델 탭에서 다시 변환하세요"},
                                status_code=400)
        if prec not in st["precisions"]:
            return JSONResponse({"error": f"{prec} 변환본이 없습니다 — 변환 시 INT8 을 체크했는지 확인하세요"},
                                status_code=400)
        prob = ov_shape_problem(rel)
        if prob:
            return JSONResponse({"error": prob}, status_code=400)
        # 변환 때 이 장치·정밀도로 잰 결과가 PyTorch 와 다르면(정합성 실패) 팔을 움직이기 전에 막습니다.
        # 변환 때 없던 장치(측정 없음)는 그대로 둡니다 — 시작 로그의 대체 장치 안내를 봅니다.
        r = ((st.get("meta") or {}).get("results") or {}).get(prec, {}).get(dev) or {}
        if r.get("ok") is False:
            return JSONResponse({"error": f"{dev} · {prec}: 변환 때 컴파일 실패 ({r.get('error') or '-'}) — "
                                          "다른 장치·정밀도를 고르세요"}, status_code=400)
        if r.get("ok") and r.get("parity") is False:
            return JSONResponse({"error": f"{dev} · {prec}: 변환 때 PyTorch 와 결과가 크게 달랐습니다 "
                                          f"(최대오차 {r.get('max_abs_units', '?')} 관절 단위) — "
                                          "다른 장치·정밀도(FP16)를 고르거나 PyTorch 로 실행하세요"},
                                status_code=400)
        conv = busy_with(("ovconvert",))
        if conv:
            return JSONResponse({"error": f"{conv['id']} 변환 중 — 끝난 뒤 시작하세요"}, status_code=400)
        # 요청 장치가 없으면 openmimic_ov 가 NPU → GPU → CPU 순으로 대체하고 로그에 크게 알립니다
        head = mon + ["--openmimic.engine=ov", f"--ov.dir={openmimic_ov.ov_dir(ck)}",
                f"--ov.device={dev}", f"--ov.precision={prec}", f"--ov.fps={CFG['fps']}"]
    def _argv():
        return (head + [f"--policy.path={ck}"] + robot_cli_args()
                + ([f"--rename_map={json.dumps(rollout_rename_map(rel)[0])}"] if rollout_rename_map(rel)[0] else [])
                + ["--strategy.type=base", f"--duration={dur}", f"--task={cli_str(task)}",
                   f"--fps={CFG['fps']}"])
    try:
        # 스레드에서 — Windows 는 포트·카메라 해석이 장치 목록을 새로 읽느라 수 초 걸릴 수 있어 서버 전체가 멈추지 않게
        argv = await asyncio.to_thread(_argv)
    except (NotImplementedError, ValueError, OSError) as e:      # OSError: 포트·카메라를 지금 찾을 수 없음 (Windows)
        return JSONResponse({"error": str(e)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(power_preflight, ("follower",))
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = exclusive_busy()      # 점검하는 동안 제어 탭 등이 팔을 잡았으면 (수집 시작과 같은 재확인)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        jid = start_job("rollout", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "warn": pwarn}


# ----------------------------- 에피소드 재생 (replay) -----------------------------
# 데이터셋 에피소드의 action 을 팔로워로 다시 보냅니다 — 실행기(openmimic_rollout.py --openmimic.mode=replay)가
# 연결 순서·서보 감시·천천히 접근/복귀·E-STOP 을 맡습니다. 롤아웃과 같은 시작 전 점검(캘리브레이션·전원)을 거칩니다.
def _replay_check(ds, ep):
    """(에피소드 수, 오류) — 팔을 움직이기 전에 거를 수 있는 것."""
    if not safe_name(ds) or not (DATA_ROOT / ds / "meta/info.json").is_file():
        return 0, "데이터셋 없음"
    info = load_json(DATA_ROOT / ds / "meta/info.json", {})
    n = int(info.get("total_episodes") or 0)
    if not isinstance(ep, int) or isinstance(ep, bool) or not 0 <= ep < n:
        return n, f"에피소드 번호가 범위 밖입니다 (0~{n - 1})"
    rt = info.get("robot_type", "")
    if not robot_type_ok(rt):
        return n, f"이 데이터셋은 {rt} 로 수집됨 — 현재 모드({robot_name()})와 다릅니다"
    act = (info.get("features") or {}).get("action") or {}
    want = len(CTL_JOINTS) * len(SIDES)
    if list(act.get("shape") or []) != [want]:
        return n, f"데이터셋 관절 수 {(act.get('shape') or ['?'])[0]}개 ≠ 지금 구성 {want}개 ({'양팔' if BIMANUAL else '한팔'})"
    return n, ""


@app.post("/api/replay")
async def api_replay(req: Request):
    busy = exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await jbody(req)
    ds, ep = bstr(b, "ds"), b.get("ep")
    _, err = _replay_check(ds, ep)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    speed = b.get("speed", 1.0)
    if speed not in (0.25, 0.5, 1, 1.0):
        return JSONResponse({"error": "속도는 0.25 · 0.5 · 1 중 하나"}, status_code=400)
    try:
        _need_ports("follower")
        if BIMANUAL:
            bimanual_base_id("follower")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/follower" for side, roles in calib_status().items()
               if not roles.get("follower", {}).get("ok")]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    miss = plugin_missing() if BIMANUAL else []
    if miss:
        return JSONResponse({"error": "양팔 OMX 플러그인이 설치돼 있지 않습니다 — 터미널에서: "
                                      "pip install --no-deps " + " ".join(f"-e plugins/{m}" for m in miss)},
                            status_code=400)

    def _argv():
        return ([sys.executable, str(ROLLOUT_PY), f"--openmimic.run_dir={RUN_DIR}/{{jid}}",
                 "--openmimic.mode=replay", f"--openmimic.speed={float(speed)}"]
                + robot_cli_args(cameras=False)
                + [f"--dataset.repo_id=local/{ds}", f"--dataset.root={DATA_ROOT / ds}", f"--dataset.episode={ep}"])
    try:
        argv = await asyncio.to_thread(_argv)
    except (NotImplementedError, ValueError, OSError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(power_preflight, ("follower",))
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        jid = start_job("replay", argv)
    except JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "warn": pwarn}


def _replay_job(jid):
    if not safe_name(jid):
        return None
    j = load_json(JOB_DIR / f"{jid}.json", {})
    return j if j.get("kind") == "replay" else None


@app.get("/api/replay/status")
def api_replay_status(jid: str = ""):
    """jid 를 비우면 돌고 있는 재생 작업 (다른 브라우저·새로 고침 뒤에도 이어서 보도록)."""
    if not jid:
        j = next((x for x in jobs_index() if x["kind"] == "replay" and x["alive"]), None)
        if j is None:
            return {"alive": False, "job": ""}
        jid = j["id"]
    j = _replay_job(jid)
    if j is None:
        return JSONResponse({"error": "재생 작업이 아닙니다"}, status_code=404)
    alive = job_alive(j)
    st = load_json(run_dir(jid) / "status.json", {})
    if not alive and st.get("phase") not in ("done", "error"):
        st["phase"] = "ended"
    argv = j.get("argv") or []
    arg = lambda k: next((a.split("=", 1)[1] for a in argv if a.startswith(k + "=")), "")    # noqa: E731
    tail = log_tail(jid)
    hint = failure_hint(tail) if not alive and st.get("phase") in ("error", "ended") else ""
    return {"alive": alive, "job": jid, "status": st, "ds": arg("--dataset.repo_id")[len("local/"):],
            "ep": arg("--dataset.episode"), "tail": tail[-1500:], "hint": hint}


@app.post("/api/replay/estop/{jid}")
def api_replay_estop(jid: str):
    """복귀 없이 곧바로 토크 해제 — 실행기가 매 프레임 cmd 파일을 봅니다 (신호는 '중지' = 시작 자세 복귀)."""
    j = _replay_job(jid)
    if j is None or not job_alive(j):
        return JSONResponse({"error": "돌고 있는 재생 작업이 없습니다"}, status_code=400)
    with open(run_dir(jid) / "cmd", "a", encoding="utf-8") as f:
        f.write("estop\n")
    return {"ok": True}


@app.post("/api/delete_checkpoint")
async def api_delete_checkpoint(req: Request):
    b = await jbody(req)
    rel = b.get("rel", "")
    scope = b.get("scope", "step")
    if "/checkpoints/" not in rel:
        return JSONResponse({"error": "체크포인트 경로 아님"}, status_code=400)
    run = rel.split("/checkpoints/")[0]
    run_path = os.path.realpath(OUT_ROOT / run)

    def uses_run(j):
        # 학습(--output_dir)·추론(--policy.path) 인자를 실제 경로로 비교 (act_x 가 act_x_2 에 걸리지 않게)
        for a in j.get("argv") or (j.get("cmd") or "").split():
            k, sep, v = a.partition("=")
            if k in ("--output_dir", "--policy.path", "--ckpt") and v:
                rv = os.path.realpath(v)
                if rv == run_path or rv.startswith(run_path + os.sep):
                    return True
        return False
    for j in jobs_index():
        if j["alive"] and uses_run(j):
            return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 출력을 사용 중"}, status_code=400)
    if scope == "run":
        raw = OUT_ROOT / run
    else:
        step = rel.split("/checkpoints/")[1].split("/")[0]
        if not safe_name(step):      # '' · '..' 이면 checkpoints 폴더나 실행 전체를 가리킵니다
            return JSONResponse({"error": "체크포인트 경로 아님"}, status_code=400)
        if step == "last":
            return JSONResponse({"error": "last는 심볼릭 링크 — 숫자 체크포인트를 선택하세요"}, status_code=400)
        raw = OUT_ROOT / run / "checkpoints" / step
    if P.is_link(raw):
        return JSONResponse({"error": "심볼릭 링크는 삭제하지 않음"}, status_code=400)
    target = raw.resolve()
    # rel='/checkpoints/x' 처럼 run 이 비면 target 이 outputs 자체가 됩니다 — 반드시 막습니다
    if (not run.strip("/") or not _within(target, OUT_ROOT) or target == OUT_ROOT.resolve()
            or not target.exists()):
        return JSONResponse({"error": "대상 없음"}, status_code=400)
    try:
        await asyncio.to_thread(P.remove_dir, target)     # 수 GB 면 수 초 — 이벤트 루프(E-STOP 포함)를 막지 않게
    except OSError as e:      # Windows: 다른 프로그램(탐색기·변환 중 등)이 파일을 열고 있으면 실패 — 아무것도 지우지 않음
        return JSONResponse({"error": f"지우지 못했습니다 — 이 폴더의 파일을 연 프로그램을 닫고 다시 하세요 ({e})"},
                            status_code=400)
    if scope == "run":
        assign_to_project("models", run, "")
    return {"ok": True}


# ----------------------------- 페이지: Control (수동 제어) --------------------
@app.get("/control", response_class=HTMLResponse)
def control_page():
    busy = robot_busy(control=False)
    if busy:
        return f"""{CSS}{nav_html('ct')}<div class=wrap>
        <p class=eyebrow>수동 제어</p><h2>제어</h2>
        {busy_warn_html(busy, "수동 제어를 쓸", scope="control")}</div>"""
    if not ports_configured():
        return f"""{CSS}{nav_html('ct')}<div class=wrap>
        <p class=eyebrow>수동 제어</p><h2>제어</h2>
        {setup_needed_html()}</div>"""
    missing = [f"{sd} {role}" if BIMANUAL else role
               for sd, roles in calib_status().items() for role, c in roles.items() if not c["ok"]]
    if missing:
        return f"""{CSS}{nav_html('ct')}<div class=wrap>
        <p class=eyebrow>수동 제어</p><h2>제어</h2>
        {need_html("먼저 캘리브레이션을 하세요", f"캘리브레이션 파일이 없는 팔이 있습니다 ({esc(', '.join(missing))}) — "
                   "셋업 마법사에서 이어서 하면 됩니다.", "/setup/wizard", "셋업 마법사로")}</div>"""
    cam_panels = "".join(
        f'<div class=cw><span class=cl>{esc(n)}</span><img id="cam_{esc(n)}"></div>'
        for n in CAM_SPECS)
    if not CAM_SPECS:
        cam_panels = ""
    # f-string 표현식 안에서는 {{ 가 이스케이프가 아니라 실제 중괄호라 집합이 됩니다.
    # dict 리터럴은 f-string 밖에서 만들어야 합니다.
    views_js = js({sd: (a.get("view") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
                   for sd, a in ARM_CFGS.items()})
    arm_panels = "".join(
        f'<div class=armbox data-side="{esc(s)}">'
        f'{"<div class=armhead>" + esc(s) + "</div>" if BIMANUAL else ""}'
        f'<div class=sliders id="sl_{esc(s)}"></div></div>'
        for s in SIDES)
    return WEB.render(
        "control.html",
        CSS=CSS,
        nav_html=nav_html('ct'),
        arm_panels=arm_panels,
        MAX_STEP_DEG=MAX_STEP_DEG,
        cam_panels=cam_panels,
        URDF_DIR=esc(URDF_DIR),
        urdf_path=esc(kind()["urdf"]),
        joints=js(CTL_JOINTS),
        sides=js(SIDES),
        views_js=views_js,
        k3_js=js(kind3d()),
        cams=js(list(CAM_SPECS)))


@app.get("/api/ctlstate")
def api_ctlstate():
    return {"connected": any_arm_connected(),
            "torque": all(a.torque for a in ARMS.values()) and any_arm_connected(),
            "sides": SIDES,
            "cams": list(CAM_SPECS),
            "urdf": (URDF_DIR / kind()["urdf"]).exists()}


def track_limit(n):
    """'안 따라옴' 오차 기준 — 각도는 °, OMX 단위(-100~100)는 °로 환산, 그리퍼는 0~100."""
    return TRACK_WARN_DEG if n == "gripper" else TRACK_WARN_DEG / kind()["deg_per_unit"]


def _arms_state():
    out = {}
    for s, a in ARMS.items():
        hot = [n for n, t in a.temp.items() if t >= TEMP_WARN_C]
        now = time.monotonic()
        # STUCK_HOLD_S 동안 계속 벌어진 관절만. 그리퍼는 물체를 쥐면 명령보다 덜 닫히는 게 정상이라,
        # 서보가 과부하 보호로 토크를 뺀 경우(Torque_Enable=0)만 알립니다
        stuck = ([n for n, t in list(a.track_since.items())
                  if now - t >= STUCK_HOLD_S and (n != "gripper" or a.ten.get(n) == 0)]
                 if a.torque else [])
        diag = {}
        for n in stuck:
            te, ld = a.ten.get(n), a.load.get(n)
            if te == 0:
                why = "서보가 토크를 뺐습니다 (과부하 보호) — 토크를 껐다 다시 켜 보고, 안 풀리면 전원 재투입"
            elif te == 1 and ld is not None and abs(ld) > 200:
                why = f"토크는 켜져 있는데 부하 {abs(ld)} — 기계적으로 막혀 버티는 중 (과열 위험)"
            elif te == 1:
                why = f"토크 ON, 부하 {abs(ld) if ld is not None else '?'} — 서보가 명령을 안 받음"
            else:
                why = "상태를 읽지 못함"
            diag[n] = {"torque_enable": te, "load": ld, "temp": a.temp.get(n), "why": why}
        out[s] = {"actual": a.actual, "target": a.target, "limits": a.limits,
                  "track": a.track, "temp": a.temp, "hot": hot, "stuck": stuck,
                  "diag": diag, "health": a.guard.state() if a.guard else None, "health_stop": a.health_stop,
                  "power_warn": a.power_warn + LEADERS[s].power_warn if s in LEADERS else a.power_warn,
                  "maxtemp": max(a.temp.values()) if a.temp else None,
                  "torque": a.torque, "follow": a.follow}
    return out


@app.websocket("/ws/control")
async def ws_control(sock: WebSocket):
    global CTL_OWNER
    await sock.accept()
    if lang_of(sock.cookies) == "en":
        _send = sock.send_text

        async def _send_en(t):          # json.dumps 기본값은 한글을 \uXXXX 로 내보내므로 풀어서 바꿉니다
            await _send(to_en_json(t))

        sock.send_text = _send_en
    if not ws_authed(sock):
        msg = ("다른 사이트에서 온 연결은 받지 않습니다" if not _same_origin(sock.headers)
               else "인증 필요 — 페이지를 새로고침하세요")
        await sock.send_text(json.dumps({"type": "init", "error": msg}))
        await sock.close()
        return
    # 시작 요청들(포트 점검·캘리브레이션·확인 등)과 같은 관문을 지나야 — 그쪽이 포트를 여는 중에 제어 탭이 같은 포트를 열지 않게
    async with _START_GATE:
        busy_msg, code = "", ""
        if (busy_with(ARM_JOB_KINDS) or WATCH.on or CALIB.active or MOTORSETUP.active
                or ARMCHECK.active or VERIFY.active):
            busy_msg = "수집·실행·셋업·캘리브레이션 중 — 제어 불가"
        elif CTL_OWNER is not None:
            busy_msg, code = "다른 브라우저가 제어 중입니다", "owner"
        else:
            CTL_OWNER = sock
    if busy_msg:
        await sock.send_text(json.dumps({"type": "init", "error": busy_msg, "code": code}))
        await sock.close()
        return
    # 정리(_cleanup)가 연결 도중 실패해도 돌 수 있게 미리 만들어 둡니다 — 없으면 NameError 로 팔·카메라 해제를 건너뜁니다
    stop = {"n": 0}
    cmd_pool = None
    try:
        try:
            for arm in ARMS.values():
                if not arm.connected:
                    await asyncio.to_thread(arm.connect)
        except Exception as e:
            for arm in ARMS.values():
                await asyncio.to_thread(arm.disconnect)
            await sock.send_text(json.dumps({"type": "init", "error": f"팔 연결 실패: {e}"}))
            return

        await asyncio.to_thread(CAMS.open)
        await sock.send_text(json.dumps({
            "type": "init", "arms": _arms_state(),
            "cams": list(CAMS.cams),      # 실제로 열린 카메라만
            "cam_errors": dict(CAMS.errors),
        }))

        synced = False   # 토크 토글 직후 슬라이더 동기화 신호 1회
        # E-STOP 은 줄 서지 않습니다. 토크·팔로우 명령은 전용 스레드 하나에서 차례로 돌리고(리더 연결은 수 초 걸릴 수 있음)
        # 그동안에도 메시지를 계속 읽어, E-STOP 이 오면 바로 처리합니다. stop["n"] 은 E-STOP(또는 탭 종료) 횟수 —
        # 진행 중이던 토크 켜기·팔로우 켜기는 이 값이 바뀌었으면 더 켜지 않습니다(팔 잠금 안에서 확인).
        cmd_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ctl-cmd")
        cmd_futs = set()

        def _alive(n0):
            return lambda: stop["n"] == n0

        def _set_torque_all(on, n0=None):
            # 팔마다 따로 — 한 팔이 실패해도 나머지 팔은 반드시 처리합니다
            errs = []
            for a in ARMS.values():
                if on and n0 is not None and stop["n"] != n0:
                    break
                try:
                    a.set_torque(on, allow=_alive(n0) if on and n0 is not None else None)
                except Exception as e:
                    errs.append(f"{a.side}: {e}")
            if errs:
                raise RuntimeError(" / ".join(errs))

        def _torque_off_parallel():
            # 팔마다 스레드 — 전원이 빠진 팔(쓰기 재시도로 수 초)이 다른 팔의 토크 해제를 늦추지 않게
            errs = []

            def off(a):
                try:
                    a.set_torque(False)
                except Exception as e:
                    errs.append(f"{a.side}: {e}")
            ths = [threading.Thread(target=off, args=(a,), daemon=True) for a in ARMS.values()]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            return errs

        def _estop():
            # 팔로워 토크부터 끕니다. 리더 정리는 그다음 (전원 없는 리더는 응답 대기로 늦어질 수 있음)
            for a in ARMS.values():
                a.follow = False
            errs = _torque_off_parallel()
            _leaders_off()
            if errs:
                raise RuntimeError(" / ".join(errs))

        def _leaders_off():
            for side, ldr in LEADERS.items():
                ARMS[side].follow = False
                ldr.disconnect()

        def _follow_on(n0):
            for side, ldr in LEADERS.items():
                if stop["n"] != n0:
                    return
                if not ldr.connected:
                    ldr.connect()
                arm = ARMS[side]
                if not arm.torque:
                    arm.set_torque(True, allow=_alive(n0))
                with arm.lock:
                    # 서보 감시가 멈춘 동안(과열·전압 강하·보호 비트)은 팔로우를 다시 켜지 않습니다 — 조건이 풀리면 감시가 비웁니다
                    if arm.health_stop:
                        raise RuntimeError(f"서보 상태 이상으로 멈춘 상태라 팔로우를 켜지 않습니다: {arm.health_stop}")
                    if stop["n"] == n0 and arm.torque:
                        arm.follow = True

        for side, arm in ARMS.items():
            arm.start_loop(LEADERS[side])

        # 토크·팔로우 버튼 실패 문구 — 팔 루프가 매 주기 a.err 를 지우므로 따로 잡아 두고 몇 초 보여 줍니다
        note = {"m": "", "t": -1e9}

        def _note(e):
            note.update(m=str(e), t=time.monotonic())

        def _run_cmd(kind_, on, n0):
            nonlocal synced
            try:
                if kind_ == "torque":
                    _set_torque_all(on, n0)
                elif on:
                    _follow_on(n0)
                else:
                    _leaders_off()
                synced = True
            except Exception as e:
                _note(e)
                if kind_ == "follow" and on:
                    try:
                        _leaders_off()
                    except Exception:
                        pass

        async def rx():
            async for msg in sock.iter_text():
                try:
                    d = json.loads(msg)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                kind = d.get("type")
                try:
                    if kind == "target":
                        arm = ARMS.get(d.get("side")) if isinstance(d.get("side"), str) else None
                        js_ = d.get("joints")
                        if arm and arm.health_stop:
                            continue                   # 서보 상태 이상으로 멈춘 동안은 슬라이더 명령을 받지 않음
                        if arm and isinstance(js_, dict):
                            for k, v in js_.items():
                                if k in CTL_JOINTS:
                                    try:
                                        arm.target[k] = float(v)
                                    except (TypeError, ValueError):
                                        pass
                    elif kind == "estop":
                        stop["n"] += 1
                        for a in ARMS.values():
                            a.follow = False           # 스레드를 기다리기 전에 팔로우부터 멈춤
                        try:
                            await asyncio.to_thread(_estop)
                        except Exception as e:
                            _note(e)
                    elif kind in ("torque", "follow"):
                        f = cmd_pool.submit(_run_cmd, kind, bool(d.get("on")), stop["n"])
                        cmd_futs.add(f)
                        f.add_done_callback(cmd_futs.discard)
                except Exception as e:                 # 한 메시지의 오류로 명령 수신이 멈추면 E-STOP 도 안 들어갑니다
                    _note(e)

        rx_task = asyncio.create_task(rx())
        try:
            while True:
                if rx_task.done():         # 연결이 끊겼거나 수신이 멈춤 — 정리로 넘어갑니다
                    break
                t0 = time.monotonic()
                # 양팔이면 어느 팔에서 난 오류인지 앞에 붙입니다 (한쪽만 안 될 때 원인을 가리기 쉽게)
                err = " / ".join((f"{a.side}: {a.err}" if BIMANUAL else a.err) for a in ARMS.values() if a.err)
                if not err and t0 - note["t"] < NOTE_HOLD_S:
                    err = note["m"]
                await sock.send_text(json.dumps({
                    "type": "state", "arms": _arms_state(),
                    # 양팔에서 한 팔만 켜지는 경우가 있어(한쪽 토크 켜기 실패 등) '하나라도 켜짐' 으로 보내고,
                    # 팔별 상태(arms[*].torque/follow)로 꺼진 팔을 따로 알립니다
                    "torque": any(a.torque for a in ARMS.values()),
                    "follow": any(a.follow for a in ARMS.values()),
                    "synced": synced, "err": err,
                }))
                synced = False
                await asyncio.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.monotonic() - t0)))
        finally:
            rx_task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        def _cleanup():
            global CTL_OWNER
            try:
                stop["n"] += 1            # 진행 중인 토크·팔로우 켜기가 더 켜지 않게
                for arm in ARMS.values():
                    arm.follow = False
                for arm in ARMS.values():
                    arm.stop_loop()
                for arm in ARMS.values():
                    arm.disconnect()      # 토크 해제 + 시리얼 해제 (팔로워 먼저 — 카메라 정리보다도 먼저)
                if cmd_pool is not None:
                    cmd_pool.shutdown(wait=True)   # 진행 중이던 리더 연결이 끝난 뒤에 리더를 닫아야 포트가 남지 않습니다
                for ldr in LEADERS.values():
                    ldr.disconnect()
                CAMS.close()              # 탭 이탈 = 카메라 해제
            finally:
                CTL_OWNER = None          # 정리가 끝난 뒤에야 다른 작업이 포트를 잡을 수 있습니다
        # 시리얼 재시도·스레드 join 이 이벤트 루프를 몇 초씩 막지 않도록 스레드에서 돌립니다.
        # run_in_executor 는 부르는 즉시 스레드가 시작되므로, 이 태스크가 취소돼도(서버 종료 등) 정리는 끝까지 갑니다.
        fut = asyncio.get_running_loop().run_in_executor(None, _cleanup)
        await asyncio.shield(fut)


# Control 카메라 MJPEG 스트림
def _mjpeg_from_files(jid, cam):
    """record worker 가 RUN_DIR 에 떨어뜨리는 JPEG 을 mtime 이 바뀔 때마다 흘려보냅니다."""
    boundary = b"--frame"
    f = run_dir(jid) / f"cam_{cam}.jpg"
    jf = JOB_DIR / f"{jid}.json"

    def gen():
        last_m, last_sent = 0.0, 0.0
        idle = 0
        while True:
            try:
                m = f.stat().st_mtime
            except OSError:
                m = 0.0
            now = time.monotonic()
            if m and (m != last_m or now - last_sent > 1.0):
                try:
                    data = f.read_bytes()
                except OSError:
                    data = b""
                if data:
                    last_m, last_sent = m, now
                    yield (boundary + b"\r\nContent-Type: image/jpeg\r\n"
                           + f"Content-Length: {len(data)}\r\n\r\n".encode() + data + b"\r\n")
            idle += 1
            if idle % 20 == 0 and not job_alive(load_json(jf, {})):
                break
            time.sleep(1.0 / PREVIEW_FPS)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stream/{cam}")
def stream_cam(cam: str):
    if not CAMS.on:
        rec = next((j for j in jobs_index() if j["kind"] == "record" and j["alive"]), None)
        if rec and (cam in CAM_SPECS or safe_name(cam)):
            return _mjpeg_from_files(rec["id"], cam)
        return JSONResponse({"error": "카메라 미가동 (제어 탭 또는 수집 중에만 스트리밍)"}, status_code=503)
    if cam not in CAM_SPECS:
        return JSONResponse({"error": "unknown camera"}, status_code=404)
    boundary = b"--frame"

    def gen():
        last, last_sent = None, 0.0
        while CAMS.on:
            f = CAMS.frames.get(cam)
            now = time.monotonic()
            # 새 프레임이면 보내고, 카메라가 멈춰도 1초마다 한 번은 재전송해
            # 브라우저가 연결을 끊지 않게 합니다.
            if f is not None and (f is not last or now - last_sent > 1.0):
                last, last_sent = f, now
                yield (boundary + b"\r\nContent-Type: image/jpeg\r\n"
                       + f"Content-Length: {len(f)}\r\n\r\n".encode() + f + b"\r\n")
            time.sleep(1.0 / CTL_STREAM_FPS)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# URDF 정적 서빙
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"     # three.js · urdf-loader · Chart.js 사본 — 인터넷 없이 3D·그래프


@app.get("/vendor/{rest:path}")
def serve_vendor(rest: str):
    p = (VENDOR_DIR / rest).resolve()
    if not _within(p, VENDOR_DIR) or not p.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    # Windows 의 mimetypes 는 레지스트리를 따라 .js 를 text/plain 으로 줄 수 있는데, 그러면 브라우저가 ES 모듈을 거부합니다
    mt = "text/javascript" if p.suffix == ".js" else None
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/urdf/{rest:path}")
def serve_urdf(rest: str):
    p = (URDF_DIR / rest).resolve()
    if not _within(p, URDF_DIR) or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


# ----------------------------- 페이지: Setup (포트/카메라) --------------------
def calib_status():
    """설정된 id 별 캘리브레이션 파일 존재 여부 (지금 기종 폴더 기준)."""
    out = {}
    for side, arm in ARM_CFGS.items():
        out[side] = {}
        for role in ("follower", "leader"):
            f = calib_file(role, arm[f"{role}_id"])
            out[side][role] = {"id": arm[f"{role}_id"], "path": str(f), "ok": f.is_file()}
    return out


def _validate_cam(name, spec, seen):
    if not safe_name(name):
        return f"카메라 이름은 영문/숫자/._- 만: {name!r}"
    if name in seen:
        return f"카메라 이름 중복: {name}"
    seen.add(name)
    if not isinstance(spec, dict):
        return f"카메라 {name} 형식 오류"
    idx = spec.get("index_or_path")
    if isinstance(idx, str):
        if not P.camera_path_ok(idx):
            return f"카메라 {name} 경로는 {P.camera_path_hint()}"
    elif not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
        return f"카메라 {name} 인덱스가 잘못됨"
    for k, lo, hi in (("width", 32, 8192), ("height", 32, 8192), ("fps", 1, 240)):
        v = spec.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            return f"카메라 {name} 의 {k} 값이 잘못됨"
    if spec.get("fourcc") not in (None, "", *CAM_FOURCCS):
        return f"카메라 {name} 의 FOURCC 는 {', '.join(CAM_FOURCCS)} 중 하나"
    r = spec.get("rotation", 0)
    if isinstance(r, bool) or r not in CAM_ROTATIONS:
        return f"카메라 {name} 의 회전은 0, 90, 180, -90 중 하나"
    return None


# 카메라 픽셀 형식. USB 카메라 여러 대를 한 허브에 꽂으면 YUYV(무압축)는 대역폭이 모자라 프레임이 끊깁니다 —
# 그때 MJPG 로 바꾸면 됩니다. 비우면 드라이버 기본값(lerobot 자동).
CAM_FOURCCS = ("MJPG", "YUYV")


def cam_fourcc(spec):
    f = (spec or {}).get("fourcc") or None
    return f if f in CAM_FOURCCS else None


def cam_fourcc_kw(spec):
    """정했을 때만 넘깁니다 — 지정 안 한 카메라는 예전과 똑같이 만들어집니다."""
    f = cam_fourcc(spec)
    return {"fourcc": f} if f else {}


# 카메라 회전 — lerobot Cv2Rotation 값 그대로 (90 = 시계 방향, -90 = 반시계). 설정의 width/height 는 카메라가 내는 원본 해상도이고,
# lerobot 의 width/height 는 회전 '뒤' 크기라 90°/270° 면 바꿔서 넘깁니다 (안 바꾸면 lerobot 이 세로 해상도로 카메라를 열려다 실패).
CAM_ROTATIONS = (0, 90, 180, -90)


def cam_rotation(spec):
    r = (spec or {}).get("rotation", 0)
    return r if r in CAM_ROTATIONS and not isinstance(r, bool) else 0


def cam_out_wh(spec):
    """회전 뒤 영상 크기 (w, h) — 데이터셋·정책 입력에 들어가는 크기."""
    w, h = int(spec["width"]), int(spec["height"])
    return (h, w) if cam_rotation(spec) in (90, -90) else (w, h)


def cam_size_kw(spec):
    """lerobot OpenCVCameraConfig 의 width·height(회전 뒤)와 rotation. 회전이 없으면 예전과 똑같은 인자."""
    w, h = cam_out_wh(spec)
    r = cam_rotation(spec)
    return {"width": w, "height": h, **({"rotation": r} if r else {})}


def cam_backend_kw(backend):
    """OpenCV 백엔드는 정해진 플랫폼(Windows: DirectShow)에서만 넘깁니다 — Linux 는 지정하지 않음 (예전과 같음)."""
    return {"backend": backend} if backend is not None else {}


def validate_config(cfg):
    """저장 전 검증. 문제가 있으면 메시지를, 없으면 None 을 반환합니다."""
    if not isinstance(cfg, dict):
        return "설정 형식 오류"
    mode = cfg.get("mode")
    if mode not in ("single", "bimanual"):
        return "mode 는 single 또는 bimanual"
    if cfg.get("robot", DEFAULT_ROBOT) not in ROBOT_KINDS:
        return f"robot 은 {' / '.join(ROBOT_KINDS)} 중 하나"
    arms = cfg.get("arms")
    want = 2 if mode == "bimanual" else 1
    if not isinstance(arms, list) or len(arms) != want:
        return f"mode={mode} 인데 arms 가 {len(arms) if isinstance(arms, list) else '?'}개입니다 (필요: {want})"
    sides = [a.get("side") for a in arms if isinstance(a, dict)]
    expect = {"main"} if want == 1 else {"left", "right"}
    if set(sides) != expect or len(set(sides)) != want:
        return f"mode={mode} 의 side 는 {sorted(expect)} 여야 합니다"
    if mode == "bimanual":
        try:
            by_side = {a.get("side"): a for a in arms}
            bimanual_base_id("follower", by_side)
            bimanual_base_id("leader", by_side)
        except (KeyError, TypeError, AttributeError):
            return "양팔 id 형식 오류"
        except ValueError as e:
            return str(e)
    seen_ports, cam_names, calib_ids, raw_arm_cams = {}, set(), {}, set()
    for arm in arms:
        if not isinstance(arm, dict):
            return "arms 원소 형식 오류"
        side = arm.get("side", "")
        if not safe_name(side):
            return f"side 이름이 잘못됨: {side!r}"
        for role in ("follower", "leader"):
            cid = arm.get(f"{role}_id", "")
            if not safe_name(cid):
                return f"{side}/{role} id 는 영문/숫자/._- 만"
            key = (role, cid)
            if key in calib_ids:
                return f"{role} id 중복: {cid} — 캘리브레이션 파일이 겹칩니다"
            calib_ids[key] = side
            port = (arm.get(f"{role}_port") or "").strip()
            if not port:
                continue
            if not serial_path_ok(port):
                return f"{side}/{role} {P.serial_port_hint()}: {port}"
            real = P.port_key(port)
            if real in seen_ports:
                return f"같은 포트를 두 곳에 지정했습니다: {port} ({seen_ports[real]} 와 중복)"
            seen_ports[real] = f"{side}/{role}"
        v = arm.get("view") or {}
        for k, lim in (("x", 2.0), ("y", 2.0), ("yaw_deg", 360.0)):
            val = v.get(k, 0)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or abs(float(val)) > lim:
                return f"{side} 3D 배치 {k} 값이 범위를 벗어났습니다 (±{lim:g})"
        # 양팔에서는 팔 카메라 이름에 side 접두사가 붙으므로 팔끼리 같은 이름(wrist)이 허용됩니다
        arm_cam_names = set()
        for name, spec in (arm.get("cameras") or {}).items():
            err = _validate_cam(name, spec, arm_cam_names)
            if err:
                return err
            raw_arm_cams.add(name)
            full = f"{side}_{name}" if len(arms) > 1 else name
            if full in cam_names:
                return f"카메라 이름 충돌: {full}"
            cam_names.add(full)
    for name, spec in (cfg.get("cameras") or {}).items():
        err = _validate_cam(name, spec, set())
        if err:
            return err
        if name in cam_names:
            return f"공용 카메라 이름이 팔 카메라와 충돌: {name}"
        # BiSOFollower 는 공용 카메라를 왼팔이 같이 엽니다 — 팔 카메라 원래 이름(wrist)과 같으면 거부됩니다
        if mode == "bimanual" and name in raw_arm_cams:
            return f"공용 카메라 이름 {name} 이 팔 카메라 이름과 같습니다 — lerobot 양팔 규칙상 쓸 수 없습니다"
        cam_names.add(name)
    try:
        if not 1 <= int(cfg.get("fps", 30)) <= 120:
            raise ValueError
    except (TypeError, ValueError):
        return "fps 는 1~120"
    mrt = cfg.get("max_relative_target")
    if mrt is not None and not (isinstance(mrt, (int, float)) and not isinstance(mrt, bool)
                                and 0 < float(mrt) <= 180):
        return "max_relative_target 은 비우거나 0~180 사이의 수"
    return None


@app.get("/setup", response_class=HTMLResponse)
def setup_page():
    return CSS + nav_html("st") + SETUP_HTML


@app.get("/api/setup/state")
def api_setup_state():
    busy = robot_busy()
    return {"config": CFG, "ports": list_serial_ports(), "calib": calib_status(),
            "busy": f"{busy['id']} 실행 중" if busy else "", "platform": P.platform_name()}


@app.get("/api/setup/ports")
def api_setup_ports():
    return {"ports": list_serial_ports()}


@app.get("/api/setup/cameras")
def api_setup_cameras():
    # 제어 탭은 팔을 먼저 연결하고(약 1초) 카메라를 엽니다 — 그 사이(CTL_OWNER 만 잡힌 상태)에 스캔이 카메라를 잡으면 제어 탭이 못 엽니다
    if CAMS.on or CTL_OWNER is not None or busy_with(ARM_JOB_KINDS):
        return JSONResponse({"error": "카메라 사용 중 — 제어 탭·수집·실행을 먼저 종료하세요"}, status_code=400)
    return {"cameras": list_video_devices()}


@app.post("/api/setup/probe")
async def api_setup_probe(req: Request):
    b = await jbody(req)
    port = bstr(b, "port")
    if not serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    if WATCH.on:
        return JSONResponse({"error": "포트 감시 중에는 probe 불가 — 감시를 먼저 중지하세요"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        return await asyncio.to_thread(probe_port, port, bool(b.get("full")))
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)


@app.post("/api/setup/watch")
async def api_setup_watch_start(req: Request):
    b = await jbody(req)
    ports = [p for p in (b.get("ports") or []) if serial_path_ok(p)]
    if not ports:
        return JSONResponse({"error": "감시할 포트가 없습니다"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    await asyncio.to_thread(WATCH.start, ports[:8])
    return {"ok": True, "ports": ports[:8]}


@app.get("/api/setup/watch")
def api_setup_watch_state():
    return {"on": WATCH.on, "state": WATCH.state}


@app.post("/api/setup/watch/stop")
async def api_setup_watch_stop():
    await asyncio.to_thread(WATCH.stop)
    return {"ok": True}


@app.get("/api/setup/camsnap")
def api_camsnap(dev: str):
    jpg = CAM_SNAPS.get(_snap_key(dev))
    if not jpg:
        return JSONResponse({"error": "스냅샷 없음 — 카메라 스캔을 먼저 하세요"}, status_code=404)
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/setup/motors")
def api_motors_state():
    return MOTORSETUP.state()


@app.post("/api/setup/motors/start")
async def api_motors_start(req: Request):
    b = await jbody(req)
    port = bstr(b, "port")
    if not serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        role = b.get("role") if b.get("role") in ("follower", "leader") else "follower"
        await asyncio.to_thread(MOTORSETUP.start, port, role)
    except Exception as e:
        MOTORSETUP.stage = "error"
        MOTORSETUP.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": MOTORSETUP.err}, status_code=400)
    return {"ok": True}


@app.post("/api/setup/motors/write")
async def api_motors_write(req: Request):
    b = await jbody(req)
    expect = b.get("name") if isinstance(b.get("name"), str) else None
    try:
        await asyncio.to_thread(MOTORSETUP.write_current, expect)
        MOTORSETUP.err = ""
    except Exception as e:
        MOTORSETUP.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": MOTORSETUP.err}, status_code=400)
    return {"ok": True, "last": MOTORSETUP.last}


@app.post("/api/setup/motors/cancel")
async def api_motors_cancel():
    await asyncio.to_thread(MOTORSETUP.cancel)
    return {"ok": True}


@app.get("/api/setup/armcheck")
def api_armcheck_state():
    return ARMCHECK.state()


@app.post("/api/setup/armcheck/start")
async def api_armcheck_start(req: Request):
    b = await jbody(req)
    port = bstr(b, "port")
    if not serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    role = b.get("role") if b.get("role") in ("leader", "follower") else ""
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        await asyncio.to_thread(ARMCHECK.start, port, role, bool(b.get("sweep")))
    except Exception as e:
        ARMCHECK.fail(e)
        return JSONResponse({"error": str(e), "state": ARMCHECK.state()}, status_code=400)
    return {"ok": True, "state": ARMCHECK.state()}


@app.post("/api/setup/armcheck/finish")
async def api_armcheck_finish():
    try:
        await asyncio.to_thread(ARMCHECK.finish)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "state": ARMCHECK.state()}


@app.post("/api/setup/armcheck/cancel")
async def api_armcheck_cancel():
    await asyncio.to_thread(ARMCHECK.cancel)
    return {"ok": True, "state": ARMCHECK.state()}


# ----------------------------- 셋업 마법사 ------------------------------------
WIZARD_FILE = PROJ / "openmimic_wizard.json"     # {환경: {"side|role": {verified, verified_ts, port}}}


def _wiz_load():
    d = load_json(WIZARD_FILE, {})
    return d if isinstance(d, dict) else {}


def _stable_port(pinfo):
    """셋업 탭 stableOf 와 같은 규칙 — 보드에 USB 시리얼이 있으면 by-id, 없으면 by-path."""
    has_sn = bool((pinfo.get("usb") or {}).get("serial"))
    return ((pinfo.get("by_id") or pinfo.get("by_path")) if has_sn
            else (pinfo.get("by_path") or pinfo.get("by_id"))) or pinfo["dev"]


def _port_entry(ports, path):
    if not path:
        return None
    real = P.port_key(path)
    for pe in ports:
        if path in (pe["dev"], pe.get("by_id"), pe.get("by_path")) or real == pe["dev"]:
            return pe
    return None


def wizard_state():
    ports = list_serial_ports()
    w = _wiz_load().get(env_name(), {})
    cal = calib_status()
    slots = []
    for side, arm in ARM_CFGS.items():
        for role in ("follower", "leader"):
            port = arm.get(f"{role}_port") or ""
            pe = _port_entry(ports, port)
            c = cal[side][role]
            mtime = Path(c["path"]).stat().st_mtime if c["ok"] else 0
            v = w.get(f"{side}|{role}", {})
            fresh = bool(v.get("verified")) and v.get("verified_ts", 0) >= mtime and v.get("port") == port
            dg = ARMCHECK.history.get(port) if port else None
            # 보드 캘리브레이션 판정은 범위 기록형(SO-ARM101)만 — OMX 는 공장값이 곧 캘리브레이션
            ee = (dg or {}).get("eeprom") if kind()["calib"] == "range" else None
            fcmp, fdiff = file_calib_compare(c["path"], ee) if c["ok"] else ("none", [])
            slots.append({
                "side": side, "role": role, "port": port, "dev": pe["dev"] if pe else "",
                "port_ok": pe is not None, "usb": (pe or {}).get("usb") or {},
                "calib": {"ok": c["ok"], "id": c["id"], "path": c["path"],
                          "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)) if mtime else ""},
                "diag": dg,
                "board": {"calib": board_calib_summary(ee), "file": fcmp, "diff": fdiff},
                "verified": v.get("verified") if fresh else None,
                "verified_stale": bool(v.get("verified")) and not fresh})
    busy = robot_busy()
    k = kind()
    return {"robot": robot_key(), "robot_label": k["label"], "calib_kind": k["calib"], "unit": k["unit"],
            "robots": {r: v["label"] for r, v in ROBOT_KINDS.items()},
            "plugin_missing": plugin_missing(k) if CFG["mode"] == "bimanual" else [],
            "mode": CFG["mode"], "env": env_name(), "slots": slots, "ports": ports,
            "cameras": list(CAM_SPECS), "urdf": (URDF_DIR / k["urdf"]).exists(), "kind3d": kind3d(),
            "views": {sd: a.get("view") for sd, a in ARM_CFGS.items()},
            "busy": busy["id"] if busy else ""}


@app.get("/api/wizard/state")
def api_wizard_state():
    return wizard_state()


@app.post("/api/wizard/assign")
async def api_wizard_assign(req: Request):
    b = await jbody(req)
    side, role, dev = b.get("side"), b.get("role"), bstr(b, "dev")
    if side not in ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지정하세요"}, status_code=400)
    pe = _port_entry(list_serial_ports(), dev)
    if pe is None:
        return JSONResponse({"error": f"포트를 찾을 수 없습니다: {dev} — 다시 스캔하세요"}, status_code=400)
    stable = _stable_port(pe)
    cfg = json.loads(json.dumps(CFG))
    for a in cfg["arms"]:                       # 같은 보드가 다른 칸에 지정돼 있으면 비웁니다
        for r in ("follower", "leader"):
            if a.get(f"{r}_port") and P.port_key(a[f"{r}_port"]) == pe["dev"]:
                a[f"{r}_port"] = ""
    next(a for a in cfg["arms"] if a["side"] == side)[f"{role}_port"] = stable
    err = validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    _write_active_config(cfg)
    sync_active_env()
    return wizard_state()


@app.post("/api/wizard/verify/start")
async def api_wizard_verify_start(req: Request):
    b = await jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    await asyncio.to_thread(VERIFY.stop)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        await asyncio.to_thread(VERIFY.start, side, role)
    except Exception as e:
        await asyncio.to_thread(VERIFY.stop)
        return JSONResponse({"error": f"{e}"}, status_code=400)
    return VERIFY.state()


@app.get("/api/wizard/verify")
def api_wizard_verify():
    return VERIFY.state()


@app.post("/api/wizard/verify/stop")
async def api_wizard_verify_stop():
    await asyncio.to_thread(VERIFY.stop)
    return VERIFY.state()


@app.post("/api/wizard/verify/torque_off")
async def api_wizard_verify_torque_off():
    try:
        await asyncio.to_thread(VERIFY.torque_off)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return VERIFY.state()


@app.post("/api/wizard/verified")
async def api_wizard_verified(req: Request):
    b = await jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    await asyncio.to_thread(VERIFY.stop)
    d = _wiz_load()
    d.setdefault(env_name(), {})[f"{side}|{role}"] = {
        "verified": time.strftime("%Y-%m-%d %H:%M"), "verified_ts": time.time(),
        "port": ARM_CFGS[side].get(f"{role}_port") or ""}
    save_json(WIZARD_FILE, d)
    return wizard_state()


def board_calib_summary(eeprom):
    """모터 EEPROM 의 Homing_Offset / Min·Max_Position_Limit 로 '보드에 캘리브레이션이 남아 있는지' 판정.
    공장 출고값(오프셋 0, 범위 0~4095)이면 캘리브레이션 안 된 것입니다. wrist_roll 은 원래 0~4095 라 제외.
    반환: calibrated | default | partial | unknown"""
    if not eeprom or len(eeprom) < len(CTL_JOINTS):
        return "unknown"
    states = []
    for j in CTL_JOINTS:
        e = eeprom.get(j) or {}
        h, lo, hi = e.get("homing_offset"), e.get("range_min"), e.get("range_max")
        if h is None or lo is None or hi is None:
            return "unknown"
        if not 0 <= lo < hi <= 4095:
            states.append("bad")
        elif j != FULL_TURN_MOTOR:
            states.append("default" if (h, lo, hi) == (0, 0, 4095) else "cal")
    if all(x == "cal" for x in states):
        return "calibrated"
    if all(x == "default" for x in states):
        return "default"
    return "partial"


def file_calib_compare(path, eeprom):
    """캘리브레이션 파일과 EEPROM 값 비교. 반환 (상태, 다른 관절 목록) — 상태: match | mismatch | none | unknown"""
    try:
        f = json.loads(P.read_text(path))
    except (OSError, ValueError):
        return "none", []
    if not eeprom:
        return "unknown", []
    diff = []
    for j in CTL_JOINTS:
        a, b = f.get(j) or {}, eeprom.get(j) or {}
        if any(a.get(k) != b.get(k) for k in ("homing_offset", "range_min", "range_max")):
            diff.append(j)
    return ("mismatch" if diff else "match"), diff


_IMPORT_LOCK = threading.Lock()


def import_board_calibration(side, role):
    """모터 EEPROM 에 남은 캘리브레이션을 읽어 lerobot 캘리브레이션 파일(JSON)로 씁니다.
    이미 캘리브레이션된 팔을 새 PC 에 꽂았을 때 다시 안 해도 됩니다.
    서보에는 아무것도 쓰지 않습니다 (읽기만). 기존 파일은 .bak 으로 남깁니다."""
    import tools_armcheck as AC
    arm = ARM_CFGS[side]
    port = arm.get(f"{role}_port") or ""
    if not port:
        raise RuntimeError("포트가 지정되지 않았습니다")
    with _IMPORT_LOCK:
        io = AC.BusIO(port)
        try:
            eeprom, missing = {}, []
            for j in CTL_JOINTS:
                vals = {}
                for reg, key in (("Homing_Offset", "homing_offset"), ("Min_Position_Limit", "range_min"),
                                 ("Max_Position_Limit", "range_max")):
                    v, _ = io.read(AC.IDS[j], reg)
                    vals[key] = v
                if None in vals.values():
                    missing.append(j)
                eeprom[j] = vals
        finally:
            io.close()
    if missing:
        raise RuntimeError("응답 없는 모터: " + ", ".join(missing) + " — 진단부터 통과하세요")
    st = board_calib_summary(eeprom)
    if st != "calibrated":
        raise RuntimeError({"default": "보드에 캘리브레이션이 없습니다 (공장 출고값) — 캘리브레이션을 하세요",
                            "partial": "일부 모터만 캘리브레이션돼 있습니다 — 캘리브레이션을 다시 하세요"}.get(st, st))
    out = {j: {"id": AC.IDS[j], "drive_mode": 0, **eeprom[j]} for j in CTL_JOINTS}
    path = calib_file(role, arm[f"{role}_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_suffix(".json.bak"))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=4))        # lerobot _save_calibration 과 같은 모양
    P.replace_file(tmp, path)
    # 진단 기록도 지금 값으로 갱신 (파일 비교가 바로 '일치' 로 보이도록)
    h = ARMCHECK.history.get(port)
    if h is not None:
        h["eeprom"] = eeprom
    return str(path)


@app.post("/api/wizard/import_calib")
async def api_wizard_import_calib(req: Request):
    b = await jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    try:
        path = await asyncio.to_thread(import_board_calibration, side, role)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    st = wizard_state()
    st["imported"] = path
    return st


def convert_mode(cfg, mode):
    """한팔 ↔ 양팔 전환 (셋업 탭 setMode 와 같은 규칙). 한팔의 팔은 왼팔이 되고, 양팔 → 한팔은 왼팔을 남깁니다.
    id 가 바뀌어 캘리브레이션 파일을 못 찾게 되므로, 같은 팔(같은 포트)이 지금 쓰던 파일을 새 id 로 복사합니다.
    반환 (새 설정, 복사 계획 [(원본, 대상)]) — 복사는 검증을 통과한 뒤 apply_calib_copies 로 합니다."""
    cfg = json.loads(json.dumps(cfg))
    if cfg["mode"] == mode:
        return cfg, []
    a = cfg["arms"][0]
    old = {r: a[f"{r}_id"] for r in ("follower", "leader")}
    if mode == "bimanual":
        # 양팔 id 는 'X_left' / 'X_right' 짝이어야 하므로(bimanual_base_id), 지금 id 를 X 로 삼아 둘 다 만듭니다
        # (follower → follower_left / follower_right, b2_follower → b2_follower_left / b2_follower_right)
        a["side"] = "left"
        right = {}
        for r in ("follower", "leader"):
            base = (a.get(f"{r}_id") or r).strip() or r
            if base.endswith("_left"):
                base = base[:-5] or r
            elif base.endswith("_right"):
                base = base[:-6] or r
            a[f"{r}_id"] = f"{base}_left"
            right[f"{r}_id"] = f"{base}_right"
        a["view"] = {"x": 0.0, "y": 0.12, "yaw_deg": 0.0}
        cfg["arms"] = [a, {"side": "right", "follower_port": "", "follower_id": right["follower_id"],
                           "leader_port": "", "leader_id": right["leader_id"], "cameras": {},
                           "view": {"x": 0.0, "y": -0.12, "yaw_deg": 0.0}}]
    else:
        a["side"] = "main"
        for r in ("follower", "leader"):
            i = a.get(f"{r}_id") or r
            if i.endswith("_left") and i[:-5]:
                a[f"{r}_id"] = i[:-5]
        a["view"] = {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
        cfg["arms"] = [a]
    cfg["mode"] = mode
    plan = []
    for r in ("follower", "leader"):
        src, dst = calib_file(r, old[r]), calib_file(r, a[f"{r}_id"])
        if src != dst and src.is_file() and a.get(f"{r}_port"):
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            plan.append((src, dst))
    return cfg, plan


def apply_calib_copies(plan):
    """대상에 다른 내용의 파일이 있으면 .bak 으로 남기고 덮어씁니다
    (그 파일은 다른 팔 것일 수 있고, 남겨 두면 연결할 때 엉뚱한 값이 보드에 써집니다)."""
    done = []
    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        note = ""
        if dst.is_file():
            shutil.copy2(dst, dst.with_suffix(".json.bak"))
            note = " (기존 파일은 .bak)"
        shutil.copy2(src, dst)
        done.append(f"{src.name} → {dst.name}{note}")
    return done


@app.post("/api/wizard/mode")
async def api_wizard_mode(req: Request):
    b = await jbody(req)
    mode = b.get("mode")
    if mode not in ("single", "bimanual"):
        return JSONResponse({"error": "mode 는 single 또는 bimanual"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 바꾸세요"}, status_code=400)
    cfg, plan = convert_mode(CFG, mode)
    err = validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    copied = apply_calib_copies(plan)
    frm, to = ("main", "left") if mode == "bimanual" else ("left", "main")
    _write_active_config(cfg)
    sync_active_env()
    d = _wiz_load()                  # 같은 팔의 '확인됨' 기록도 새 side 이름으로 옮깁니다
    w = d.get(env_name(), {})
    for r in ("follower", "leader"):
        if f"{frm}|{r}" in w:
            w[f"{to}|{r}"] = w.pop(f"{frm}|{r}")
    save_json(WIZARD_FILE, d)
    st = wizard_state()
    st["copied"] = copied
    return st


def convert_robot(cfg, robot):
    """기종 전환. 보드(USB)가 다르므로 포트는 비우고, id·카메라·3D 배치는 둡니다.
    캘리브레이션 파일은 기종마다 폴더가 달라 서로 섞이지 않습니다."""
    cfg = json.loads(json.dumps(cfg))
    if cfg.get("robot", DEFAULT_ROBOT) == robot:
        return cfg
    cfg["robot"] = robot
    for a in cfg["arms"]:
        a["follower_port"] = a["leader_port"] = ""
    return cfg


@app.post("/api/wizard/robot")
async def api_wizard_robot(req: Request):
    b = await jbody(req)
    robot = b.get("robot")
    if robot not in ROBOT_KINDS:
        return JSONResponse({"error": f"robot 은 {' / '.join(ROBOT_KINDS)} 중 하나"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 바꾸세요"}, status_code=400)
    cfg = convert_robot(CFG, robot)
    err = validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    _write_active_config(cfg)
    sync_active_env()
    return wizard_state()


@app.get("/setup/wizard", response_class=HTMLResponse)
def wizard_page():
    r = HTMLResponse(CSS + nav_html("wz") + WIZARD_HTML)
    r.set_cookie(WIZ_COOKIE, "1", max_age=365 * 86400, samesite="lax")
    return r


@app.post("/api/setup/config")
async def api_setup_config(req: Request):
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 저장하세요"}, status_code=400)
    b = await jbody(req)
    cfg = b.get("config")
    err = validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    cfg["env_name"] = env_name()          # Setup 은 언제나 '지금 환경' 을 고칩니다
    copied, kept = calib_rename_copies(CFG, cfg)
    _write_active_config(cfg)
    sync_active_env()
    return {"ok": True, "config": CFG, "copied": copied, "kept": kept}


def calib_rename_copies(old_cfg, new_cfg):
    """셋업에서 캘리브 id 만 바꾼 같은 팔(같은 기종·같은 역할·같은 포트)이면 기존 파일을 새 이름으로 복사합니다.
    id 를 바꾸자마자 '캘리브레이션 없음' 이 되어 다시 캘리브레이션해야 하던 것을 없앱니다.
    새 이름에 이미 파일이 있으면 덮어쓰지 않습니다 — 다른 팔 세트의 파일일 수 있습니다(그 id 로 바꾼 의도).
    반환 (복사한 것, 이미 있어서 그대로 둔 것)."""
    if robot_key(old_cfg) != robot_key(new_cfg):
        return [], []
    k = kind(new_cfg)
    old_by_port = {}
    for a in old_cfg.get("arms") or []:
        for r in ("follower", "leader"):
            if a.get(f"{r}_port") and a.get(f"{r}_id"):
                old_by_port[(r, a[f"{r}_port"])] = a[f"{r}_id"]
    copied, kept = [], []
    for a in new_cfg.get("arms") or []:
        for r in ("follower", "leader"):
            old_id, new_id = old_by_port.get((r, a.get(f"{r}_port"))), a.get(f"{r}_id")
            if not old_id or not new_id or old_id == new_id:
                continue
            src, dst = calib_file(r, old_id, k), calib_file(r, new_id, k)
            if not src.is_file():
                continue
            if dst.is_file():
                kept.append(dst.name)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(f"{src.name} → {dst.name}")
    return copied, kept


# ----------------------------- 환경 API --------------------------------------
@app.get("/api/envs")
def api_envs():
    return {"active": env_name(), "envs": list_envs()}


async def _env_op(fn, *args, needs_idle=True):
    if needs_idle:
        busy = robot_busy()
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    try:
        await asyncio.to_thread(fn, *args)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "active": env_name(), "envs": list_envs()}


@app.post("/api/envs/activate")
async def api_env_activate(req: Request):
    b = await jbody(req)
    return await _env_op(activate_env, bstr(b, "name"))


@app.post("/api/envs/save_as")
async def api_env_save_as(req: Request):
    b = await jbody(req)
    return await _env_op(save_env_as, bstr(b, "name"))


@app.post("/api/envs/rename")
async def api_env_rename(req: Request):
    b = await jbody(req)
    return await _env_op(rename_env, bstr(b, "name"), bstr(b, "new"))


@app.post("/api/envs/delete")
async def api_env_delete(req: Request):
    b = await jbody(req)
    name = bstr(b, "name")
    # 쓰는 중인 환경을 지우면 다른 환경으로 바뀌므로, 팔을 쓰는 작업이 있으면 막습니다
    return await _env_op(delete_env, name, needs_idle=(name == env_name()))


# 영상 한 프레임을 캔버스에 그려 썸네일로 씁니다. 서버에서 디코딩하지 않으므로
# 코덱(AV1 등)과 무관하게 브라우저가 재생할 수 있으면 됩니다. 동시에 2개까지만.
VTHUMB_JS = """
const _TQ=[]; let _TB=0;
function vthumb(cv, url, t){ _TQ.push([cv,url,t||0]); _tnext(); }
function _tnext(){
  if(_TB>=2 || !_TQ.length) return;
  const it=_TQ.shift(), cv=it[0], url=it[1], t=it[2]; _TB++;
  const v=document.createElement('video'); v.muted=true; v.preload='auto'; v.src=url;
  let done=false;
  const fin=()=>{ if(done) return; done=true; _TB--; v.removeAttribute('src'); try{v.load();}catch(e){} _tnext(); };
  v.addEventListener('loadedmetadata',()=>{ try{ v.currentTime=Math.max(0, Math.min(t+0.05, (v.duration||t+1)-0.05)); }catch(e){ fin(); } });
  v.addEventListener('seeked',()=>{ try{ cv.getContext('2d').drawImage(v,0,0,cv.width,cv.height); cv.classList.add('ok'); }catch(e){} fin(); });
  v.addEventListener('error',fin);
  setTimeout(fin,10000);
}
"""


PROJECTS_HTML = WEB.render(
    "projects.html",
    VTHUMB_JS=VTHUMB_JS)


IMPORTMAP_HTML = """<script type="importmap">
{"imports":{"three":"/vendor/three/build/three.module.js",
"three/addons/":"/vendor/three/examples/jsm/",
"three/examples/jsm/":"/vendor/three/examples/jsm/",
"urdf-loader":"/vendor/urdf-loader/URDFLoader.js"}}
</script>"""

# 읽기 전용 3D 뷰어 (리뷰 재생 · 셋업 마법사 확인 단계). 제어 탭과 같은 좌표·색 규칙.
# <script type="module"> 안에 넣어 쓰고 window.mountArm3D(el, sides, views) 로 부릅니다.
ARM3D_JS = WEB.render("arm3d.js")


REVIEW_HTML = WEB.render(
    "review.html",
    IMPORTMAP_HTML=IMPORTMAP_HTML,
    ARM3D_JS=ARM3D_JS,
    VTHUMB_JS=VTHUMB_JS)


WIZARD_HTML = WEB.render(
    "wizard.html",
    IMPORTMAP_HTML=IMPORTMAP_HTML,
    ARM3D_JS=ARM3D_JS,
    TEXT_no_ports_js=P.TEXT["no_ports_js"])

SETUP_HTML = WEB.render(
    "setup.html",
    TEXT_port_note_html=P.TEXT["port_note_html"],
    TEXT_no_ports2_js=P.TEXT["no_ports2_js"])



# ----------------------------- 페이지: Calibration ----------------------------
def _signed_mod(v):
    """Homing_Offset 은 ±2048 범위라 한 바퀴 단위로 접어 넣습니다."""
    return ((int(v) + RES_HALF) % RES) - RES_HALF


FULL_TURN_MOTOR = "wrist_roll"       # lerobot 과 동일: 0~4095 고정
RES = 4096                           # sts3215 엔코더 해상도
RES_HALF = RES // 2
SPAN_OK_DEG = 30.0                   # 이보다 좁으면 "덜 움직임" 경고


class _SkipRestore(Exception):
    pass


class CalibSession:
    """lerobot SOFollower/SOLeader.calibrate() 를 웹용 상태 머신으로 풀어 쓴 것.

    원본은 input() 두 번(중앙 자세 → 범위 기록)과 터미널 Enter 대기로 블로킹됩니다.
    여기서는 **중앙 자세 단계를 없앴습니다.** 중앙을 찾으려면 어차피 한 번 쓸어봐야 하고,
    사용자가 고른 '중앙' 이 실제로는 가동범위의 한쪽 끝이면 반대편에서 엔코더가
    0/4095 를 넘어가 기록이 망가집니다 (lerobot CLI 도 같은 함정이 있습니다).

    대신 이렇게 합니다:
      connect(calibrate=False) → disable_torque → Operating_Mode=POSITION
      → bus.reset_calibration()   (Homing_Offset=0 → Present == 원시 엔코더값)
      → 관절을 양 끝까지 쓸기. 연속 표본의 차이로 언랩해 진짜 min/max 누적
      → [버튼] 기록된 범위의 **중심**에서 homing_offset 을 역산해 저장

    결과 파일의 의미는 lerobot 과 동일합니다: Present = Actual - Homing_Offset 이므로
    중심이 2047(반 바퀴)로 오고 range 는 2047 ± span/2 라 항상 0~4095 안에 들어옵니다.
    경로·포맷도 lerobot 객체의 calibration_fpath / _save_calibration 을 그대로 씁니다.
    """

    def __init__(self):
        self.lock = threading.Lock()      # 시리얼 포트는 스레드 안전하지 않음 — 모든 버스 접근을 직렬화
        self._reset()

    def _reset(self):
        self.device = None
        self.side = self.role = None
        self.stage = "idle"     # idle | ranging | done | error
        self.pos, self.lo, self.hi = {}, {}, {}
        # 엔코더는 0~4095 단일 회전이라 경계를 넘으면 값이 튑니다.
        # 연속 표본의 차이로 언랩해서 '진짜 이동량' 을 누적합니다.
        self.prev_raw, self.unw = {}, {}
        self.err = ""
        self.old_calib = None   # 취소 시 모터에 되돌려 놓을 이전 캘리브레이션
        self.reset_done = False
        self.on = False
        self.thread = None
        self.saved_path = ""
        self.saved = {}
        # 저장하려고 계산한 값. write_calibration 은 모터를 차례로 쓰므로 중간에 실패하면 앞 모터는 이미 새 Homing_Offset 입니다 —
        # 그 뒤로 읽는 위치·범위는 기준이 달라지므로, 한 번 계산하면 범위 기록을 멈추고 다시 저장할 때 이 값을 그대로 씁니다
        self.pending = None
        self.committed = False  # 새 캘리브레이션을 보드·파일에 다 쓴 뒤 — 이후 취소가 예전 값으로 되돌리지 않게

    @property
    def active(self):
        return self.stage == "ranging"

    # ---- 시작 / 종료 -----------------------------------------------------------
    def start(self, side, role):
        if self.active:
            raise RuntimeError("이미 캘리브레이션 진행 중")
        arm = ARM_CFGS.get(side)
        if not arm:
            raise RuntimeError(f"알 수 없는 팔: {side}")
        port = arm.get(f"{role}_port")
        if not port:
            raise RuntimeError(f"{side}/{role} 포트가 지정되지 않았습니다 — 로봇 › 포트·카메라에서 먼저 설정하세요")
        self._reset()
        self.side, self.role = side, role
        if kind()["calib"] != "range":
            raise RuntimeError(f"{kind()['label']} 은 범위 기록 캘리브레이션이 없습니다 — '공장값 쓰기' 를 쓰세요")
        dev = make_arm(role, arm)
        # 취소하면 되돌릴 값 = 연결 전 '보드' 의 캘리브레이션. 파일 값으로 잡으면 파일이 없을 때(다른 PC 에서 캘리브레이션한 팔)
        # 아무것도 못 되돌리고, 팔로워는 연결하며 파일 값을 먼저 써서 원래 보드 값이 사라집니다.
        board = {}
        # calibrate=True 면 input() 에서 멈춥니다. 팔로워는 Goal=현재 위치로 맞춘 뒤 configure 해서
        # 연결 순간 이전 목표로 튀지 않게 합니다 (connect_follower 참고)
        if role == "follower":
            connect_follower(dev, board_calib=board)
        else:
            connect_leader(dev, board_calib=board)
        self.old_calib = dict(board) if board else (dict(dev.calibration) if dev.calibration else None)
        try:
            from lerobot.motors.feetech import OperatingMode
            # configure() 의 torque_disabled() 가 끝나며 토크를 다시 켜므로 여기서 확실히 끕니다
            failed = torque_off_all(dev.bus)
            if failed:
                raise RuntimeError(f"토크 해제 실패: {', '.join(failed)} — 전원·케이블 확인")
            with retrying_writes(dev.bus):
                for m in dev.bus.motors:
                    dev.bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
                # Homing_Offset=0, 위치 제한 전체 개방 → 이제 읽는 값이 곧 원시 엔코더값
                self.reset_done = True       # 일부만 쓰고 실패해도 이전 값으로 되돌리게 먼저 표시
                dev.bus.reset_calibration()
            pos = dev.bus.sync_read("Present_Position", normalize=False)
        except Exception:
            if self.reset_done and self.old_calib:
                try:
                    with retrying_writes(dev.bus):
                        dev.bus.write_calibration(self.old_calib)
                except Exception:
                    pass
            close_arm(dev)
            raise
        self.pos = {k: int(v) for k, v in pos.items()}
        self.prev_raw = dict(self.pos)
        self.unw = dict(self.pos)
        self.lo = dict(self.pos)
        self.hi = dict(self.pos)
        self.device = dev
        self.stage = "ranging"
        self.on = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.on:
            try:
                with self.lock:
                    if self.device is None:
                        break
                    pos = self.device.bus.sync_read("Present_Position", normalize=False)
                self.pos = {k: int(v) for k, v in pos.items()}
                if self.stage == "ranging" and self.pending is None:
                    for k, v in self.pos.items():
                        prev = self.prev_raw.get(k, v)
                        d = v - prev
                        if d > RES_HALF:            # 4095 → 0 방향으로 넘어감
                            d -= RES
                        elif d < -RES_HALF:         # 0 → 4095 방향으로 넘어감
                            d += RES
                        self.prev_raw[k] = v
                        u = self.unw.get(k, v) + d
                        self.unw[k] = u
                        self.lo[k] = min(self.lo.get(k, u), u)
                        self.hi[k] = max(self.hi.get(k, u), u)
                self.err = ""
            except Exception as e:
                self.err = str(e)
            time.sleep(0.1)

    def _close(self):
        self.on = False
        t, self.thread = self.thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.5)
        dev, self.device = self.device, None
        if dev is not None:
            with self.lock:
                close_arm(dev)

    # ---- 판정 ----------------------------------------------------------------
    def problems(self):
        """(안 움직인 관절, 너무 좁게 움직인 관절, 한 바퀴를 넘은 관절)."""
        block, warn, over = [], [], []
        for m in CTL_JOINTS:
            if m == FULL_TURN_MOTOR:
                continue
            span = self.hi.get(m, 0) - self.lo.get(m, 0)
            if span >= RES - 2:
                # 한 바퀴 이상은 단일 회전 엔코더로 표현할 수 없습니다
                over.append(m)
            elif span <= 0:
                block.append(m)
            elif span * 360 / (RES - 1) < SPAN_OK_DEG:
                warn.append(m)
        return block, warn, over

    def _calib_values(self, m):
        """기록된 범위의 중심이 2047(반 바퀴)에 오도록 homing_offset 을 역산.
        Present = Actual - Homing_Offset 이므로 중심을 빼 주면 됩니다."""
        half = (RES - 1) // 2                       # 2047 — lerobot _get_half_turn_homings 와 동일
        if m == FULL_TURN_MOTOR:
            # 전체 회전 관절: 지금 자세를 0° 기준으로, 범위는 한 바퀴 전체
            cur = int(self.pos.get(m, half))
            off = _signed_mod(cur - half)
            # Homing_Offset 은 부호-크기(11비트) 인코딩이라 ±2047 까지만 됩니다. -2048 은 2047 로 (1 tick 차이)
            return (2047 if off == -RES_HALF else off), 0, RES - 1
        lo, hi = float(self.lo[m]), float(self.hi[m])
        center = (lo + hi) / 2
        half_span = (hi - lo) / 2
        off = _signed_mod(int(round(center)) - half)
        rmin, rmax = int(round(half - half_span)), int(round(half + half_span))
        if off == -RES_HALF:
            # -2048 대신 2047 을 쓰면 Present 가 +1 tick 밀리므로 범위도 같이 +1
            off, rmin, rmax = 2047, rmin + 1, rmax + 1
        return off, rmin, rmax

    def finish(self):
        if self.stage != "ranging":
            raise RuntimeError("범위 기록 단계가 아닙니다")
        block, _, over = self.problems()
        if over:
            raise RuntimeError(
                "한 바퀴(360°) 이상 움직인 관절: " + ", ".join(over)
                + " — 단일 회전 엔코더로는 표현할 수 없습니다. 해당 관절을 기계적 한계 안에서만 움직이세요.")
        if block:
            raise RuntimeError("아직 움직이지 않은 관절: " + ", ".join(block))
        from lerobot.motors import MotorCalibration
        dev = self.device
        calib = self.pending
        if calib is None:
            calib = {}
            for m, motor in dev.bus.motors.items():
                off, rmin, rmax = self._calib_values(m)
                if not (0 <= rmin < rmax <= RES - 1):
                    raise RuntimeError(f"{m}: 계산된 범위가 잘못됨 ({rmin}~{rmax}) — 다시 기록하세요")
                calib[m] = MotorCalibration(id=motor.id, drive_mode=0,
                                            homing_offset=off, range_min=rmin, range_max=rmax)
            self.pending = calib            # 여기부터 범위 기록을 멈춥니다 (_loop)
        with self.lock:
            try:
                with retrying_writes(dev.bus):
                    dev.bus.write_calibration(calib)     # Homing_Offset + Min/Max_Position_Limit 기록
            except Exception as e:
                raise RuntimeError(f"{e} — 기록한 범위는 그대로 두었으니 팔을 더 움직이지 말고 저장을 다시 누르세요. 같은 모터에서 계속 나면 "
                                   "그 모터 앞뒤 케이블(데이지체인)·커넥터와 보드 전원을 확인하세요") from e
            dev.calibration = calib
            dev._save_calibration()
            self.committed = True
        self.saved_path = str(dev.calibration_fpath)
        self.saved = {m: {"homing_offset": c.homing_offset,
                          "range_min": c.range_min, "range_max": c.range_max}
                      for m, c in calib.items()}
        self._close()                   # 포트를 먼저 닫고 '끝' 으로 (Windows 는 COM 을 한 곳만 열 수 있음)
        self.stage = "done"

    def cancel(self):
        if self.device is not None and self.reset_done and self.old_calib:
            # reset_calibration() 이 모터 EEPROM 을 이미 바꿨으므로 이전 값을 되돌려 놓습니다
            with self.lock:
                try:
                    if self.committed or self.device is None:
                        raise _SkipRestore     # 저장이 방금 끝났습니다 (창을 닫으며 보낸 취소가 저장과 겹친 경우)
                    with retrying_writes(self.device.bus):
                        self.device.bus.write_calibration(self.old_calib)
                except _SkipRestore:
                    pass
                except Exception as e:
                    self.err = f"이전 캘리브레이션 복원 실패: {e}"
        self._close()
        self.stage = "idle"       # done/error 화면의 '닫기' 도 여기로 옵니다

    def state(self):
        rows = []
        for m in CTL_JOINTS:
            r = {"name": m, "pos": self.pos.get(m), "full_turn": m == FULL_TURN_MOTOR}
            if self.stage in ("ranging", "done"):
                lo, hi = self.lo.get(m), self.hi.get(m)
                r.update({"min": lo, "max": hi,
                          "span_deg": round((hi - lo) * 360 / (RES - 1), 1) if lo is not None else None})
                if lo is not None and self.stage == "ranging" and self.pending is None:
                    # 저장하면 이 범위가 됩니다 (중심이 2047 로 이동)
                    _, rmin, rmax = self._calib_values(m)
                    r.update({"out_min": rmin, "out_max": rmax})
            rows.append(r)
        block, warn, over = self.problems() if self.stage == "ranging" else ([], [], [])
        return {"stage": self.stage, "side": self.side, "role": self.role,
                "rows": rows, "err": self.err, "block": block, "warn": warn, "over": over,
                "saved_path": self.saved_path, "saved": self.saved,
                "span_ok_deg": SPAN_OK_DEG}


CALIB = CalibSession()


@app.get("/calib", response_class=HTMLResponse)
def calib_page(side: str = "", role: str = "", next: str = ""):
    wiz = {"side": side if side in ARM_CFGS else "",
           "role": role if role in ("follower", "leader") else "",
           "next": next if next.startswith("/setup/wizard") and "//" not in next else ""}
    return CSS + nav_html("cb") + f"<script>const WIZ={js(wiz)};</script>" + CALIB_HTML


# ----------------------------- 캘리브레이션 파일 모음 (여러 팔 세트 · 다른 PC 로 옮기기) --------------
CALIB_DIRS = sorted({d for k in ROBOT_KINDS.values() for d in k["calib_dir"].values()})
CALIB_MAX_FILE = 64 * 1024
CALIB_MAX_ZIP = 4 * 1024 * 1024


def calib_files():
    """이 PC 의 모든 캘리브레이션 파일 (기종·역할 폴더별) — 지금 셋업에서 쓰는 것 표시."""
    using = {str(calib_file(r, a[f"{r}_id"])) for a in ARM_CFGS.values() for r in ("follower", "leader")}
    out = []
    for d in CALIB_DIRS:
        for f in sorted((CALIB_ROOT / d).glob("*.json")):
            st = f.stat()
            out.append({"dir": d, "id": f.stem, "mtime": time.strftime("%F %H:%M", time.localtime(st.st_mtime)),
                        "using": str(f) in using})
    return out


def _calib_json_ok(raw):
    """lerobot MotorCalibration 모양인지: {모터이름: {id, drive_mode, homing_offset, range_min, range_max}}"""
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    need = {"id", "drive_mode", "homing_offset", "range_min", "range_max"}
    return (isinstance(d, dict) and 0 < len(d) <= 64 and
            all(isinstance(v, dict) and need <= set(v) and all(isinstance(v[x], int) and not isinstance(v[x], bool)
                                                              for x in need) for v in d.values()))


@app.get("/api/calib/files")
def api_calib_files():
    return {"files": calib_files(), "root": str(CALIB_ROOT)}


@app.post("/api/calib/delete")
async def api_calib_delete(req: Request):
    """캘리브레이션 파일 하나를 지웁니다. 실수로 지워도 되돌릴 수 있게 같은 폴더에 .json.bak 으로 옮깁니다
    (목록·lerobot 은 *.json 만 보므로 지운 것과 같습니다)."""
    b = await jbody(req)
    d, cid = b.get("dir") or "", b.get("id") or ""
    if d not in CALIB_DIRS or not safe_name(cid):
        return JSONResponse({"error": "폴더·캘리브 id 가 잘못됐습니다"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지우세요"}, status_code=400)
    f = CALIB_ROOT / d / f"{cid}.json"
    if not f.is_file():
        return JSONResponse({"error": "그 파일이 없습니다 — 목록을 새로고침하세요"}, status_code=400)
    try:
        P.replace_file(f, f.with_suffix(".json.bak"))
    except OSError as e:
        return JSONResponse({"error": f"지우지 못했습니다: {e}"}, status_code=400)
    return {"ok": True, "backup": f"{d}/{cid}.json.bak"}


@app.get("/api/calib/export")
def api_calib_export():
    """모든 캘리브레이션 파일을 zip 하나로 — 안의 경로는 calibration/ 아래 상대경로 그대로."""
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in calib_files():
            z.write(CALIB_ROOT / f["dir"] / f"{f['id']}.json", f"{f['dir']}/{f['id']}.json")
    import platform
    host = re.sub(r"[^A-Za-z0-9._-]", "_", platform.node()) or "pc"      # 헤더는 latin-1 — 한글 PC 이름이면 500
    name = f"openmimic_calib_{host}_{time.strftime('%Y%m%d_%H%M')}.zip"
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@app.post("/api/calib/import")
async def api_calib_import(req: Request, overwrite: int = 0):
    """내보낸 zip 을 받아 같은 폴더에 넣습니다. 알려진 폴더(robots/so_follower 등)·안전한 이름·캘리브레이션 형식만 받고,
    이미 있는 다른 내용의 파일은 overwrite=1 일 때만 .bak 을 남기고 덮어씁니다."""
    import io
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 가져오세요"}, status_code=400)
    raw = b""
    async for chunk in req.stream():
        raw += chunk
        if len(raw) > CALIB_MAX_ZIP:
            return JSONResponse({"error": "파일이 너무 큽니다 (캘리브레이션 zip 은 4MB 이하)"}, status_code=400)
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        return JSONResponse({"error": "zip 파일이 아닙니다 — 캘리브레이션 탭의 '내보내기' 로 만든 zip 을 고르세요"}, status_code=400)
    items, bad, conflict = [], [], []
    for info in z.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        parts = name.split("/")
        if parts and parts[0] == "calibration":       # 폴더째 묶은 zip 도 받습니다
            parts = parts[1:]
        d, fname = "/".join(parts[:-1]), parts[-1] if parts else ""
        if d not in CALIB_DIRS or not fname.endswith(".json") or not safe_name(fname[:-5]) or info.file_size > CALIB_MAX_FILE:
            bad.append(name)
            continue
        data = z.read(info)
        if not _calib_json_ok(data):
            bad.append(name)
            continue
        dst = CALIB_ROOT / d / fname
        if dst.is_file() and dst.read_bytes() != data:
            conflict.append(f"{d}/{fname}")
        items.append((dst, data))
    if not items:
        return JSONResponse({"error": "가져올 캘리브레이션 파일이 없습니다" + (f" (형식이 맞지 않는 파일: {', '.join(bad[:5])})" if bad else "")},
                            status_code=400)
    if conflict and not overwrite:
        return {"ok": False, "conflict": conflict, "bad": bad}
    done = []
    for dst, data in items:
        if dst.is_file() and dst.read_bytes() == data:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file():
            shutil.copy2(dst, dst.with_suffix(".json.bak"))
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_bytes(data)
        P.replace_file(tmp, dst)
        done.append(f"{dst.parent.name}/{dst.name}")
    return {"ok": True, "imported": done, "same": len(items) - len(done), "bad": bad}


@app.get("/api/calib/state")
def api_calib_state():
    st = CALIB.state()
    st["devices"] = calib_status()
    busy = robot_busy() if not CALIB.active else None
    st["busy"] = f"{busy['id']} 실행 중" if busy else ""
    st["ports_configured"] = ports_configured()
    st["calib_kind"] = kind()["calib"]
    st["robot_label"] = kind()["label"]
    return st


@app.post("/api/calib/start")
async def api_calib_start(req: Request):
    b = await jbody(req)
    side, role = b.get("side"), b.get("role")
    if role not in ("follower", "leader") or side not in ARM_CFGS:
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        await asyncio.to_thread(CALIB.start, side, role)
    except Exception as e:
        CALIB.stage = "error"
        CALIB.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": CALIB.err}, status_code=400)
    return {"ok": True}


@app.post("/api/calib/finish")
async def api_calib_finish():
    try:
        await asyncio.to_thread(CALIB.finish)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "path": CALIB.saved_path}


def factory_calibrate(side, role):
    """OMX 처럼 범위 기록 없이 공장값을 쓰는 기종의 캘리브레이션.
    lerobot 장치의 calibrate() 를 그대로 부릅니다 (토크 OFF → Operating_Mode·Drive_Mode → 공장값
    오프셋 0·범위 0~4095 기록 → 파일 저장). 입력 대기가 없어 웹에서 그대로 돌릴 수 있습니다."""
    k = kind()
    if k["calib"] != "factory":
        raise RuntimeError(f"{k['label']} 은 범위를 기록하는 캘리브레이션을 씁니다")
    arm = ARM_CFGS[side]
    if not arm.get(f"{role}_port"):
        raise RuntimeError("포트가 지정되지 않았습니다")
    dev = make_arm(role, arm)
    f = Path(dev.calibration_fpath)
    try:
        dev.bus.connect()                 # 핸드셰이크 = 모터 6개 확인
        failed = torque_off_all(dev.bus)
        if failed:
            raise RuntimeError(f"토크 해제 실패: {', '.join(failed)}")
        if f.exists():
            shutil.copy2(f, f.with_suffix(".json.bak"))
        with retrying_writes(dev.bus):
            dev.calibrate()
    finally:
        close_arm(dev)
    return str(f)


@app.post("/api/calib/factory")
async def api_calib_factory(req: Request):
    b = await jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    try:
        path = await asyncio.to_thread(factory_calibrate, side, role)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return {"ok": True, "path": path}


@app.post("/api/calib/cancel")
async def api_calib_cancel():
    await asyncio.to_thread(CALIB.cancel)
    return {"ok": True}


CALIB_HTML = WEB.render("calib.html")



# ----------------------------- Record worker (별도 프로세스, 5단계) ----------------
# lerobot-record 를 셸로 띄우고 PTY 로 키를 넣던 것을 없앴습니다. 대신 이 파일 자체를
#   python main.py --worker record <jid>
# 로 띄워 lerobot 의 record_loop() 를 직접 부릅니다. events 딕트가 곧 n/r/q 입니다.
#   상태   : RUN_DIR/<jid>/status.json       (worker → 웹, PREVIEW_FPS 로 갱신)
#   미리보기: RUN_DIR/<jid>/cam_<name>.jpg   (worker → 웹, 원자적 교체)
#   명령   : RUN_DIR/<jid>/cmd               (웹 → worker, n/r/q 문자를 append)
# 전부 파일이라 OpenMimic 을 재시작해도 세션을 잃지 않습니다.

def _cam_configs(specs):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    out = {}
    for name, sp in specs.items():
        idx, backend = P.resolve_camera(sp["index_or_path"])
        idx = idx if isinstance(idx, int) else Path(str(idx))
        out[name] = OpenCVCameraConfig(index_or_path=idx, fps=int(sp["fps"]), **cam_fourcc_kw(sp),
                                       **cam_backend_kw(backend), **cam_size_kw(sp))
    return out


def make_devices(spec):
    """spec = 시작 시점의 설정 스냅샷. (robot, teleop, 하위 팔 객체 목록) — 기종 × 한팔/양팔 분기.
    하위 팔 객체 목록은 캘리브레이션 파일 확인·기록용입니다."""
    arms = {a["side"]: a for a in spec["arms"]}
    mrt = mrt_value(spec.get("max_relative_target"))
    k = kind(spec)                       # spec 의 robot (예전 spec 에는 없음 → so101)
    if spec["mode"] == "bimanual":
        robot = make_bi("follower", arms, k=k, mrt=mrt, cameras=_cam_configs(spec["cameras"]))
        teleop = make_bi("leader", arms, k=k)
        subs = [robot.left_arm, robot.right_arm, teleop.left_arm, teleop.right_arm]
    else:
        arm = spec["arms"][0]
        cams = dict(arm["cameras"])
        cams.update(spec["cameras"])
        robot = make_arm("follower", arm, k=k, mrt=mrt, cameras=_cam_configs(cams))
        teleop = make_arm("leader", arm, k=k)
        subs = [robot, teleop]
    return robot, teleop, subs


class _Preview:
    """robot.get_observation() 을 감싸 최신 카메라 프레임을 잡아두고, 별도 스레드가
    PREVIEW_FPS 로 JPEG + status.json 을 씁니다. record 루프에는 인코딩 비용을 얹지 않습니다."""

    def __init__(self, robot, rd, status):
        self.rd = rd
        self.status = status
        self.latest = {}
        self.on = True
        self.ticks = collections.deque(maxlen=120)    # get_observation 호출 시각 — 실제 수집 주기(Hz) 계산용
        # 카메라별 '새 프레임' 이 들어온 시각. lerobot 은 카메라의 최신 프레임을 기다리지 않고 꺼내 가므로(read_latest),
        # 카메라가 목표 fps 를 못 내면 수집 주기는 정상인데 같은 프레임이 반복 저장됩니다 — 그걸 잡으려고 셉니다.
        # 카메라 스레드는 새 프레임마다 새 배열을 만들므로 같은 객체면 같은 프레임입니다.
        self.cam_ticks = collections.defaultdict(lambda: collections.deque(maxlen=120))
        orig = robot.get_observation

        def tee():
            now = time.perf_counter()
            self.ticks.append(now)
            obs = orig()
            for k, v in obs.items():
                if getattr(v, "ndim", 0) == 3:
                    if v is not self.latest.get(k):
                        self.cam_ticks[k].append(now)
                    self.latest[k] = v
            return obs

        robot.get_observation = tee     # 인스턴스 속성이 클래스 메서드를 가림
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def loop_hz(self):
        """최근 2초 동안의 실제 루프 주기. 루프가 멈춰 있으면(저장 중 등) None.
        목표 fps 보다 낮으면 데이터셋 타임스탬프(프레임 번호 / fps)가 실제 시간보다 빨라집니다."""
        return self._rate(self.ticks)

    def cam_hz(self):
        """카메라별 최근 2초 동안 새 프레임 수/초. 루프가 멈춰 있으면 빈 dict."""
        if self.loop_hz() is None:
            return {}
        now = time.perf_counter()
        out = {}
        for k, q in list(self.cam_ticks.items()):
            n = sum(1 for x in list(q) if now - x <= 2.0)
            out[k] = round(n / 2.0, 1)
        return out

    @staticmethod
    def _rate(ticks):
        now = time.perf_counter()
        t = [x for x in list(ticks) if now - x <= 2.0]
        if len(t) < 5 or now - t[-1] > 0.5 or t[-1] <= t[0]:
            return None
        return round((len(t) - 1) / (t[-1] - t[0]), 1)

    def write_status(self):
        st = dict(self.status)
        if st.get("t0"):
            st["elapsed"] = round(time.time() - st["t0"], 1)
        st["hz"] = self.loop_hz()
        st["cam_hz"] = self.cam_hz()
        tmp = self.rd / "status.json.preview.tmp"     # put() 과 다른 임시 파일 (동시 쓰기 섞임 방지)
        tmp.write_text(json.dumps(st))
        P.replace_file(tmp, self.rd / "status.json")

    def _loop(self):
        try:
            import cv2
        except ImportError:
            cv2 = None
        sent = {}
        while self.on:
            t0 = time.monotonic()
            try:
                self.write_status()
                if cv2 is not None:
                    for k, frame in list(self.latest.items()):
                        if sent.get(k) is frame:        # 새 프레임이 없으면(저장 중 등) 다시 인코딩하지 않습니다
                            continue
                        sent[k] = frame
                        h, w = frame.shape[:2]
                        if w > PREVIEW_W:               # 미리보기는 작게 — 인코딩·디스크 쓰기 부담을 줄입니다
                            frame = cv2.resize(frame, (PREVIEW_W, max(1, h * PREVIEW_W // w)),
                                               interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_JPEG_QUALITY, 60])
                        if ok:
                            tmp = self.rd / f"cam_{k}.jpg.tmp"
                            tmp.write_bytes(buf.tobytes())
                            P.replace_file(tmp, self.rd / f"cam_{k}.jpg")
            except Exception:
                pass
            time.sleep(max(0.0, 1.0 / PREVIEW_FPS - (time.monotonic() - t0)))

    def stop(self):
        self.on = False
        self.thread.join(timeout=2)     # 늦게 끝난 os.replace 가 최종 상태를 덮어쓰지 않게


# 녹화 영상 인코더. lerobot 기본(AV1 · libsvtav1 preset 12)은 640×480 30fps 카메라 1대에 CPU 코어 0.7~1.2개를 써서,
# 카메라 3대를 '녹화하면서 바로 압축' 하면 저전력 PC 가 못 따라갑니다. 같은 화질(PSNR)에서 H.264(libx264 veryfast)는
# 0.2코어 안팎이고 용량은 같거나 작으며, 디코드가 3~6배 빠르고 태블릿 브라우저에서도 재생됩니다.
# PyAV 배포판(Linux·Windows)에 libx264 가 들어 있습니다. 하드웨어 인코더 자동 선택(vcodec=auto)은 장치가 없어도
# h264_nvenc 를 '사용 가능' 으로 잡아 시작 때 실패할 수 있어 쓰지 않습니다.
RECORD_VCODEC = {"vcodec": "h264", "crf": 23, "preset": "veryfast"}


def record_rgb_encoder(resume_root=None):
    """(RGBEncoderConfig, 설명). 이어서 수집은 기존 영상과 같은 설정 — lerobot 이 같은 mp4 에 이어 붙이므로 코덱이 섞이면 안 됩니다.
    새 데이터셋은 H.264, 이 PC 의 PyAV 에 H.264 인코더가 없으면 lerobot 기본(AV1)."""
    from lerobot.configs.video import RGBEncoderConfig
    if resume_root:
        feats = load_json(Path(resume_root) / "meta/info.json", {}).get("features", {})
        for f in feats.values():
            vi = f.get("info") or {}
            if f.get("dtype") == "video" and not vi.get("video.is_depth_map"):
                cfg = RGBEncoderConfig.from_video_info(vi)
                return cfg, f"{cfg.vcodec} (기존 데이터셋과 같게)"
    try:
        cfg = RGBEncoderConfig(**RECORD_VCODEC)
        return cfg, f"{cfg.vcodec} ({cfg.preset}, crf {cfg.crf})"
    except Exception as e:      # noqa: BLE001 — 인코더가 없거나 옵션을 못 받으면 lerobot 기본으로
        cfg = RGBEncoderConfig()
        return cfg, f"{cfg.vcodec} (H.264 를 쓸 수 없어 기본값: {e})"


def worker_record(jid):
    import logging
    P.avoid_spawn_pools()        # Windows: 에피소드 저장 때 영상 인코딩용 프로세스를 새로 띄우지 않게 (저장이 수십 초 느려짐)
    # '녹화하면서 바로 압축' 에서 인코더가 못 따라가면 lerobot 은 경고만 남기고 프레임을 버립니다 — 영상이 데이터보다 짧아져
    # 학습 때 타임스탬프가 어긋나므로, 빠진 프레임이 있는 에피소드는 저장하지 않고 버리려고 경고를 셉니다
    enc_drops = {"n": 0}

    class _DropCounter(logging.Handler):
        def emit(self, record):
            if "dropped" in record.getMessage() and "Encoder queue full" in record.getMessage():
                enc_drops["n"] += 1

    logging.getLogger("lerobot.datasets.video_utils").addHandler(_DropCounter())
    j = load_json(JOB_DIR / f"{jid}.json", {})
    spec = j.get("spec") or {}
    rd = run_dir(jid)
    rd.mkdir(parents=True, exist_ok=True)
    status = {"phase": "starting", "episode": None, "recorded": 0,
              "num_episodes": int(spec.get("num_episodes", 0)), "t0": None, "phase_len": 0,
              "elapsed": 0.0, "err": "", "repo_id": spec.get("repo_id", ""), "cams": [],
              "temp": {}, "maxtemp": None, "last": "", "fps": int(spec.get("fps") or 0), "hz": None}
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    ui = {"start": False, "hold": False}    # 대기 중 '녹화 시작' 을 눌렀는지 · 리셋 자동 시작을 멈췄는지

    def on_key(k):
        # exit_early 는 record_loop 안에서 소비되므로, 어느 단계에 있든 현재 루프를 깨웁니다.
        # 단계에 맞지 않는 키는 무시합니다 (대기 중 'r' 이 다음 에피소드를 버리거나, 녹화 중 's' 가 저장처럼 동작하는 것 방지)
        ph = status.get("phase")
        if k == "s":
            if ph != "ready":
                return
            ui["start"] = True
            events["exit_early"] = True
        elif k == "n":
            if ph != "record":
                return
            events["exit_early"] = True
        elif k == "r":
            if ph != "record":
                return
            events["rerecord_episode"] = True
            events["exit_early"] = True
        elif k == "p":
            if ph != "ready" or not status.get("auto"):
                return
            ui["hold"] = True               # 이번 리셋만 — 다음 녹화는 직접 시작
            events["exit_early"] = True     # 대기 조각(record_loop)을 깨워 화면에 바로 반영
        elif k == "q":
            events["stop_recording"] = True
            events["exit_early"] = True

    alive = {"on": True}

    def poll_cmd():
        f = rd / "cmd"          # 예전 판의 한 파일 큐도 계속 받습니다
        while alive["on"]:
            try:
                for path in [f] + sorted(rd.glob("cmd.*.k")):     # 이름 = 보낸 시각 순
                    txt = P.take_file(path)
                    for ch in txt or "":
                        on_key(ch)
                        print(f"[openmimic-worker] key {ch}", flush=True)
            except OSError:
                pass
            time.sleep(0.05)

    def put(**kw):
        status.update(kw)
        try:
            tmp = rd / "status.json.tmp"
            tmp.write_text(json.dumps(status))
            P.replace_file(tmp, rd / "status.json")
        except OSError:
            pass

    # 준비 단계가 길어도 화면이 멈춰 보이지 않도록, 첫 줄부터 status.json 을 씁니다.
    put(phase="starting", t0=time.time())

    threading.Thread(target=poll_cmd, daemon=True).start()
    P.install_stop_handlers(lambda *_: on_key("q"))     # 작업 탭 '중지' = q 와 동일 (SIGINT·SIGTERM·Windows CTRL_BREAK)

    dataset = robot = teleop = preview = None
    rc = 0
    released = {"done": False}

    def release_arms():
        """팔로워 토크 해제 + 포트 닫기, 리더도 닫기. 한 번만 합니다.
        양팔에서 한쪽만 연결된 채 실패해도 is_connected 가 False 라 disconnect() 를 건너뛰므로 팔별로 닫습니다."""
        if released["done"]:
            return
        released["done"] = True
        if robot is not None:
            for d in ([robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]):
                close_arm(d)
        if teleop is not None:
            for d in ([teleop.left_arm, teleop.right_arm] if hasattr(teleop, "left_arm") else [teleop]):
                close_arm(d, disable_torque=kind(spec)["leader_torque"])   # OMX 리더는 그리퍼 토크를 끔

    try:
        # torch 까지 끌려와서 첫 실행은 수십 초 걸립니다 — 단계를 화면에 알려 줍니다.
        put(phase="importing")
        from lerobot.utils.utils import init_logging
        init_logging()
        from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
        from lerobot.configs.dataset import DatasetRecordConfig
        from lerobot.datasets import (LeRobotDataset, VideoEncodingManager,
                                      aggregate_pipeline_dataset_features, create_initial_features)
        from lerobot.processor import make_default_processors
        from lerobot.scripts.lerobot_record import record_loop
        from lerobot.utils.feature_utils import combine_feature_dicts

        put(phase="devices")
        robot, teleop, subs = make_devices(spec)
        for d in subs:
            if not d.calibration:
                raise RuntimeError(f"캘리브레이션 파일이 없습니다: {d.calibration_fpath} — 캘리브레이션 탭에서 만드세요")

        tap, rap, rop = make_default_processors()
        features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=tap, initial_features=create_initial_features(action=robot.action_features),
                use_videos=True),
            aggregate_pipeline_dataset_features(
                pipeline=rop, initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=True))
        # 인코더/이미지라이터 기본값은 lerobot-record 와 동일하게 DatasetRecordConfig 에서 가져옵니다
        dcfg = DatasetRecordConfig(repo_id=spec["repo_id"], single_task=spec["task"], root=spec["root"],
                                   fps=int(spec["fps"]), episode_time_s=spec["episode_time_s"],
                                   num_episodes=int(spec["num_episodes"]),
                                   push_to_hub=False, streaming_encoding=bool(spec.get("streaming_encoding", False)))
        put(phase="dataset")
        dcfg.rgb_encoder, enc_note = record_rgb_encoder(dcfg.root if spec.get("resume") else None)
        print(f"[openmimic] 영상 인코더: {enc_note}", flush=True)
        # 양팔은 robot.cameras 가 이름 충돌(wrist)로 줄어드므로 관측 키에서 셉니다
        ncam = sum(1 for v in robot.observation_features.values() if isinstance(v, tuple))
        iw_p = dcfg.num_image_writer_processes if ncam else 0
        iw_t = dcfg.num_image_writer_threads_per_camera * ncam if ncam else 0
        if spec.get("resume"):
            dataset = LeRobotDataset.resume(
                dcfg.repo_id, root=dcfg.root, batch_encoding_size=dcfg.video_encoding_batch_size,
                rgb_encoder=dcfg.rgb_encoder, depth_encoder=dcfg.depth_encoder,
                encoder_threads=dcfg.encoder_threads, streaming_encoding=dcfg.streaming_encoding,
                encoder_queue_maxsize=dcfg.encoder_queue_maxsize,
                image_writer_processes=iw_p, image_writer_threads=iw_t)
            sanity_check_dataset_robot_compatibility(dataset, robot, dcfg.fps, features)
        else:
            dataset = LeRobotDataset.create(
                dcfg.repo_id, dcfg.fps, root=dcfg.root, robot_type=robot.name, features=features,
                use_videos=True, image_writer_processes=iw_p, image_writer_threads=iw_t,
                batch_encoding_size=dcfg.video_encoding_batch_size,
                rgb_encoder=dcfg.rgb_encoder, depth_encoder=dcfg.depth_encoder,
                encoder_threads=dcfg.encoder_threads, streaming_encoding=dcfg.streaming_encoding,
                encoder_queue_maxsize=dcfg.encoder_queue_maxsize)

        put(phase="connecting")            # 시리얼 + 카메라 오픈. 카메라가 말썽이면 여기서 오래 걸립니다
        # calibrate=True 면 input() → 파이프에서 EOFError. 팔 하나씩 안전 순서로 연결합니다
        # (토크 끈 채 캘리브레이션 기록 → Goal=현재 위치 → configure). 양팔도 lerobot 이 팔별 connect 를 부릅니다.
        followers = [robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]
        leaders = [teleop.left_arm, teleop.right_arm] if hasattr(teleop, "left_arm") else [teleop]
        for d in followers:
            connect_follower(d)
        for d in leaders:
            connect_leader(d)
        # 미리보기 이름은 관측 키 기준 — 양팔이면 left_wrist / right_wrist / top 처럼 접두사가 붙습니다
        # (robot.cameras 는 호환용이라 양팔에서 이름이 겹칩니다)
        status["cams"] = [k for k, v in robot.observation_features.items() if isinstance(v, tuple)]
        preview = _Preview(robot, rd, status)

        fps, task = int(spec["fps"]), spec["task"]
        ept = spec["episode_time_s"]
        rst = int(spec.get("reset_time_s") or 0)

        # 서보 상태 감시 — 팔로워 버스의 온도·전압·보호 플래그를 record_loop 안(get_observation 직후)에서
        # 1초마다 읽습니다. 반이중 버스라 다른 스레드에서 읽으면 패킷이 섞이므로 반드시 루프와 같은 스레드에서.
        if hasattr(robot, "left_arm"):
            fbuses = [("left", robot.left_arm.bus), ("right", robot.right_arm.bus)]
        else:
            fbuses = [("", robot.bus)]
        guard = openmimic_health.HealthGuard(fbuses)
        try:
            guard.start()
        except Exception as e:      # noqa: BLE001 — 감시를 못 켜도 수집은 계속 (화면에 표시)
            logging.warning(f"서보 상태 감시를 켜지 못했습니다: {e}")
            guard = None
        obs_fn = robot.get_observation

        def guarded_obs():
            o = obs_fn()
            if guard is not None:
                why = guard.poll()
                if why:
                    # 녹화 중이던 에피소드는 버리고 수집을 끝냅니다 ('수집 끝내기' 와 같은 경로) — 이상 구간을 남기지 않음
                    logging.warning(f"서보 상태 이상으로 수집을 멈춥니다: {why}")
                    status["health_stop"] = why
                    on_key("q")
                hs = guard.state()
                status["health"] = hs
                if hs["temp"]:
                    status["temp"], status["maxtemp"] = hs["temp"], hs["maxtemp"]
            return o

        robot.get_observation = guarded_obs

        def idle(last="", auto=0):
            """대기(READY). 기록하지 않고 리더 팔로우만 유지합니다.
            dataset=None 이면 record_loop 은 add_frame 을 건너뜁니다.
            auto>0 이면 리셋 시간 — 그 시간이 지나면 '녹화 시작' 을 누른 것처럼 다음 녹화를 시작합니다 ('p' 로 멈춤)."""
            ui["start"] = ui["hold"] = False
            events["rerecord_episode"] = False    # 대기 중에 누른 '버리고 다시' 가 다음 에피소드를 버리지 않게
            put(phase="ready", t0=time.time() if auto else None, phase_len=auto, auto=bool(auto),
                episode=dataset.num_episodes, last=last)
            deadline = time.monotonic() + auto if auto else None
            while not ui["start"] and not events["stop_recording"]:
                chunk = READY_CHUNK_S
                if deadline is not None:
                    if ui["hold"]:
                        deadline = None
                        put(t0=None, phase_len=0, auto=False)
                    else:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            break
                        chunk = min(READY_CHUNK_S, left)
                record_loop(robot=robot, events=events, fps=fps,
                            teleop_action_processor=tap, robot_action_processor=rap,
                            robot_observation_processor=rop, teleop=teleop,
                            control_time_s=chunk, single_task=task)
                put()
            events["exit_early"] = False
            events["rerecord_episode"] = False
            ui["start"] = False

        with VideoEncodingManager(dataset):
            try:
                recorded = 0
                last = ""
                first = True
                while not events["stop_recording"]:
                    # 첫 에피소드는 사람이 '녹화 시작' 을 누를 때까지, 그다음부터는 리셋 시간이 있으면 그만큼 기다렸다 자동으로
                    idle(last, 0 if first else rst)
                    first = False
                    if events["stop_recording"]:
                        break
                    enc_drops["n"] = 0               # 이 에피소드에서 빠진 프레임만 셉니다
                    put(phase="record", episode=dataset.num_episodes, recorded=recorded,
                        t0=time.time(), phase_len=ept, auto=False, last="")
                    logging.info(f"Recording episode {dataset.num_episodes}")
                    record_loop(robot=robot, events=events, fps=fps,
                                teleop_action_processor=tap, robot_action_processor=rap,
                                robot_observation_processor=rop, teleop=teleop, dataset=dataset,
                                control_time_s=ept, single_task=task)
                    # 녹화 중 '수집 끝내기' → 진행 중이던 에피소드는 버립니다.
                    # 살리고 싶으면 '저장하고 다음' 을 먼저 누르면 됩니다.
                    if events["rerecord_episode"] or events["stop_recording"]:
                        logging.info("Discard episode")
                        events["rerecord_episode"] = False
                        events["exit_early"] = False
                        dataset.clear_episode_buffer()
                        last = "버림"
                        continue
                    # 시작 직후 바로 '저장하고 다음' → 프레임 0개. save_episode 가 예외를 내므로 건너뜁니다
                    if not dataset.has_pending_frames():
                        dataset.clear_episode_buffer()
                        last = "빈 에피소드 — 저장 안 함"
                        continue
                    if enc_drops["n"]:
                        logging.warning("영상 인코더가 못 따라가 프레임이 빠졌습니다 — 이 에피소드를 버립니다")
                        dataset.clear_episode_buffer()
                        enc_drops["n"] = 0
                        last = "버림 — 영상 압축이 못 따라가 프레임이 빠짐 (카메라 해상도를 낮추거나 '바로 압축' 을 끄세요)"
                        continue
                    put(phase="saving", t0=None)
                    ts = time.monotonic()
                    dataset.save_episode()
                    dt = time.monotonic() - ts
                    logging.info(f"episode {dataset.num_episodes - 1} 저장 {dt:.1f}s (영상 인코딩 포함)")
                    recorded += 1
                    last = f"episode {dataset.num_episodes - 1} 저장 ({dt:.0f}초)"
                    put(recorded=recorded)
            finally:
                # 팔부터 놓습니다 — with 를 빠져나가며 VideoEncodingManager 가 finalize(영상 마무리)를 하는 동안
                # 팔로워가 토크가 걸린 채(리더도 안 따라감) 남지 않게, 그리고 두 번째 '중지'(SIGKILL)에도 토크가 남지 않게.
                release_arms()
    except Exception as e:
        logging.exception("record worker failed")
        put(phase="error", err=f"{type(e).__name__}: {e}")
        rc = 1
    finally:
        alive["on"] = False
        release_arms()      # 녹화 루프 전에 실패했으면 여기서 (이미 놓았으면 아무것도 안 함)
        if preview is not None:
            preview.stop()
        put(phase="finalizing", t0=None)
        if dataset is not None:
            try:
                dataset.finalize()
            except Exception as e:
                logging.exception("finalize failed")
                put(err=f"finalize: {e}")
        _drop_empty_new_dataset(spec)
        put(phase="error" if rc else "done")
    return rc


def _drop_empty_new_dataset(spec):
    """새로 만든 데이터셋에 저장된 에피소드가 하나도 없으면 폴더를 지웁니다 — 연결 실패 등으로 바로 끝났을 때
    빈 데이터셋이 남아 같은 이름으로 다시 시작하지 못하는 일을 막습니다. 이어서 수집(resume)은 건드리지 않습니다."""
    if spec.get("resume") or not spec.get("root"):
        return
    root = Path(spec["root"])
    if not root.is_dir() or root.parent.resolve() != DATA_ROOT.resolve():
        return
    info = load_json(root / "meta/info.json", {})
    if info.get("total_episodes", 0):
        return
    try:
        P.remove_dir(root)
        print(f"[openmimic] 저장된 에피소드가 없어 빈 데이터셋 폴더를 지웠습니다: {root.name}", flush=True)
    except OSError as e:
        print(f"[openmimic] 빈 데이터셋 폴더를 지우지 못했습니다 ({root.name}): {e}", flush=True)


def worker_main(kind, jid):
    if not safe_name(jid):
        print("bad jid", file=sys.stderr)
        return 2
    if kind == "record":
        return worker_record(jid)
    print(f"unknown worker kind: {kind}", file=sys.stderr)
    return 2


COLLECT_RUN_HTML = WEB.render("collect_run.html")



# ----------------------------- 페이지: Jobs ----------------------------------
JOBS_RECENT = 10        # 작업 탭에 펼쳐 보이는 끝난 작업 수 — 나머지는 접어 둡니다
# 일괄 지우기에서 남기는 작업 — 학습 그래프·모델의 학습 이력·실행 기록·OpenVINO 변환 결과가 이 기록을 읽습니다
JOBS_KEEP_KINDS = ("train", "cloudtrain", "rollout", "ovconvert")


@app.get("/jobs", response_class=HTMLResponse)
def jobs_page():
    jobs = [j for j in jobs_index() if j["kind"] != "sim"]       # 예전 판의 가상 장치 작업은 숨김
    jobs.sort(key=lambda j: j.get("started", ""), reverse=True)
    live = [j for j in jobs if j["alive"]]
    done = [j for j in jobs if not j["alive"]]

    def _row(j):
        label = JOB_KIND_LABEL.get(j["kind"], j["kind"])
        if j["alive"]:
            st = '<span class="badge b-run"><span class=jobk>실행 중</span></span>'
            act = f'<button class=danger onclick="kill({jsattr(j["id"])})">중지</button>'
        else:
            st = '<span class=badge><span class=jobk>끝남</span></span>'
            act = row_menu([("로그 보기", f"/jobs/{j['id']}", None, False, ""),
                            ("기록 삭제", None, f"delJob({jsattr(j['id'])})", True, "")])
        return (f'<tr><td><a href="/jobs/{esc(j["id"])}" class=mono title="로그 보기">{esc(j["id"])}</a></td>'
                f'<td><span class=jobk>{esc(label)}</span></td><td>{st}</td>'
                f'<td class=mono style="color:var(--muted)">{esc(j.get("started", ""))}</td>'
                f'<td style="text-align:right">{act}</td></tr>')
    head = '<tr><th>ID</th><th>종류</th><th>상태</th><th>시작</th><th></th></tr>'
    body = "".join(_row(j) for j in live + done[:JOBS_RECENT])
    if not body:
        body = '<tr><td colspan=5 class=muted>작업 기록 없음</td></tr>'
    older = ""
    if len(done) > JOBS_RECENT:
        older = (f'<details class=more style="margin-top:10px"><summary>이전 작업 보기 ({len(done) - JOBS_RECENT})</summary>'
                 f'<div class=card style="margin-top:8px"><table>{head}'
                 + "".join(_row(j) for j in done[JOBS_RECENT:]) + '</table></div></details>')
    ndel = sum(1 for j in done if j["kind"] not in JOBS_KEEP_KINDS)
    clear = (f'<button onclick="clearDone()">끝난 작업 기록 지우기 ({ndel})</button>' if ndel else '')
    return f"""{CSS}{nav_html('jb')}<div class=wrap>
    <p class=eyebrow>백그라운드 작업</p><h2>작업</h2>
    <div class=toolbar style="margin-bottom:10px">{clear}
      <span class=muted>ID 를 누르면 로그 · 중지 1회 = 정상 종료, 한 번 더 = 강제 종료</span></div>
    <div class=card><table>{head}{body}</table></div>{older}</div>
    <script>
    async function kill(id){{ await fetch('/api/kill/'+id,{{method:'POST'}}); setTimeout(()=>location.reload(),1500); }}
    async function delJob(id){{ await fetch('/api/deljob/'+id,{{method:'POST'}}); location.reload(); }}
    async function clearDone(){{
      if(!confirm('끝난 수집·편집·업로드 작업의 기록과 로그를 지웁니다. 학습·실행·변환 기록은 모델 화면에서 쓰므로 남깁니다. 계속할까요?')) return;
      const d=await (await fetch('/api/deljobs_done',{{method:'POST'}})).json();
      if(d.error) alert(d.error); location.reload();
    }}
    {'setTimeout(()=>location.reload(), 5000);' if live else ''}
    </script>"""


@app.get("/jobs/{jid}", response_class=HTMLResponse)
def job_log(jid: str):
    if not safe_name(jid):
        return HTMLResponse(f"{CSS}{nav_html('jb')}<div class=wrap>잘못된 작업 id</div>", 400)
    j = load_json(JOB_DIR / f"{jid}.json", {})
    txt = ""
    try:
        with open(j["log"], "rb") as f:             # 끝부분만 읽습니다 — 학습 로그는 수 MB
            f.seek(max(-65536, -os.path.getsize(j["log"])), 2)
            txt = collapse_cr(f.read().decode(errors="ignore"))[-8000:]
    except Exception:
        pass
    alive = job_alive(j) if j else False
    return f"""{CSS}{nav_html('jb')}<div class=wrap>
    <p class=eyebrow>작업 로그</p><h2 class=mono style="font-size:17px">{esc(jid)}</h2>
    <pre style="max-height:none">{esc(txt) or '(로그 없음)'}</pre>
    <p class="muted mono">cmd: {esc(j.get('cmd', ''))}</p>
    {'<script>setTimeout(()=>location.reload(),5000)</script>' if alive else ''}</div>"""


@app.post("/api/kill/{jid}")
def api_kill(jid: str, force: int = 0):
    ok = kill_job(jid, force=bool(force))
    return {"ok": ok, "signal": "SIGKILL" if force else "SIGINT"}


@app.post("/api/deljob/{jid}")
def api_deljob(jid: str):
    ok = delete_job(jid)
    return {"ok": ok} if ok else JSONResponse({"error": "실행 중인 작업"}, status_code=400)


@app.post("/api/deljobs_done")
def api_deljobs_done():
    """끝난 작업 기록·로그를 한 번에 지웁니다. 실행 중인 작업은 delete_job 이 거절하고, JOBS_KEEP_KINDS 는 남깁니다."""
    n = sum(1 for j in jobs_index() if not j["alive"] and j["kind"] not in JOBS_KEEP_KINDS and delete_job(j["id"]))
    return {"ok": True, "deleted": n}


# ----------------------------- 비디오 서빙 -----------------------------------
@app.get("/videos/{ds}/{rest:path}")
def serve_video(ds: str, rest: str):
    if not safe_name(ds):
        return JSONResponse({"error": "not found"}, status_code=404)
    p = (DATA_ROOT / ds / "videos" / rest).resolve()
    if not _within(p, DATA_ROOT / ds / "videos") or not p.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p, media_type="video/mp4")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        sys.exit(worker_main(sys.argv[2], sys.argv[3]))
    leave_old_sim_env()
    start_update_checker()
    print(f"data : {DATA_ROOT}\nouts : {OUT_ROOT}\njobs : {JOB_DIR}\nrun  : {RUN_DIR}")
    print(f"conf : {CONFIG_FILE}  (mode={CFG['mode']}, arms={SIDES}, cams={list(CAM_SPECS)})")
    for u in lan_urls(PORT):
        print(f"open : {u}?token={AUTH_TOKEN}   (token: {TOKEN_FILE})" if AUTH_TOKEN
              else f"open : {u}   (인증 없음 — 켜려면 OPENMIMIC_AUTH=on)")
    print(f"calib: {CALIB_ROOT}")
    if calib_root_warning():
        print("!! " + calib_root_warning())
    import importlib.util
    if not any(importlib.util.find_spec(m) for m in ("websockets", "wsproto")):
        # uvicorn 은 WebSocket 라이브러리가 없으면 경고만 하고 /ws/* 를 404 로 거부합니다 → 제어 탭이 연결되지 않음
        print("!! WebSocket 라이브러리가 없습니다 — 제어 탭이 동작하지 않습니다. "
              "openmimic 환경에서: pip install \"websockets>=12\" 후 다시 실행하세요")
    uvicorn.run(app, host="0.0.0.0", port=PORT, access_log=False)   # 폴링 요청마다 콘솔 줄이 쌓이지 않게
