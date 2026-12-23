"""가상 팔 — 팔·카메라 없이 셋업부터 실행까지 해 보는 기능의 서버 쪽 (켜기·끄기 · 화면 막대 · 자동 시연 · 성공 판정).

기본은 꺼짐이고, 꺼져 있으면 이 파일은 아무것도 바꾸지 않습니다 (시리얼·카메라 클래스도 원래 그대로).
켜면 tools_virtualarm.py 를 작업(virtual)으로 띄우고, 가상 포트·카메라만 든 환경으로 바꿉니다. 설정에 "virtual": {"prev": 전에 쓰던 환경}
이 있으면 가상 팔을 쓰는 중입니다. 끄거나 OpenMimic 을 다시 켜면 전에 쓰던 환경으로 돌아갑니다.

실제 팔과 섞이지 않게 하는 규칙
  - 포트·카메라 이름은 virtual://…, 캘리브레이션 id 는 virtual_…, 카메라 이름(데이터셋·모델의 입력 이름)은 virtual_top · virtual_wrist
  - 켜져 있는 동안에는 가상 포트만 목록에 나오고, 환경·프로젝트·기종을 바꾸는 요청(LOCKED)은 받지 않습니다
  - 가상 데이터·모델인지는 카메라 이름으로 알아봅니다 (is_virtual_features) — 이름을 바꾸거나 다른 기기로 옮겨도 그대로

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse

import main as om
import openmimic_platform as P
import openmimic_virtual_cam as VC
import openmimic_virtual_serial as VS
import openmimic_web as WEB

app = om.app

TOOL = Path(__file__).resolve().parent / "tools_virtualarm.py"
CAM = {"width": 320, "height": 240, "fps": 30}
TASK = "Pick up the red cube and place it on the green square"
DEMO_S = 16                         # 자동 시연(약 14초)이 다 들어가는 에피소드 길이
LOCK_MSG = "가상 팔을 쓰는 중입니다 — 화면 아래 '가상 팔 끄기' 를 누른 뒤 하세요"
# 가상 팔을 쓰는 동안 받지 않는 요청 — 실제 팔 설정을 고치거나 다른 환경으로 바꾸는 것
LOCKED = {"/api/setup/config", "/api/wizard/robot", "/api/wizard/mode", "/api/setup/motors/start", "/api/wizard/import_calib",
          "/api/envs/activate", "/api/envs/save_as", "/api/envs/rename", "/api/envs/delete",
          "/api/projects/save", "/api/projects/activate", "/api/projects/delete"}
AUTO_HTML = ('<p><label><input type=checkbox id=virtual_auto checked> <b>자동 시연으로 모으기</b> — 가상 리더가 큐브를 집어 초록 칸에 놓고, '
             '성공한 것만 저장합니다. 목표 에피소드 수가 차면 스스로 끝납니다</label></p>\n')
_FEATURE = re.compile(r"observation\.images\.(left_|right_)?virtual_")


# ----------------------------- 상태 ------------------------------------------
def active(cfg=None):
    """지금 설정이 가상 팔용인지 (프로세스가 죽어 있어도 참)."""
    c = om.CFG if cfg is None else cfg
    return isinstance((c or {}).get("virtual"), dict)


def state():
    """가상 팔 프로세스가 살아 있으면 상태 파일 내용, 아니면 {}."""
    return VS.state()


def physics():
    """큐브 과제(물리 시뮬레이션)를 쓸 수 있으면 상태, 아니면 None."""
    if not active():
        return None
    st = state()
    return st if st.get("physics") else None


def is_virtual_features(names):
    """데이터셋 features 나 정책 input_features 의 이름들이 가상 카메라 것인지."""
    return any(_FEATURE.match(str(n)) for n in names or [])


def is_virtual_dataset(info):
    return is_virtual_features((info or {}).get("features") or {})


def is_virtual_model(rel):
    return is_virtual_features(om.load_json(om.OUT_ROOT / rel / "config.json", {}).get("input_features") or {})


def dataset_mismatch(info):
    """이 데이터셋을 지금 팔에서 쓰면 안 되는 까닭 (괜찮으면 '')."""
    v = is_virtual_dataset(info)
    if v and not active():
        return "가상 팔로 모은 데이터입니다 — 실제 팔에서는 쓰지 않습니다 (가상 팔을 켜고 하세요)"
    if active() and not v:
        return "실제 팔로 모은 데이터입니다 — 가상 팔을 끈 뒤 하세요"
    return ""


def model_mismatch(rel):
    if is_virtual_model(rel) and not active():
        return "가상 팔 데이터로 학습한 모델입니다 — 실제 팔에서는 실행하지 않습니다 (가상 팔을 켜고 하세요)"
    return ""


def hooks(on):
    """이 프로세스에서 virtual://… 포트·카메라를 열 수 있게 하거나(켤 때) 원래대로 되돌립니다(끌 때)."""
    for m in (VS, VC):
        (m.install if on else m.uninstall)()


def ports():
    """가상 보드 목록 (list_serial_ports 와 같은 모양)."""
    used = {}
    for side, arm in om.ARM_CFGS.items():
        for role in ("follower", "leader"):
            used.setdefault(arm.get(f"{role}_port"), []).append(f"{side}/{role}" if om.BIMANUAL else role)
    return [{"dev": p["path"], "by_id": "", "by_path": p["path"], "usb": {}, "label": p.get("label", "가상 팔"),
             "used_by": used.get(p["path"], [])} for p in state().get("ports", [])]


# ----------------------------- 켜기 · 끄기 -------------------------------------
def _env_free(name):
    """가상 팔용 환경 이름 — 사람이 같은 이름으로 만들어 둔 환경이 있으면 피합니다."""
    base, n = name, 2
    while om._env_file(name).exists() and not active(om.load_json(om._env_file(name), {})):
        name, n = f"{base}-{n}", n + 1
    return name


def _config(st, prev):
    cfg = json.loads(json.dumps(om.DEFAULT_CONFIG))
    ports_ = {p["name"]: p["path"] for p in st["ports"]}
    cams = {c["name"]: dict(CAM, index_or_path=c["path"]) for c in st["cams"]}
    arms = []
    for side in ("main",) if st["mode"] == "single" else ("left", "right"):
        sfx = "" if side == "main" else f"_{side}"
        arms.append({"side": side, "follower_port": ports_[f"{side}_follower"], "leader_port": ports_[f"{side}_leader"],
                     "follower_id": f"virtual_follower{sfx}", "leader_id": f"virtual_leader{sfx}",
                     "cameras": {"virtual_wrist": cams["wrist" if side == "main" else f"{side}_wrist"]}})
    cfg.update({"robot": st["robot"], "mode": st["mode"], "virtual": {"prev": prev}, "arms": arms, "cameras": {"virtual_top": cams["top"]}, "default_task": TASK,
                "env_name": _env_free(f"virtual-{st['robot']}-{st['mode']}")})
    return cfg


def _write_calibration(cfg, st):
    """가상 팔 전용 캘리브레이션 파일(virtual_*.json)을 새로 씁니다 — 켜자마자 제어·수집을 할 수 있게."""
    if om.kind(cfg)["calib"] == "factory":
        lo, hi = [0] * 6, [4095] * 6
    else:
        lo, hi = st.get("ranges") or ([2048 - 900] * 6, [2048 + 900] * 6)
    for a in cfg["arms"]:
        for role in ("follower", "leader"):
            board = next(p for p in st["ports"] if p["path"] == a[f"{role}_port"])
            f = om.calib_file(role, a[f"{role}_id"], om.kind(cfg))
            f.parent.mkdir(parents=True, exist_ok=True)
            om.save_json(f, {j: {"id": board["ids"][i], "drive_mode": 0, "homing_offset": 0, "range_min": lo[i], "range_max": hi[i]}
                             for i, j in enumerate(om.CTL_JOINTS)})


def _kill():
    """가상 팔 프로세스를 끄고 없어질 때까지 기다립니다."""
    st = state()
    for j in [j for j in om.jobs_index() if j["kind"] == "virtual" and j["alive"]]:
        om.kill_job(j["id"])
    end = time.monotonic() + 4
    while state() and time.monotonic() < end:
        time.sleep(0.1)
    if state():                                       # 작업 기록이 없거나 정리 요청을 못 들음
        for j in [j for j in om.jobs_index() if j["kind"] == "virtual" and j["alive"]]:
            om.kill_job(j["id"], force=True)
        try:
            P.terminate(st["pid"])
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.3)
    if not state():
        P.unlink(VS.STATE_FILE)


def _leave():
    """전에 쓰던(실제 팔) 환경으로. 반환: 돌아간 환경 이름."""
    prev = (om.CFG.get("virtual") or {}).get("prev") or om.DEFAULT_ENV
    mine = om.env_name()
    for name in dict.fromkeys((prev, om.DEFAULT_ENV)):
        cfg = om.load_json(om._env_file(name), None) if name != mine else None
        if isinstance(cfg, dict):                     # 전에 쓰던 설정 그대로 — 지금 검증에 걸리는 값이 있어도 지우지 않습니다
            om._write_active_config(dict(cfg, env_name=name))
            break
    else:                                             # 돌아갈 환경이 없으면 포트를 비운 기본 환경
        om._write_active_config(dict(json.loads(json.dumps(om.DEFAULT_CONFIG)), env_name=om.DEFAULT_ENV))
        if not om._env_file(om.DEFAULT_ENV).exists():
            om.sync_active_env()
    f = om._env_file(mine)
    if active(om.load_json(f, {})):                   # 가상 팔용으로 만든 파일일 때만
        P.unlink(f)
    return om.env_name()


def start(robot, mode):
    if robot not in om.ROBOT_KINDS or mode not in ("single", "bimanual"):
        raise ValueError("기종·구성 값이 잘못됐습니다")
    if active() and state():
        raise ValueError("가상 팔이 이미 켜져 있습니다")
    busy = om.robot_busy()
    if busy:
        raise ValueError(f"팔을 쓰는 중입니다 ({busy['id']}) — 끝낸 뒤 켜세요")
    miss = om.plugin_missing(om.ROBOT_KINDS[robot]) if mode == "bimanual" else []
    if miss:
        raise ValueError("양팔 OMX 플러그인이 설치돼 있지 않습니다 — 한팔을 고르세요")
    _kill()
    for j in [j for j in om.jobs_index() if j["kind"] == "virtual" and not j["alive"]]:
        om.delete_job(j["id"])                        # 켤 때마다 기록이 쌓이지 않게
    jid = om.start_job("virtual", [sys.executable, str(TOOL), "--robot", robot, "--mode", mode, "--parent", str(os.getpid()),
                                   "--cam", f"{CAM['width']}x{CAM['height']}"], cwd=str(TOOL.parent))
    st, end = {}, time.monotonic() + 60
    while time.monotonic() < end:
        st = state()
        if st.get("ports") or not om.job_alive(om.load_json(om.JOB_DIR / f"{jid}.json", {})):
            break
        time.sleep(0.1)
    if not st.get("ports"):
        om.kill_job(jid, force=True)
        raise RuntimeError("가상 팔을 켜지 못했습니다\n\n" + om.log_tail(jid)[-600:])
    try:
        prev = (om.CFG["virtual"].get("prev") or om.DEFAULT_ENV) if active() else om.env_name()
        cfg = _config(st, prev)
        err = om.validate_config(cfg)
        if err:
            raise RuntimeError(f"가상 팔 설정 오류: {err}")
        _write_calibration(cfg, st)
        if not active():
            om.sync_active_env()                      # 실제 팔 설정을 그 환경 파일에 보관
        hooks(True)
        om._write_active_config(cfg)
    except Exception:
        _kill()
        if not active():
            hooks(False)
        raise
    return {"ok": True, "env": om.env_name()}


def stop():
    busy = om.robot_busy()       # 수집·실행·제어 탭·캘리브레이션 — 쓰는 중에 팔이 사라지지 않게
    if active() and busy:
        raise ValueError(f"가상 팔을 쓰는 중입니다 ({busy['id']}) — 끝낸 뒤 끄세요")
    _kill()
    if active():
        _leave()
        hooks(False)
    return {"ok": True, "env": om.env_name()}


def boot():
    """서버를 켤 때 한 번 — 가상 팔은 끄고 전에 쓰던 환경으로. 수집·실행이 가상 팔을 쓰는 중이면 그대로 이어 갑니다."""
    if active() and state() and om.busy_with(om.ARM_JOB_KINDS):
        hooks(True)
        send(f"parent {os.getpid()}")
        ro = om.busy_with(("rollout",))
        if ro:
            from openmimic_routes_run import job_ckpt_rel
            start_watch(ro["id"], job_ckpt_rel(ro), whole=False)
        return
    if state():
        _kill()
    if active():
        print(f"[openmimic] 가상 팔을 끄고 '{_leave()}' 환경으로 돌아왔습니다")


def send(line):
    """tools_virtualarm.py 에 명령 한 줄."""
    VS.VDIR.mkdir(parents=True, exist_ok=True)
    with open(VS.VDIR / "cmd", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ----------------------------- 화면 조각 ---------------------------------------
def _label():
    return f"{om.kind()['label']} {'양팔' if om.BIMANUAL else '한팔'}"


def chip_html():
    """상단바 — 프로젝트 칩 자리에 '가상 팔' 표시."""
    return (f'<a href="/setup" class=chip title="실제 팔이 아닙니다 — 화면 아래 막대에서 끕니다"><span class="badge b-virtual">가상 팔'
            f'<span class=chipsub> · {om.esc(_label())}</span></span></a>')


def bar_html():
    """가상 팔을 쓰는 동안 모든 화면 아래에 뜨는 막대. 꺼져 있으면 빈 문자열."""
    if not active():
        return ""
    st = state()
    if not st:
        return WEB.render("virtual_bar_off.html", robot=om.js(om.robot_key()), mode=om.js(om.CFG["mode"]))
    moves = faults = ""
    for i, p in enumerate(st["ports"], 1):
        who = {"left": "왼팔 ", "right": "오른팔 "}.get(p["side"], "") + ("팔로워" if p["role"] == "follower" else "리더")
        moves += f'<button type=button onclick="vaCmd({{cmd:\'w\',board:{i}}})">{who} 끝까지 움직이기 (4초)</button>'
        if p["role"] == "follower":
            faults += (f'<button type=button onclick="vaCmd({{cmd:\'t\',board:{i},value:68}})">{who} 과열 (68°C)</button>'
                       f'<button type=button onclick="vaCmd({{cmd:\'v\',board:{i},value:9}})">{who} 전압 강하 (9 V)</button>'
                       f'<button type=button onclick="vaCmd({{cmd:\'ok\',board:{i}}})">{who} 정상으로</button>')
    return WEB.render("virtual_bar.html", label=om.esc(_label()), moves=moves, faults=faults,
                      task_hidden="" if st.get("physics") else "hidden", physics=om.js(bool(st.get("physics"))),
                      auto=om.js(bool(st.get("auto"))),
                      auto_label="리더 계속 움직이기 끄기" if st.get("auto") else "리더 계속 움직이기 켜기")


def card_html():
    """로봇 › 포트·카메라와 셋업 마법사 맨 위 카드."""
    if active():
        return WEB.render("virtual_card_on.html", label=om.esc(_label()))
    robots = "".join(f'<option value="{k}"{" selected" if k == om.robot_key() else ""}>{om.esc(v["label"])}</option>'
                     for k, v in om.ROBOT_KINDS.items())
    return WEB.render("virtual_card.html", robots=robots)


def setup_page():
    """가상 팔을 쓰는 동안의 로봇 › 포트·카메라 — 무엇이 연결돼 있는지만 보여 줍니다."""
    rows = "".join(f'<tr><td>{om.esc(p["label"])}</td><td class=mono>{om.esc(p["dev"])}</td></tr>' for p in ports())
    rows += "".join(f'<tr><td>가상 카메라</td><td class=mono>{om.esc(n)}</td></tr>' for n in om.CAM_SPECS)
    return WEB.render("virtual_setup.html", CSS=om.CSS, nav_html=om.nav_html("st"), card=card_html(), rows=rows)


# ----------------------------- 실행 결과 자동 판정 ----------------------------------
def rollout_spec(duration):
    """실행을 시작할 때 — 큐브를 새로 놓고, 판정에 쓸 값을 작업에 남깁니다. 큐브 과제가 아니면 None."""
    st = physics()
    if not st:
        return None
    send("reset")
    return {"virtual_task": True, "resets0": int((st.get("task") or {}).get("resets", 0)), "duration": duration}


def watch(jid, rel, spec, whole=True):
    """실행이 끝날 때까지 지켜보다 결과를 적습니다 (화면을 닫아도 되게 서버 스레드에서).
    성공하면 성공으로 적고 실행을 끝내고, 시간이 다 되도록 성공이 없으면 실패로 적습니다.
    사람이 먼저 적었거나 중간에 멈춘 실행, 처음부터 지켜보지 못한 실행(whole=False)의 실패는 적지 않습니다."""
    f = om.JOB_DIR / f"{jid}.json"
    while om.job_alive(om.load_json(f, {})):
        task = state().get("task") or {}
        if task.get("success") and int(task.get("resets", 0)) > spec["resets0"]:
            _record(jid, rel, "success")
            om.kill_job(jid)                          # 중지 버튼과 같은 경로 — 시작 자세로 돌아가며 끝냅니다
            return
        time.sleep(0.5)
    st = om.load_json(om.run_dir(jid) / "status.json", {})
    if whole and spec["duration"] and st.get("phase") == "done" and float(st.get("elapsed") or 0) >= spec["duration"] - 2:
        _record(jid, rel, "fail")


def _record(jid, rel, result):
    with om.META_LOCK:
        trials = om.load_trials()
        lst = trials.setdefault(rel, [])
        if not any(x.get("job") == jid for x in lst):
            lst.append({"t": time.strftime("%F %T"), "result": result, "job": jid, "auto": "virtual", "env": om.env_name()})
            om.save_json(om.TRIALS_FILE, trials)


def start_watch(jid, rel, whole=True):
    spec = om.load_json(om.JOB_DIR / f"{jid}.json", {}).get("spec") or {}
    if spec.get("virtual_task"):
        threading.Thread(target=watch, args=(jid, rel, spec, whole), daemon=True).start()


def judged(j, mine):
    """실행 화면에 보일 자동 판정 — 큐브 과제가 아니면 None."""
    if not (j.get("spec") or {}).get("virtual_task"):
        return None
    return {"result": next((x["result"] for x in mine if x.get("auto") == "virtual"), "")}


# ----------------------------- API --------------------------------------------
@app.get("/api/virtual")
def api_virtual():
    st = state() if active() else {}
    return {"active": active(), "on": bool(st), "physics": bool(st.get("physics")), "auto": bool(st.get("auto")),
            "task": st.get("task") or None}


@app.post("/api/virtual/start")
async def api_virtual_start(req: Request):
    b = await om.jbody(req)
    try:
        return await asyncio.to_thread(start, b.get("robot"), b.get("mode"))
    except (ValueError, RuntimeError, OSError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/virtual/stop")
async def api_virtual_stop():
    try:
        return await asyncio.to_thread(stop)
    except (ValueError, OSError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/virtual/cmd")
async def api_virtual_cmd(req: Request):
    b = await om.jbody(req)
    st = state() if active() else {}
    if not st:
        return JSONResponse({"error": "가상 팔이 꺼져 있습니다"}, status_code=400)
    cmd, n, note = b.get("cmd"), b.get("board"), ""
    if cmd == "auto":
        send("a on" if b.get("on") else "a off")
    elif cmd in ("demo", "reset"):
        if not st.get("physics"):
            return JSONResponse({"error": "큐브 과제는 SO-ARM101 한팔 가상 팔에서만 됩니다"}, status_code=400)
        if cmd == "demo" and om.busy_with(("rollout", "replay")):
            return JSONResponse({"error": "실행 중에는 모델이 팔을 움직입니다 — 끝난 뒤 하세요"}, status_code=400)
        rec = om.busy_with(("record",))
        if rec and (rec.get("spec") or {}).get("virtual_auto"):
            return JSONResponse({"error": "자동 시연으로 모으는 중입니다 — 저절로 이어집니다"}, status_code=400)
        send("demo new" if cmd == "demo" else "reset")
        if cmd == "demo" and not om.busy_with(("record",)) and not any(a.follow for a in om.ARMS.values()):
            note = "리더만 움직입니다 — 제어 탭에서 '리더 팔로우 켜기' 를 누르면 팔로워가 따라 합니다"
    elif cmd in ("w", "v", "t", "ok") and type(n) is int and 1 <= n <= len(st["ports"]):
        v = b.get("value")
        if cmd == "w":
            send(f"w {n}")
        elif cmd == "ok":
            send(f"t {n} 32\nv {n} 12")
        elif type(v) not in (int, float) or not 0 <= v <= (25 if cmd == "v" else 120):
            return JSONResponse({"error": "값이 잘못됐습니다"}, status_code=400)
        else:
            send(f"{cmd} {n} {v}")
    else:
        return JSONResponse({"error": "명령이 잘못됐습니다"}, status_code=400)
    return {"ok": True, "note": note}
