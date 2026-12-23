"""셋업(포트 · 카메라) · 셋업 마법사 · 환경 · 캘리브레이션 화면과 API.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import json
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값
import openmimic_platform as P
import openmimic_web as WEB

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- 페이지: Setup (포트/카메라) -----------------------------------------
@app.get("/setup", response_class=HTMLResponse)
def setup_page():
    if om.VA.active():                    # 가상 팔을 쓰는 동안은 실제 팔 설정 화면 대신
        return om.VA.setup_page()
    return om.CSS + om.nav_html("st") + SETUP_HTML.replace("<!--virtual-->", om.VA.card_html(), 1)


@app.get("/api/setup/state")
def api_setup_state():
    busy = om.robot_busy()
    return {"config": om.CFG, "ports": om.list_serial_ports(), "calib": om.calib_status(),
            "busy": f"{busy['id']} 실행 중" if busy else "", "platform": P.platform_name()}


@app.get("/api/setup/ports")
def api_setup_ports():
    return {"ports": om.list_serial_ports()}


@app.get("/api/setup/cameras")
def api_setup_cameras():
    # 제어 탭은 팔을 먼저 연결하고(약 1초) 카메라를 엽니다 — 그 사이(CTL_OWNER 만 잡힌 상태)에 스캔이 카메라를 잡으면 제어 탭이 못 엽니다
    if om.CAMS.on or om.CTL_OWNER is not None or om.busy_with(om.ARM_JOB_KINDS):
        return JSONResponse({"error": "카메라 사용 중 — 제어 탭·수집·실행을 먼저 종료하세요"}, status_code=400)
    return {"cameras": om.list_video_devices()}


@app.post("/api/setup/probe")
async def api_setup_probe(req: Request):
    b = await om.jbody(req)
    port = om.bstr(b, "port")
    if not om.serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    if om.WATCH.on:
        return JSONResponse({"error": "포트 감시 중에는 probe 불가 — 감시를 먼저 중지하세요"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        return await asyncio.to_thread(om.probe_port, port, bool(b.get("full")))
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)


@app.post("/api/setup/watch")
async def api_setup_watch_start(req: Request):
    b = await om.jbody(req)
    ports = [p for p in (b.get("ports") or []) if om.serial_path_ok(p)]
    if not ports:
        return JSONResponse({"error": "감시할 포트가 없습니다"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    await asyncio.to_thread(om.WATCH.start, ports[:8])
    return {"ok": True, "ports": ports[:8]}


@app.get("/api/setup/watch")
def api_setup_watch_state():
    return {"on": om.WATCH.on, "state": om.WATCH.state}


@app.post("/api/setup/watch/stop")
async def api_setup_watch_stop():
    await asyncio.to_thread(om.WATCH.stop)
    return {"ok": True}


@app.get("/api/setup/camsnap")
def api_camsnap(dev: str):
    jpg = om.CAM_SNAPS.get(om._snap_key(dev))
    if not jpg:
        return JSONResponse({"error": "스냅샷 없음 — 카메라 스캔을 먼저 하세요"}, status_code=404)
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/setup/motors")
def api_motors_state():
    return om.MOTORSETUP.state()


@app.post("/api/setup/motors/start")
async def api_motors_start(req: Request):
    b = await om.jbody(req)
    port = om.bstr(b, "port")
    if not om.serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        role = b.get("role") if b.get("role") in ("follower", "leader") else "follower"
        await asyncio.to_thread(om.MOTORSETUP.start, port, role)
    except Exception as e:
        om.MOTORSETUP.stage = "error"
        om.MOTORSETUP.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": om.MOTORSETUP.err}, status_code=400)
    return {"ok": True}


@app.post("/api/setup/motors/write")
async def api_motors_write(req: Request):
    b = await om.jbody(req)
    expect = b.get("name") if isinstance(b.get("name"), str) else None
    try:
        await asyncio.to_thread(om.MOTORSETUP.write_current, expect)
        om.MOTORSETUP.err = ""
    except Exception as e:
        om.MOTORSETUP.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": om.MOTORSETUP.err}, status_code=400)
    return {"ok": True, "last": om.MOTORSETUP.last}


@app.post("/api/setup/motors/cancel")
async def api_motors_cancel():
    await asyncio.to_thread(om.MOTORSETUP.cancel)
    return {"ok": True}


@app.get("/api/setup/armcheck")
def api_armcheck_state():
    return om.ARMCHECK.state()


@app.post("/api/setup/armcheck/start")
async def api_armcheck_start(req: Request):
    b = await om.jbody(req)
    port = om.bstr(b, "port")
    if not om.serial_path_ok(port):
        return JSONResponse({"error": P.serial_port_hint()}, status_code=400)
    role = b.get("role") if b.get("role") in ("leader", "follower") else ""
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        await asyncio.to_thread(om.ARMCHECK.start, port, role, bool(b.get("sweep")))
    except Exception as e:
        om.ARMCHECK.fail(e)
        return JSONResponse({"error": str(e), "state": om.ARMCHECK.state()}, status_code=400)
    return {"ok": True, "state": om.ARMCHECK.state()}


@app.post("/api/setup/armcheck/finish")
async def api_armcheck_finish():
    try:
        await asyncio.to_thread(om.ARMCHECK.finish)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "state": om.ARMCHECK.state()}


@app.post("/api/setup/armcheck/cancel")
async def api_armcheck_cancel():
    await asyncio.to_thread(om.ARMCHECK.cancel)
    return {"ok": True, "state": om.ARMCHECK.state()}


# ----------------------------- 셋업 마법사 ------------------------------------------------------
WIZARD_FILE = om.PROJ / "openmimic_wizard.json"     # {환경: {"side|role": {verified, verified_ts, port}}}


def _wiz_load():
    d = om.load_json(WIZARD_FILE, {})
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
    ports = om.list_serial_ports()
    w = _wiz_load().get(om.env_name(), {})
    cal = om.calib_status()
    slots = []
    for side, arm in om.ARM_CFGS.items():
        for role in ("follower", "leader"):
            port = arm.get(f"{role}_port") or ""
            pe = _port_entry(ports, port)
            c = cal[side][role]
            mtime = Path(c["path"]).stat().st_mtime if c["ok"] else 0
            v = w.get(f"{side}|{role}", {})
            fresh = bool(v.get("verified")) and v.get("verified_ts", 0) >= mtime and v.get("port") == port
            dg = om.ARMCHECK.history.get(port) if port else None
            # 보드 캘리브레이션 판정은 범위 기록형(SO-ARM101)만 — OMX 는 공장값이 곧 캘리브레이션
            ee = (dg or {}).get("eeprom") if om.kind()["calib"] == "range" else None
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
    busy = om.robot_busy()
    k = om.kind()
    return {"robot": om.robot_key(), "robot_label": k["label"], "calib_kind": k["calib"], "unit": k["unit"],
            "robots": {r: v["label"] for r, v in om.ROBOT_KINDS.items()},
            "plugin_missing": om.plugin_missing(k) if om.CFG["mode"] == "bimanual" else [],
            "mode": om.CFG["mode"], "env": om.env_name(), "slots": slots, "ports": ports,
            "cameras": list(om.CAM_SPECS), "urdf": (om.URDF_DIR / k["urdf"]).exists(), "kind3d": om.kind3d(),
            "views": {sd: a.get("view") for sd, a in om.ARM_CFGS.items()},
            "busy": busy["id"] if busy else ""}


@app.get("/api/wizard/state")
def api_wizard_state():
    return wizard_state()


@app.post("/api/wizard/assign")
async def api_wizard_assign(req: Request):
    b = await om.jbody(req)
    side, role, dev = b.get("side"), b.get("role"), om.bstr(b, "dev")
    if side not in om.ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지정하세요"}, status_code=400)
    pe = _port_entry(om.list_serial_ports(), dev)
    if pe is None:
        return JSONResponse({"error": f"포트를 찾을 수 없습니다: {dev} — 다시 스캔하세요"}, status_code=400)
    stable = _stable_port(pe)
    cfg = json.loads(json.dumps(om.CFG))
    for a in cfg["arms"]:                       # 같은 보드가 다른 칸에 지정돼 있으면 비웁니다
        for r in ("follower", "leader"):
            if a.get(f"{r}_port") and P.port_key(a[f"{r}_port"]) == pe["dev"]:
                a[f"{r}_port"] = ""
    next(a for a in cfg["arms"] if a["side"] == side)[f"{role}_port"] = stable
    err = om.validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    om._write_active_config(cfg)
    om.sync_active_env()
    return wizard_state()


@app.post("/api/wizard/verify/start")
async def api_wizard_verify_start(req: Request):
    b = await om.jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in om.ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    await asyncio.to_thread(om.VERIFY.stop)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중"}, status_code=400)
    try:
        await asyncio.to_thread(om.VERIFY.start, side, role)
    except Exception as e:
        await asyncio.to_thread(om.VERIFY.stop)
        return JSONResponse({"error": f"{e}"}, status_code=400)
    return om.VERIFY.state()


@app.get("/api/wizard/verify")
def api_wizard_verify():
    return om.VERIFY.state()


@app.post("/api/wizard/verify/stop")
async def api_wizard_verify_stop():
    await asyncio.to_thread(om.VERIFY.stop)
    return om.VERIFY.state()


@app.post("/api/wizard/verify/torque_off")
async def api_wizard_verify_torque_off():
    try:
        await asyncio.to_thread(om.VERIFY.torque_off)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return om.VERIFY.state()


@app.post("/api/wizard/verified")
async def api_wizard_verified(req: Request):
    b = await om.jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in om.ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    await asyncio.to_thread(om.VERIFY.stop)
    d = _wiz_load()
    d.setdefault(om.env_name(), {})[f"{side}|{role}"] = {
        "verified": time.strftime("%Y-%m-%d %H:%M"), "verified_ts": time.time(),
        "port": om.ARM_CFGS[side].get(f"{role}_port") or ""}
    om.save_json(WIZARD_FILE, d)
    return wizard_state()


def board_calib_summary(eeprom):
    """모터 EEPROM 의 Homing_Offset / Min·Max_Position_Limit 로 '보드에 캘리브레이션이 남아 있는지' 판정.
    공장 출고값(오프셋 0, 범위 0~4095)이면 캘리브레이션 안 된 것입니다. wrist_roll 은 원래 0~4095 라 제외.
    반환: calibrated | default | partial | unknown"""
    if not eeprom or len(eeprom) < len(om.CTL_JOINTS):
        return "unknown"
    states = []
    for j in om.CTL_JOINTS:
        e = eeprom.get(j) or {}
        h, lo, hi = e.get("homing_offset"), e.get("range_min"), e.get("range_max")
        if h is None or lo is None or hi is None:
            return "unknown"
        if not 0 <= lo < hi <= 4095:
            states.append("bad")
        elif j != om.FULL_TURN_MOTOR:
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
    for j in om.CTL_JOINTS:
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
    arm = om.ARM_CFGS[side]
    port = arm.get(f"{role}_port") or ""
    if not port:
        raise RuntimeError("포트가 지정되지 않았습니다")
    with _IMPORT_LOCK:
        io = AC.BusIO(port)
        try:
            eeprom, missing = {}, []
            for j in om.CTL_JOINTS:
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
    out = {j: {"id": AC.IDS[j], "drive_mode": 0, **eeprom[j]} for j in om.CTL_JOINTS}
    path = om.calib_file(role, arm[f"{role}_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_suffix(".json.bak"))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=4))        # lerobot _save_calibration 과 같은 모양
    P.replace_file(tmp, path)
    # 진단 기록도 지금 값으로 갱신 (파일 비교가 바로 '일치' 로 보이도록)
    h = om.ARMCHECK.history.get(port)
    if h is not None:
        h["eeprom"] = eeprom
    return str(path)


@app.post("/api/wizard/import_calib")
async def api_wizard_import_calib(req: Request):
    b = await om.jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in om.ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = om.robot_busy()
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
        src, dst = om.calib_file(r, old[r]), om.calib_file(r, a[f"{r}_id"])
        if src != dst and src.is_file() and a.get(f"{r}_port"):
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            plan.append((src, dst))
    return cfg, plan


@app.post("/api/wizard/mode")
async def api_wizard_mode(req: Request):
    b = await om.jbody(req)
    mode = b.get("mode")
    if mode not in ("single", "bimanual"):
        return JSONResponse({"error": "mode 는 single 또는 bimanual"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 바꾸세요"}, status_code=400)
    cfg, plan = convert_mode(om.CFG, mode)
    err = om.validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    copied = om.apply_calib_copies(plan)
    frm, to = ("main", "left") if mode == "bimanual" else ("left", "main")
    om._write_active_config(cfg)
    om.sync_active_env()
    d = _wiz_load()                  # 같은 팔의 '확인됨' 기록도 새 side 이름으로 옮깁니다
    w = d.get(om.env_name(), {})
    for r in ("follower", "leader"):
        if f"{frm}|{r}" in w:
            w[f"{to}|{r}"] = w.pop(f"{frm}|{r}")
    om.save_json(WIZARD_FILE, d)
    st = wizard_state()
    st["copied"] = copied
    return st


def convert_robot(cfg, robot):
    """기종 전환. 보드(USB)가 다르므로 포트는 비우고, id·카메라·3D 배치는 둡니다.
    캘리브레이션 파일은 기종마다 폴더가 달라 서로 섞이지 않습니다."""
    cfg = json.loads(json.dumps(cfg))
    if cfg.get("robot", om.DEFAULT_ROBOT) == robot:
        return cfg
    cfg["robot"] = robot
    for a in cfg["arms"]:
        a["follower_port"] = a["leader_port"] = ""
    return cfg


@app.post("/api/wizard/robot")
async def api_wizard_robot(req: Request):
    b = await om.jbody(req)
    robot = b.get("robot")
    if robot not in om.ROBOT_KINDS:
        return JSONResponse({"error": f"robot 은 {' / '.join(om.ROBOT_KINDS)} 중 하나"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 바꾸세요"}, status_code=400)
    cfg = convert_robot(om.CFG, robot)
    err = om.validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    om._write_active_config(cfg)
    om.sync_active_env()
    return wizard_state()


@app.get("/setup/wizard", response_class=HTMLResponse)
def wizard_page():
    r = HTMLResponse(om.CSS + om.nav_html("wz") + om.WIZARD_HTML.replace("<!--virtual-->", om.VA.card_html(), 1))
    r.set_cookie(om.WIZ_COOKIE, "1", max_age=365 * 86400, samesite="lax")
    return r


@app.post("/api/setup/config")
async def api_setup_config(req: Request):
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 저장하세요"}, status_code=400)
    b = await om.jbody(req)
    cfg = b.get("config")
    err = om.validate_config(cfg)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    cfg["env_name"] = om.env_name()          # Setup 은 언제나 '지금 환경' 을 고칩니다
    copied, kept = calib_rename_copies(om.CFG, cfg)
    om._write_active_config(cfg)
    om.sync_active_env()
    return {"ok": True, "config": om.CFG, "copied": copied, "kept": kept}


def calib_rename_copies(old_cfg, new_cfg):
    """셋업에서 캘리브 id 만 바꾼 같은 팔(같은 기종·같은 역할·같은 포트)이면 기존 파일을 새 이름으로 복사합니다.
    id 를 바꾸자마자 '캘리브레이션 없음' 이 되어 다시 캘리브레이션해야 하던 것을 없앱니다.
    새 이름에 이미 파일이 있으면 덮어쓰지 않습니다 — 다른 팔 세트의 파일일 수 있습니다(그 id 로 바꾼 의도).
    반환 (복사한 것, 이미 있어서 그대로 둔 것)."""
    if om.robot_key(old_cfg) != om.robot_key(new_cfg):
        return [], []
    k = om.kind(new_cfg)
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
            src, dst = om.calib_file(r, old_id, k), om.calib_file(r, new_id, k)
            if not src.is_file():
                continue
            if dst.is_file():
                kept.append(dst.name)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(f"{src.name} → {dst.name}")
    return copied, kept


# ----------------------------- 환경 API ------------------------------------------------------
@app.get("/api/envs")
def api_envs():
    return {"active": om.env_name(), "envs": om.list_envs()}


async def _env_op(fn, *args, needs_idle=True):
    if needs_idle:
        busy = om.robot_busy()
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    try:
        await asyncio.to_thread(fn, *args)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "active": om.env_name(), "envs": om.list_envs()}


@app.post("/api/envs/activate")
async def api_env_activate(req: Request):
    b = await om.jbody(req)
    return await _env_op(om.activate_env, om.bstr(b, "name"))


@app.post("/api/envs/save_as")
async def api_env_save_as(req: Request):
    b = await om.jbody(req)
    return await _env_op(om.save_env_as, om.bstr(b, "name"))


@app.post("/api/envs/rename")
async def api_env_rename(req: Request):
    b = await om.jbody(req)
    return await _env_op(om.rename_env, om.bstr(b, "name"), om.bstr(b, "new"))


@app.post("/api/envs/delete")
async def api_env_delete(req: Request):
    b = await om.jbody(req)
    name = om.bstr(b, "name")
    # 쓰는 중인 환경을 지우면 다른 환경으로 바뀌므로, 팔을 쓰는 작업이 있으면 막습니다
    return await _env_op(om.delete_env, name, needs_idle=(name == om.env_name()))


SETUP_HTML = WEB.render(
    "setup.html",
    TEXT_port_note_html=P.TEXT["port_note_html"],
    TEXT_no_ports2_js=P.TEXT["no_ports2_js"])


# ----------------------------- 페이지: Calibration --------------------------------------------
@app.get("/calib", response_class=HTMLResponse)
def calib_page(side: str = "", role: str = "", next: str = ""):
    wiz = {"side": side if side in om.ARM_CFGS else "",
           "role": role if role in ("follower", "leader") else "",
           "next": next if next.startswith("/setup/wizard") and "//" not in next else ""}
    return om.CSS + om.nav_html("cb") + f"<script>const WIZ={om.js(wiz)};</script>" + CALIB_HTML


# ----------------------------- 캘리브레이션 파일 모음 (여러 팔 세트 · 다른 PC 로 옮기기) ------------------------
CALIB_DIRS = sorted({om.d for om.k in om.ROBOT_KINDS.values() for om.d in om.k["calib_dir"].values()})


CALIB_MAX_FILE = 64 * 1024


CALIB_MAX_ZIP = 4 * 1024 * 1024


def calib_files():
    """이 PC 의 모든 캘리브레이션 파일 (기종·역할 폴더별) — 지금 셋업에서 쓰는 것 표시."""
    using = {str(om.calib_file(r, a[f"{r}_id"])) for a in om.ARM_CFGS.values() for r in ("follower", "leader")}
    out = []
    for d in CALIB_DIRS:
        for f in sorted((om.CALIB_ROOT / d).glob("*.json")):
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
    return {"files": calib_files(), "root": str(om.CALIB_ROOT)}


@app.post("/api/calib/delete")
async def api_calib_delete(req: Request):
    """캘리브레이션 파일 하나를 지웁니다. 실수로 지워도 되돌릴 수 있게 같은 폴더에 .json.bak 으로 옮깁니다
    (목록·lerobot 은 *.json 만 보므로 지운 것과 같습니다)."""
    b = await om.jbody(req)
    d, cid = b.get("dir") or "", b.get("id") or ""
    if d not in CALIB_DIRS or not om.safe_name(cid):
        return JSONResponse({"error": "폴더·캘리브 id 가 잘못됐습니다"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지우세요"}, status_code=400)
    f = om.CALIB_ROOT / d / f"{cid}.json"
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
            z.write(om.CALIB_ROOT / f["dir"] / f"{f['id']}.json", f"{f['dir']}/{f['id']}.json")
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
    busy = om.robot_busy()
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
        if d not in CALIB_DIRS or not fname.endswith(".json") or not om.safe_name(fname[:-5]) or info.file_size > CALIB_MAX_FILE:
            bad.append(name)
            continue
        data = z.read(info)
        if not _calib_json_ok(data):
            bad.append(name)
            continue
        dst = om.CALIB_ROOT / d / fname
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
    st = om.CALIB.state()
    st["devices"] = om.calib_status()
    busy = om.robot_busy() if not om.CALIB.active else None
    st["busy"] = f"{busy['id']} 실행 중" if busy else ""
    st["ports_configured"] = om.ports_configured()
    st["calib_kind"] = om.kind()["calib"]
    st["robot_label"] = om.kind()["label"]
    return st


@app.post("/api/calib/start")
async def api_calib_start(req: Request):
    b = await om.jbody(req)
    side, role = b.get("side"), b.get("role")
    if role not in ("follower", "leader") or side not in om.ARM_CFGS:
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        await asyncio.to_thread(om.CALIB.start, side, role)
    except Exception as e:
        om.CALIB.stage = "error"
        om.CALIB.err = f"{type(e).__name__}: {e}"
        return JSONResponse({"error": om.CALIB.err}, status_code=400)
    return {"ok": True}


@app.post("/api/calib/finish")
async def api_calib_finish():
    try:
        await asyncio.to_thread(om.CALIB.finish)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "path": om.CALIB.saved_path}


def factory_calibrate(side, role):
    """OMX 처럼 범위 기록 없이 공장값을 쓰는 기종의 캘리브레이션.
    lerobot 장치의 calibrate() 를 그대로 부릅니다 (토크 OFF → Operating_Mode·Drive_Mode → 공장값
    오프셋 0·범위 0~4095 기록 → 파일 저장). 입력 대기가 없어 웹에서 그대로 돌릴 수 있습니다."""
    k = om.kind()
    if k["calib"] != "factory":
        raise RuntimeError(f"{k['label']} 은 범위를 기록하는 캘리브레이션을 씁니다")
    arm = om.ARM_CFGS[side]
    if not arm.get(f"{role}_port"):
        raise RuntimeError("포트가 지정되지 않았습니다")
    dev = om.make_arm(role, arm)
    f = Path(dev.calibration_fpath)
    try:
        dev.bus.connect()                 # 핸드셰이크 = 모터 6개 확인
        failed = om.torque_off_all(dev.bus)
        if failed:
            raise RuntimeError(f"토크 해제 실패: {', '.join(failed)}")
        if f.exists():
            shutil.copy2(f, f.with_suffix(".json.bak"))
        with om.retrying_writes(dev.bus):
            dev.calibrate()
    finally:
        om.close_arm(dev)
    return str(f)


@app.post("/api/calib/factory")
async def api_calib_factory(req: Request):
    b = await om.jbody(req)
    side, role = b.get("side"), b.get("role")
    if side not in om.ARM_CFGS or role not in ("follower", "leader"):
        return JSONResponse({"error": "side/role 이 잘못됨"}, status_code=400)
    busy = om.robot_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    try:
        path = await asyncio.to_thread(factory_calibrate, side, role)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return {"ok": True, "path": path}


@app.post("/api/calib/cancel")
async def api_calib_cancel():
    await asyncio.to_thread(om.CALIB.cancel)
    return {"ok": True}


CALIB_HTML = WEB.render("calib.html")
