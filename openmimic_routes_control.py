"""제어 탭 (팔 연결 · 수동 제어 · 3D 미리보기) 화면과 API.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import concurrent.futures
import json
import threading
import time
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값
import openmimic_ros2 as ROS2
import openmimic_web as WEB

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- 페이지: Control (수동 제어) ----------------------------------------
@app.get("/control", response_class=HTMLResponse)
def control_page():
    busy = om.robot_busy(control=False)
    if busy:
        return f"""{om.CSS}{om.nav_html('ct')}<div class=wrap>
        <h2>제어</h2>
        {om.busy_warn_html(busy, "수동 제어를 쓸", scope="control")}</div>"""
    if not om.ports_configured():
        return f"""{om.CSS}{om.nav_html('ct')}<div class=wrap>
        <h2>제어</h2>
        {om.setup_needed_html()}</div>"""
    missing = [f"{sd} {role}" if om.BIMANUAL else role
               for sd, roles in om.calib_status().items() for role, c in roles.items() if not c["ok"]]
    if missing:
        return f"""{om.CSS}{om.nav_html('ct')}<div class=wrap>
        <h2>제어</h2>
        {om.need_html("먼저 캘리브레이션을 하세요", f"캘리브레이션 파일이 없는 팔이 있습니다 ({om.esc(', '.join(missing))}) — "
                   "셋업 마법사에서 이어서 하면 됩니다.", "/setup/wizard", "셋업 마법사로")}</div>"""
    cam_panels = "".join(
        f'<div class=cw><span class=cl>{om.esc(n)}</span><img id="cam_{om.esc(n)}"></div>'
        for n in om.CAM_SPECS)
    if not om.CAM_SPECS:
        cam_panels = ""
    # f-string 표현식 안에서는 {{ 가 이스케이프가 아니라 실제 중괄호라 집합이 됩니다.
    # dict 리터럴은 f-string 밖에서 만들어야 합니다.
    views_js = om.js({sd: (a.get("view") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
                   for sd, a in om.ARM_CFGS.items()})
    arm_panels = "".join(
        f'<div class=armbox data-side="{om.esc(s)}">'
        f'{"<div class=armhead>" + om.esc(s) + "</div>" if om.BIMANUAL else ""}'
        f'<div class=sliders id="sl_{om.esc(s)}"></div></div>'
        for s in om.SIDES)
    ros2_missing = ROS2.missing()
    return WEB.render(
        "control.html",
        CSS=om.CSS,
        nav_html=om.nav_html('ct'),
        IMPORTMAP_HTML=om.IMPORTMAP_HTML,
        ARM3D_JS=om.ARM3D_JS,
        arm_panels=arm_panels,
        SLIDER_DEG_S=round(om.SLIDER_DEG_S),
        cam_panels=cam_panels,
        URDF_DIR=om.esc(om.URDF_DIR),
        urdf_path=om.esc(om.kind()["urdf"]),
        joints=om.js(om.CTL_JOINTS),
        sides=om.js(om.SIDES),
        views_js=views_js,
        k3_js=om.js(om.kind3d()),
        cams=om.js(list(om.CAM_SPECS)),
        ros2_domain=ROS2.LINK.domain,
        ros2_max=ROS2.MAX_DOMAIN,
        ros2_off="disabled" if ros2_missing else "",
        ros2_note=('<p class="badge b-warn" style="white-space:normal">이 설치에는 ROS2 연결에 필요한 cyclonedds 가 없습니다 — 터미널에서: '
                   '<span class=mono>pip install "cyclonedds==11.1.1"</span></p>' if ros2_missing else ""))


@app.get("/api/ctlstate")
def api_ctlstate():
    return {"connected": om.any_arm_connected(),
            "torque": all(a.torque for a in om.ARMS.values()) and om.any_arm_connected(),
            "sides": om.SIDES,
            "cams": list(om.CAM_SPECS),
            "urdf": (om.URDF_DIR / om.kind()["urdf"]).exists()}


def _arms_state():
    out = {}
    for s, a in om.ARMS.items():
        hot = [n for n, t in a.temp.items() if t >= om.TEMP_WARN_C]
        now = time.perf_counter()          # track_since 와 같은 시계 (ArmCtl 루프)
        # STUCK_HOLD_S 동안 계속 벌어진 관절만. 그리퍼는 물체를 쥐면 명령보다 덜 닫히는 게 정상이라,
        # 토크가 풀린 경우(Torque_Enable=0)만 알립니다
        stuck = ([n for n, t in list(a.track_since.items())
                  if now - t >= om.STUCK_HOLD_S and (n != "gripper" or a.ten.get(n) == 0)]
                 if a.torque else [])
        diag = {}
        for n in stuck:
            te, ld = a.ten.get(n), a.load.get(n)
            if te == 0:
                trip = a.guard.tripped.get(n) if a.guard else None
                if trip:
                    why = f"서보가 보호로 토크를 뺐습니다 ({', '.join(trip)}) — 막힌 곳을 치우고 토크를 껐다 다시 켜 보고, 안 풀리면 전원 재투입"
                else:
                    # 보호 비트 없이 0 이면 과부하로 단정하지 않습니다 — 전원이 끊겼다 켜진 서보도 0 입니다
                    why = ("토크가 풀렸는데 보호 표시는 없습니다 — 전원이 순간적으로 끊겨 서보가 다시 켜졌을 수 있습니다. "
                           "어댑터와 모터 케이블을 확인하고, 제어 탭을 나갔다 다시 들어오세요")
            elif te == 1 and ld is not None and abs(ld) > 200:
                why = f"토크는 켜져 있는데 부하 {abs(ld)} — 기계적으로 막혀 버티는 중 (과열 위험)"
            elif te == 1:
                why = f"토크 ON, 부하 {abs(ld) if ld is not None else '?'} — 서보가 명령을 안 받음"
            else:
                why = "상태를 읽지 못함"
            diag[n] = {"torque_enable": te, "load": ld, "temp": a.temp.get(n), "why": why,
                       "volt": a.guard.volt.get(n) if a.guard else None,
                       "volt_min": a.guard.volt_min.get(n) if a.guard else None}
        out[s] = {"actual": a.actual, "target": a.target, "limits": a.limits,
                  "track": a.track, "temp": a.temp, "hot": hot, "stuck": stuck,
                  "diag": diag, "health": a.guard.state() if a.guard else None, "health_stop": a.health_stop,
                  "fault": "" if a.err else a.fault,          # 끊겨 있는 동안은 오류 문구에 같은 내용이 있음
                  "power_warn": a.power_warn + om.LEADERS[s].power_warn if s in om.LEADERS else a.power_warn,
                  "maxtemp": max(a.temp.values()) if a.temp else None,
                  "torque": a.torque, "follow": a.follow}
    return out


@app.websocket("/ws/control")
async def ws_control(sock: WebSocket):
    await sock.accept()
    if om.lang_of(sock.cookies) == "en":
        _send = sock.send_text

        async def _send_en(t):          # json.dumps 기본값은 한글을 \uXXXX 로 내보내므로 풀어서 바꿉니다
            await _send(om.to_en_json(t))

        sock.send_text = _send_en
    if not om.ws_authed(sock):
        msg = ("다른 사이트에서 온 연결은 받지 않습니다" if not om._same_origin(sock.headers)
               else "인증 필요 — 페이지를 새로고침하세요")
        await sock.send_text(json.dumps({"type": "init", "error": msg}))
        await sock.close()
        return
    # 시작 요청들(포트 점검·캘리브레이션·확인 등)과 같은 관문을 지나야 — 그쪽이 포트를 여는 중에 제어 탭이 같은 포트를 열지 않게
    async with om._START_GATE:
        busy_msg, code = "", ""
        if (om.busy_with(om.ARM_JOB_KINDS) or om.WATCH.on or om.CALIB.active or om.MOTORSETUP.active
                or om.ARMCHECK.active or om.VERIFY.active):
            busy_msg = "수집·실행·셋업·캘리브레이션 중 — 제어 불가"
        elif om.CTL_OWNER is not None:
            busy_msg, code = "다른 브라우저가 제어 중입니다", "owner"
        else:
            om.CTL_OWNER = sock
    if busy_msg:
        await sock.send_text(json.dumps({"type": "init", "error": busy_msg, "code": code}))
        await sock.close()
        return
    # 정리(_cleanup)가 연결 도중 실패해도 돌 수 있게 미리 만들어 둡니다 — 없으면 NameError 로 팔·카메라 해제를 건너뜁니다
    stop = {"n": 0}
    cmd_pool = None
    try:
        try:
            for arm in om.ARMS.values():
                if not arm.connected:
                    await asyncio.to_thread(arm.connect)
        except Exception as e:
            for arm in om.ARMS.values():
                await asyncio.to_thread(arm.disconnect)
            await sock.send_text(json.dumps({"type": "init", "error": f"팔 연결 실패: {e}"}))
            return

        await asyncio.to_thread(om.CAMS.open)
        await sock.send_text(json.dumps({
            "type": "init", "arms": _arms_state(),
            "cams": list(om.CAMS.cams),      # 실제로 열린 카메라만
            "cam_errors": dict(om.CAMS.errors),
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
            for a in om.ARMS.values():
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
            ths = [threading.Thread(target=off, args=(a,), daemon=True) for a in om.ARMS.values()]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            return errs

        def _estop():
            # 팔로워 토크부터 끕니다. 리더 정리는 그다음 (전원 없는 리더는 응답 대기로 늦어질 수 있음)
            for a in om.ARMS.values():
                a.follow = False
            errs = _torque_off_parallel()
            _leaders_off()
            if errs:
                raise RuntimeError(" / ".join(errs))

        def _ros2_commands(on, n0):
            """ROS2 명령 받기 — 켜면 리더 팔로우를 끄고, 지금 자세에서 토크를 켠 다음 받기 시작합니다."""
            if not on:
                ROS2.LINK.set_commands(False)
                return
            if ROS2.missing():
                raise RuntimeError("ROS2 연결에 필요한 cyclonedds 가 없습니다")
            _leaders_off()
            stopped = " / ".join(a.health_stop for a in om.ARMS.values() if a.health_stop)
            if stopped:
                raise RuntimeError(f"서보 상태 이상으로 멈춘 상태라 ROS2 명령을 받지 않습니다: {stopped}")
            if not all(a.torque for a in om.ARMS.values()):
                _set_torque_all(True, n0)
            if stop["n"] == n0 and all(a.torque for a in om.ARMS.values()):
                ROS2.LINK.set_commands(True)
                if stop["n"] != n0:            # 켜는 사이에 E-STOP 이 눌림
                    ROS2.LINK.commands = False

        def _leaders_off():
            for side, ldr in om.LEADERS.items():
                om.ARMS[side].follow = False
                ldr.disconnect()

        def _follow_on(n0):
            ROS2.LINK.set_commands(False)      # 리더와 ROS2 가 같은 팔을 두고 다투지 않게
            for side, ldr in om.LEADERS.items():
                if stop["n"] != n0:
                    return
                if not ldr.connected:
                    ldr.connect()
                arm = om.ARMS[side]
                if not arm.torque:
                    arm.set_torque(True, allow=_alive(n0))
                with arm.lock:
                    # 서보 감시가 멈춘 동안(과열·전압 강하·보호 비트)은 팔로우를 다시 켜지 않습니다 — 조건이 풀리면 감시가 비웁니다
                    if arm.health_stop:
                        raise RuntimeError(f"서보 상태 이상으로 멈춘 상태라 팔로우를 켜지 않습니다: {arm.health_stop}")
                    if stop["n"] == n0 and arm.torque:
                        arm.follow = True

        for side, arm in om.ARMS.items():
            arm.start_loop(om.LEADERS[side])

        ROS2.LINK.attach(om.ARMS, om.CTL_JOINTS, om.kind3d(), om.URDF_DIR / om.kind()["urdf"])

        # 토크·팔로우 버튼 실패 문구 — 팔 루프가 매 주기 a.err 를 지우므로 따로 잡아 두고 몇 초 보여 줍니다
        note = {"m": "", "t": -1e9}

        def _note(e):
            note.update(m=str(e), t=time.monotonic())

        def _run_cmd(kind_, on, n0):
            nonlocal synced
            try:
                if kind_ == "torque":
                    if not on:
                        ROS2.LINK.commands = False
                    _set_torque_all(on, n0)
                elif kind_ == "ros2_publish":
                    ROS2.LINK.set_publish(on)
                    return                     # 팔 상태는 그대로 — 슬라이더를 다시 맞출 일이 없습니다
                elif kind_ == "ros2_domain":
                    ROS2.LINK.set_domain(on)
                    return
                elif kind_ == "ros2_commands":
                    _ros2_commands(on, n0)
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
                        arm = om.ARMS.get(d.get("side")) if isinstance(d.get("side"), str) else None
                        js_ = d.get("joints")
                        if arm and (arm.health_stop or ROS2.LINK.commands):
                            continue                   # 서보 상태 이상으로 멈춘 동안 · ROS2 명령을 받는 동안은 슬라이더 명령을 받지 않음
                        if arm and isinstance(js_, dict):
                            for k, v in js_.items():
                                if k in om.CTL_JOINTS:
                                    try:
                                        arm.target[k] = float(v)
                                    except (TypeError, ValueError):
                                        pass
                    elif kind == "estop":
                        stop["n"] += 1
                        ROS2.LINK.commands = False
                        for a in om.ARMS.values():
                            a.follow = False           # 스레드를 기다리기 전에 팔로우부터 멈춤
                        try:
                            await asyncio.to_thread(_estop)
                        except Exception as e:
                            _note(e)
                    elif kind == "ros2" and d.get("what") == "domain":
                        cmd_pool.submit(_run_cmd, "ros2_domain", d.get("value"), stop["n"])
                    elif kind == "ros2" and d.get("what") == "publish":
                        cmd_pool.submit(_run_cmd, "ros2_publish", bool(d.get("on")), stop["n"])
                    elif kind in ("torque", "follow") or (kind == "ros2" and d.get("what") == "commands"):
                        kind = "ros2_commands" if kind == "ros2" else kind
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
                err = " / ".join((f"{a.side}: {a.err}" if om.BIMANUAL else a.err) for a in om.ARMS.values() if a.err)
                if not err and t0 - note["t"] < om.NOTE_HOLD_S:
                    err = note["m"]
                await sock.send_text(json.dumps({
                    "type": "state", "arms": _arms_state(),
                    # 양팔에서 한 팔만 켜지는 경우가 있어(한쪽 토크 켜기 실패 등) '하나라도 켜짐' 으로 보내고,
                    # 팔별 상태(arms[*].torque/follow)로 꺼진 팔을 따로 알립니다
                    "torque": any(a.torque for a in om.ARMS.values()),
                    "follow": any(a.follow for a in om.ARMS.values()),
                    "synced": synced, "err": err, "ros2": ROS2.LINK.state(),
                }))
                synced = False
                await asyncio.sleep(max(0.0, 1.0 / om.CONTROL_HZ - (time.monotonic() - t0)))
        finally:
            rx_task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        def _cleanup():
            try:
                stop["n"] += 1            # 진행 중인 토크·팔로우 켜기가 더 켜지 않게
                ROS2.LINK.commands = False
                for arm in om.ARMS.values():
                    arm.follow = False
                for arm in om.ARMS.values():
                    arm.stop_loop()
                for arm in om.ARMS.values():
                    arm.disconnect()      # 토크 해제 + 시리얼 해제 (팔로워 먼저 — 카메라 정리보다도 먼저)
                if cmd_pool is not None:
                    cmd_pool.shutdown(wait=True)   # 진행 중이던 리더 연결이 끝난 뒤에 리더를 닫아야 포트가 남지 않습니다
                ROS2.LINK.detach()
                for ldr in om.LEADERS.values():
                    ldr.disconnect()
                om.CAMS.close()              # 탭 이탈 = 카메라 해제
            finally:
                om.CTL_OWNER = None          # 정리가 끝난 뒤에야 다른 작업이 포트를 잡을 수 있습니다
        # 시리얼 재시도·스레드 join 이 이벤트 루프를 몇 초씩 막지 않도록 스레드에서 돌립니다.
        # run_in_executor 는 부르는 즉시 스레드가 시작되므로, 이 태스크가 취소돼도(서버 종료 등) 정리는 끝까지 갑니다.
        fut = asyncio.get_running_loop().run_in_executor(None, _cleanup)
        await asyncio.shield(fut)


@app.get("/stream/{cam}")
def stream_cam(cam: str):
    if not om.CAMS.on:
        rec = next((j for j in om.jobs_index() if j["kind"] == "record" and j["alive"]), None)
        if rec and (cam in om.CAM_SPECS or om.safe_name(cam)):
            return om._mjpeg_from_files(rec["id"], cam)
        return JSONResponse({"error": "카메라 미가동 (제어 탭 또는 수집 중에만 스트리밍)"}, status_code=503)
    if cam not in om.CAM_SPECS:
        return JSONResponse({"error": "unknown camera"}, status_code=404)
    boundary = b"--frame"

    def gen():
        last, last_sent = None, 0.0
        while om.CAMS.on:
            f = om.CAMS.frames.get(cam)
            now = time.monotonic()
            # 새 프레임이면 보내고, 카메라가 멈춰도 1초마다 한 번은 재전송해
            # 브라우저가 연결을 끊지 않게 합니다.
            if f is not None and (f is not last or now - last_sent > 1.0):
                last, last_sent = f, now
                yield (boundary + b"\r\nContent-Type: image/jpeg\r\n"
                       + f"Content-Length: {len(f)}\r\n\r\n".encode() + f + b"\r\n")
            time.sleep(1.0 / om.CTL_STREAM_FPS)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# URDF 정적 서빙
VENDOR_DIR = Path(om.__file__).resolve().parent / "vendor"     # three.js · urdf-loader · Chart.js 사본 — 인터넷 없이 3D·그래프


@app.get("/vendor/{rest:path}")
def serve_vendor(rest: str):
    p = (VENDOR_DIR / rest).resolve()
    if not om._within(p, VENDOR_DIR) or not p.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    # Windows 의 mimetypes 는 레지스트리를 따라 .js 를 text/plain 으로 줄 수 있는데, 그러면 브라우저가 ES 모듈을 거부합니다
    mt = "text/javascript" if p.suffix == ".js" else None
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/urdf/{rest:path}")
def serve_urdf(rest: str):
    p = (om.URDF_DIR / rest).resolve()
    if not om._within(p, om.URDF_DIR) or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)
