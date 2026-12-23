"""추론 실행(rollout) 실시간 모니터 · 시도 기록 · 에피소드 재생(replay) 화면과 API.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값
import openmimic_ov
import openmimic_platform as P
import openmimic_web as WEB

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- 롤아웃 실시간 모니터 · 시도 기록 -----------------------------------------
# 롤아웃은 openmimic_rollout.py 로 띄웁니다. 그 프로세스가 RUN_DIR/<jid>/ 에 status.json · cam_*.jpg 를 씁니다.
# 시도 기록(성공/실패)은 openmimic_trials.json 에 체크포인트별로 쌓습니다 — 실기 성공률로 모델을 비교하려고.
ROLLOUT_PY = Path(om.__file__).resolve().parent / "openmimic_rollout.py"


TRIAL_RESULTS = ("success", "fail")


def job_ckpt_rel(j):
    """롤아웃 작업 → 체크포인트 상대경로 (outputs 기준). 모르면 ''."""
    for a in j.get("argv") or []:
        if a.startswith("--policy.path="):
            p = Path(a.split("=", 1)[1])
            try:
                return p.resolve().relative_to(om.OUT_ROOT.resolve()).as_posix()     # 목록·모델 화면과 같은 '/' 키
            except ValueError:
                return ""
    return ""


def trial_label(rel, trials=None):
    s = om.trial_summary(rel, trials)
    return f" · 성공 {s['ok']}/{s['n']}" if s["n"] else ""


@app.get("/api/rollout/check")
def api_rollout_check(ckpt: str = ""):
    ck = om.ov_ckpt_ok(ckpt)
    if ck is None:
        return JSONResponse({"error": "체크포인트 없음"}, status_code=400)
    errs, warns = om.policy_fit(ckpt)
    return {"errors": errs, "warnings": warns, "needs_task": om.policy_needs_task(ckpt),
            "policy": om.load_json(ck / "config.json", {}).get("type", "?")}


@app.get("/api/rollout/status/{jid}")
def api_rollout_status(jid: str):
    if not om.safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    if j.get("kind") != "rollout":
        return JSONResponse({"error": "롤아웃 작업이 아닙니다"}, status_code=404)
    rel = job_ckpt_rel(j)
    trials = om.load_trials()
    mine = [x for x in trials.get(rel, []) if x.get("job") == jid]
    alive = om.job_alive(j)
    st = om.load_json(om.run_dir(jid) / "status.json", {})
    if not alive and st.get("phase") not in ("done", "error"):
        st["phase"] = "ended"           # 강제 종료 등으로 마지막 상태를 못 쓴 경우
    tail = om.log_tail(jid)
    hint = om.failure_hint(tail) if (not alive and st.get("phase") in ("error", "ended")) or st.get("phase") == "error" else ""
    return {"alive": alive, "status": st, "tail": tail, "ckpt": rel, "hint": hint,
            "engine": rollout_engine_label(j), "started": j.get("started"), "virtual": om.VA.judged(j, mine),
            "trials": {"run": {"n": len(mine), "ok": sum(1 for x in mine if x["result"] == "success")},
                       "ckpt": om.trial_summary(rel, trials)}}


@app.get("/api/runstream/{jid}/{cam}")
def api_runstream(jid: str, cam: str):
    if not om.safe_name(jid) or not om.safe_name(cam):
        return JSONResponse({"error": "잘못된 이름"}, status_code=400)
    return om._mjpeg_from_files(jid, cam)


@app.post("/api/rollout/trial")
async def api_rollout_trial(req: Request):
    b = await om.jbody(req)
    jid, res = b.get("job", ""), b.get("result", "")
    if not om.safe_name(jid) or res not in TRIAL_RESULTS + ("undo",):
        return JSONResponse({"error": "잘못된 요청"}, status_code=400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    rel = job_ckpt_rel(j) if j.get("kind") == "rollout" else ""
    if not rel:
        return JSONResponse({"error": "체크포인트를 알 수 없는 작업"}, status_code=400)
    with om.META_LOCK:
        trials = om.load_trials()
        lst = trials.setdefault(rel, [])
        if res == "undo":
            idx = next((i for i in range(len(lst) - 1, -1, -1) if lst[i].get("job") == jid), None)
            if idx is None:
                return JSONResponse({"error": "이 실행에서 기록한 시도가 없습니다"}, status_code=400)
            lst.pop(idx)
        else:
            lst.append({"t": time.strftime("%F %T"), "result": res, "job": jid,
                        "engine": rollout_engine_label(j), "env": om.env_name()})
        om.save_json(om.TRIALS_FILE, trials)
    return {"ok": True, "ckpt": om.trial_summary(rel, trials)}


def rollout_engine_label(j):
    for a in j.get("argv") or []:
        if a.startswith("--ov.device="):
            prec = next((x.split("=", 1)[1] for x in j["argv"] if x.startswith("--ov.precision=")), "fp16")
            return f"OpenVINO · {a.split('=', 1)[1]} · {prec}"
    return "PyTorch"


@app.get("/rollout", response_class=HTMLResponse)
def rollout_page(job: str = "", ckpt: str = ""):
    ro = next((j for j in om.jobs_index() if j["kind"] == "rollout" and j["alive"]), None)
    if ro:
        return om.rollout_run_page(ro)
    if job and om.safe_name(job):
        j = om.load_json(om.JOB_DIR / f"{job}.json", {})
        if j.get("kind") == "rollout":
            return om.rollout_run_page(j)
    busy = om.exclusive_busy()
    busywarn = om.busy_warn_html(busy, "추론을 시작할") + om.setup_needed_html()
    pname, pr = om.active_project()
    mine = set(pr["models"]) if pr else set()
    ckpts = sorted(om.list_checkpoints(), key=lambda c: c.split("/checkpoints/")[0] not in mine)   # 안정 정렬
    ck_opts = ""
    trials = om.load_trials()
    for c in ckpts:
        rt = om.checkpoint_robot_type(c)
        bad = not om.robot_type_ok(rt)
        other = pname and c.split("/checkpoints/")[0] not in mine
        ck_opts += (f'<option value="{om.esc(c)}" {"disabled" if bad else ""} {"selected" if c == ckpt and not bad else ""}>{om.esc(c)}'
                    f'{" · " + om.esc(rt) + " — 모드 불일치" if bad else (" · " + om.esc(rt) if rt else "")}'
                    f'{" · 다른 프로젝트/미분류" if other else ""}{om.esc(om.ov_label(c))}{om.esc(trial_label(c, trials))}</option>')
    recent = [j for j in om.jobs_index() if j["kind"] == "rollout"][:6]
    recent_html = "".join(
        f'<tr><td><a href="/rollout?job={om.esc(j["id"])}" class=mono>{om.esc(j["id"])}</a></td>'
        f'<td class=mono>{om.esc(job_ckpt_rel(j).replace("/pretrained_model", ""))}</td><td>{om.esc(rollout_engine_label(j))}</td>'
        f'<td class=num>{sum(1 for x in trials.get(job_ckpt_rel(j), []) if x.get("job") == j["id"] and x["result"] == "success")}'
        f' / {sum(1 for x in trials.get(job_ckpt_rel(j), []) if x.get("job") == j["id"])}</td></tr>'
        for j in recent)
    recent_html = (f'<h3 class=sec style="margin-top:22px">최근 실행</h3><div class=card><table>'
                   f'<tr><th>작업</th><th>체크포인트</th><th>엔진</th><th class=num>성공 / 시도</th></tr>{recent_html}</table></div>'
                   if recent else "")
    ovd = om.ov_devices()
    fams = om.ov_families()
    eng_opts = '<option value=torch>PyTorch (기본)</option>'
    if ovd.get("ok"):
        for dev in om.OV_DEVICES:
            eng_opts += (f'<option value="ov:{dev}" {"" if dev in fams else "disabled"}>OpenVINO · {dev}'
                         f'{" — " + om.esc(fams[dev]) if dev in fams else " — 없음"}</option>')
    else:
        eng_opts += f'<option disabled>OpenVINO — {om.esc(ovd.get("error") or "사용 불가")} (Intel 기기 전용)</option>'
    empty = "" if ckpts else om.need_html("먼저 모델을 학습하세요", "실행할 체크포인트가 없습니다 — 학습 탭에서 학습하거나, "
                                       "모델 탭에서 다른 기기에서 내보낸 모델을 가져오세요.", "/train", "학습하러 가기")
    return WEB.render(
        "rollout.html",
        CSS=om.CSS,
        nav_html=om.nav_html('ro'),
        kind_label=om.esc(om.kind()["label"]),
        robot_line="양팔 " + om.kind()["cli"]["bi_follower"] if om.BIMANUAL else "한팔 " + om.kind()["cli"]["follower"],
        busywarn=busywarn,
        empty=empty,
        projline=f'<p class=muted>프로젝트 <b class=mono>{om.esc(pname)}</b> — 이 프로젝트의 모델이 위에 옵니다.</p>' if pname else '',
        ck_opts=ck_opts,
        eng_opts=eng_opts,
        task_value=om.esc(pr["task"] if pr and pr["task"] else om.CFG['default_task']),
        start_disabled='disabled' if not ckpts or not om.ports_configured() or busy else '',
        recent_html=recent_html,
        OV_JS=om.OV_JS)


@app.post("/api/rollout")
async def api_rollout(req: Request):
    busy = om.exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await om.jbody(req)
    rel = b.get("ckpt", "")
    ck = (om.OUT_ROOT / rel).resolve()
    if not rel or not om._within(ck, om.OUT_ROOT) or not (ck / "config.json").is_file():
        return JSONResponse({"error": "체크포인트 없음 — 목록에서 고르세요"}, status_code=400)
    dur = om._clamp_int(b.get("duration"), 60, 0, 86400)
    task = (b.get("task") or om.CFG["default_task"]).strip()
    rt = om.checkpoint_robot_type(rel)
    if not om.robot_type_ok(rt):
        return JSONResponse({"error": f"체크포인트는 {rt} 데이터로 학습됨 — 현재 모드({om.robot_name()})와 다릅니다"},
                            status_code=400)
    errs, _warns = om.policy_fit(rel)
    if errs:
        return JSONResponse({"error": " / ".join(errs)}, status_code=400)
    # 수집 시작과 같은 확인 — 팔로워 캘리브레이션 파일이 없으면 lerobot 이 처음부터 캘리브레이션하려다(입력 대기) 멈춥니다
    try:
        om._need_ports("follower")
        if om.BIMANUAL:
            om.bimanual_base_id("follower")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/follower" for side, roles in om.calib_status().items()
               if not roles.get("follower", {}).get("ok")]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    if om.policy_needs_task(rel) and not om.bstr(b, "task"):
        return JSONResponse({"error": "이 정책은 태스크 설명(언어 지시)을 씁니다 — 태스크 설명을 넣으세요"}, status_code=400)
    miss = om.plugin_missing() if om.BIMANUAL else []
    if miss:
        # OpenMimic 자신은 plugins/ 를 직접 읽지만, lerobot CLI 는 설치된 패키지만 찾습니다
        return JSONResponse({"error": "양팔 OMX 플러그인이 설치돼 있지 않습니다 — 터미널에서: "
                                      "pip install --no-deps " + " ".join(f"-e plugins/{m}" for m in miss)},
                            status_code=400)
    engine = b.get("engine") or "torch"
    # 어느 엔진이든 openmimic_rollout.py 로 띄웁니다 — lerobot-rollout 을 그대로 돌리면서 실시간 화면용 상태를 씁니다
    mon = [sys.executable, str(ROLLOUT_PY), f"--openmimic.run_dir={om.RUN_DIR}/{{jid}}"]
    if engine == "torch":
        head = mon + ["--openmimic.engine=torch"]
    else:
        dev = engine[3:] if engine.startswith("ov:") else ""
        prec = b.get("precision") or "fp16"
        if dev not in om.OV_DEVICES or prec not in openmimic_ov.PRECISIONS:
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
        prob = om.ov_shape_problem(rel)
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
        conv = om.busy_with(("ovconvert",))
        if conv:
            return JSONResponse({"error": f"{conv['id']} 변환 중 — 끝난 뒤 시작하세요"}, status_code=400)
        # 요청 장치가 없으면 openmimic_ov 가 NPU → GPU → CPU 순으로 대체하고 로그에 크게 알립니다
        head = mon + ["--openmimic.engine=ov", f"--ov.dir={openmimic_ov.ov_dir(ck)}",
                f"--ov.device={dev}", f"--ov.precision={prec}", f"--ov.fps={om.CFG['fps']}"]
    def _argv():
        return (head + [f"--policy.path={ck}"] + om.robot_cli_args()
                + ([f"--rename_map={json.dumps(om.rollout_rename_map(rel)[0])}"] if om.rollout_rename_map(rel)[0] else [])
                + ["--strategy.type=base", f"--duration={dur}", f"--task={om.cli_str(task)}",
                   f"--fps={om.CFG['fps']}"])
    try:
        # 스레드에서 — Windows 는 포트·카메라 해석이 장치 목록을 새로 읽느라 수 초 걸릴 수 있어 서버 전체가 멈추지 않게
        argv = await asyncio.to_thread(_argv)
    except (NotImplementedError, ValueError, OSError) as e:      # OSError: 포트·카메라를 지금 찾을 수 없음 (Windows)
        return JSONResponse({"error": str(e)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(om.power_preflight, ("follower",))
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = om.exclusive_busy()      # 점검하는 동안 제어 탭 등이 팔을 잡았으면 (수집 시작과 같은 재확인)
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        jid = om.start_job("rollout", argv, spec=om.VA.rollout_spec(dur))
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    om.VA.start_watch(jid, rel)                 # 가상 팔의 큐브 과제면 성공·실패를 스스로 적습니다
    return {"ok": True, "job": jid, "warn": pwarn}


# ----------------------------- 에피소드 재생 (replay) --------------------------------------------
# 데이터셋 에피소드의 action 을 팔로워로 다시 보냅니다 — 실행기(openmimic_rollout.py --openmimic.mode=replay)가
# 연결 순서·서보 감시·천천히 접근/복귀·E-STOP 을 맡습니다. 롤아웃과 같은 시작 전 점검(캘리브레이션·전원)을 거칩니다.
def _replay_check(ds, ep):
    """(에피소드 수, 오류) — 팔을 움직이기 전에 거를 수 있는 것."""
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").is_file():
        return 0, "데이터셋 없음"
    info = om.load_json(om.DATA_ROOT / ds / "meta/info.json", {})
    n = int(info.get("total_episodes") or 0)
    if om.VA.dataset_mismatch(info):
        return n, om.VA.dataset_mismatch(info)
    if not isinstance(ep, int) or isinstance(ep, bool) or not 0 <= ep < n:
        return n, f"에피소드 번호가 범위 밖입니다 (0~{n - 1})"
    rt = info.get("robot_type", "")
    if not om.robot_type_ok(rt):
        return n, f"이 데이터셋은 {rt} 로 수집됨 — 현재 모드({om.robot_name()})와 다릅니다"
    act = (info.get("features") or {}).get("action") or {}
    want = len(om.CTL_JOINTS) * len(om.SIDES)
    if list(act.get("shape") or []) != [want]:
        return n, f"데이터셋 관절 수 {(act.get('shape') or ['?'])[0]}개 ≠ 지금 구성 {want}개 ({'양팔' if om.BIMANUAL else '한팔'})"
    return n, ""


@app.post("/api/replay")
async def api_replay(req: Request):
    busy = om.exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await om.jbody(req)
    ds, ep = om.bstr(b, "ds"), b.get("ep")
    _, err = _replay_check(ds, ep)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    speed = b.get("speed", 1.0)
    if speed not in (0.25, 0.5, 1, 1.0):
        return JSONResponse({"error": "속도는 0.25 · 0.5 · 1 중 하나"}, status_code=400)
    try:
        om._need_ports("follower")
        if om.BIMANUAL:
            om.bimanual_base_id("follower")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/follower" for side, roles in om.calib_status().items()
               if not roles.get("follower", {}).get("ok")]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    miss = om.plugin_missing() if om.BIMANUAL else []
    if miss:
        return JSONResponse({"error": "양팔 OMX 플러그인이 설치돼 있지 않습니다 — 터미널에서: "
                                      "pip install --no-deps " + " ".join(f"-e plugins/{m}" for m in miss)},
                            status_code=400)

    def _argv():
        return ([sys.executable, str(ROLLOUT_PY), f"--openmimic.run_dir={om.RUN_DIR}/{{jid}}",
                 "--openmimic.mode=replay", f"--openmimic.speed={float(speed)}"]
                + om.robot_cli_args(cameras=False)
                + [f"--dataset.repo_id=local/{ds}", f"--dataset.root={om.DATA_ROOT / ds}", f"--dataset.episode={ep}"])
    try:
        argv = await asyncio.to_thread(_argv)
    except (NotImplementedError, ValueError, OSError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(om.power_preflight, ("follower",))
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = om.exclusive_busy()
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    try:
        jid = om.start_job("replay", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "warn": pwarn}


def _replay_job(jid):
    if not om.safe_name(jid):
        return None
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    return j if j.get("kind") == "replay" else None


@app.get("/api/replay/status")
def api_replay_status(jid: str = ""):
    """jid 를 비우면 돌고 있는 재생 작업 (다른 브라우저·새로 고침 뒤에도 이어서 보도록)."""
    if not jid:
        j = next((x for x in om.jobs_index() if x["kind"] == "replay" and x["alive"]), None)
        if j is None:
            return {"alive": False, "job": ""}
        jid = j["id"]
    j = _replay_job(jid)
    if j is None:
        return JSONResponse({"error": "재생 작업이 아닙니다"}, status_code=404)
    alive = om.job_alive(j)
    st = om.load_json(om.run_dir(jid) / "status.json", {})
    if not alive and st.get("phase") not in ("done", "error"):
        st["phase"] = "ended"
    argv = j.get("argv") or []
    arg = lambda k: next((a.split("=", 1)[1] for a in argv if a.startswith(k + "=")), "")    # noqa: E731
    tail = om.log_tail(jid)
    hint = om.failure_hint(tail) if not alive and st.get("phase") in ("error", "ended") else ""
    return {"alive": alive, "job": jid, "status": st, "ds": arg("--dataset.repo_id")[len("local/"):],
            "ep": arg("--dataset.episode"), "tail": tail[-1500:], "hint": hint}


@app.post("/api/estop/{jid}")
def api_estop(jid: str):
    """수집·추론·재생을 복귀 없이 곧바로 토크 해제 (신호는 '중지' = 시작 자세 복귀).
    실행기(추론·재생)는 cmd 파일의 estop, 수집 worker 는 키 'e' 로 받습니다."""
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {}) if om.safe_name(jid) else {}
    if j.get("kind") not in om.ARM_JOB_KINDS or not om.job_alive(j):
        return JSONResponse({"error": "돌고 있는 팔 작업이 없습니다 — 이미 끝났습니다"}, status_code=400)
    if j["kind"] == "record":
        return {"ok": True} if om.send_cmd(jid, "e") else JSONResponse({"error": "E-STOP 을 전하지 못했습니다 — 전원을 내리세요"}, status_code=500)
    with open(om.run_dir(jid) / "cmd", "a", encoding="utf-8") as f:
        f.write("estop\n")
    return {"ok": True}


@app.post("/api/delete_checkpoint")
async def api_delete_checkpoint(req: Request):
    b = await om.jbody(req)
    rel = b.get("rel", "")
    scope = b.get("scope", "step")
    if "/checkpoints/" not in rel:
        return JSONResponse({"error": "체크포인트 경로 아님"}, status_code=400)
    run = rel.split("/checkpoints/")[0]
    run_path = os.path.realpath(om.OUT_ROOT / run)

    def uses_run(j):
        # 학습(--output_dir)·추론(--policy.path) 인자를 실제 경로로 비교 (act_x 가 act_x_2 에 걸리지 않게)
        for a in j.get("argv") or (j.get("cmd") or "").split():
            k, sep, v = a.partition("=")
            if k in ("--output_dir", "--policy.path", "--ckpt") and v:
                rv = os.path.realpath(v)
                if rv == run_path or rv.startswith(run_path + os.sep):
                    return True
        return False
    for j in om.jobs_index():
        if j["alive"] and uses_run(j):
            return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 출력을 사용 중"}, status_code=400)
    if scope == "run":
        raw = om.OUT_ROOT / run
    else:
        step = rel.split("/checkpoints/")[1].split("/")[0]
        if not om.safe_name(step):      # '' · '..' 이면 checkpoints 폴더나 실행 전체를 가리킵니다
            return JSONResponse({"error": "체크포인트 경로 아님"}, status_code=400)
        if step == "last":
            return JSONResponse({"error": "last는 심볼릭 링크 — 숫자 체크포인트를 선택하세요"}, status_code=400)
        raw = om.OUT_ROOT / run / "checkpoints" / step
    if P.is_link(raw):
        return JSONResponse({"error": "심볼릭 링크는 삭제하지 않음"}, status_code=400)
    target = raw.resolve()
    # rel='/checkpoints/x' 처럼 run 이 비면 target 이 outputs 자체가 됩니다 — 반드시 막습니다
    if (not run.strip("/") or not om._within(target, om.OUT_ROOT) or target == om.OUT_ROOT.resolve()
            or not target.exists()):
        return JSONResponse({"error": "대상 없음"}, status_code=400)
    try:
        await asyncio.to_thread(P.remove_dir, target)     # 수 GB 면 수 초 — 이벤트 루프(E-STOP 포함)를 막지 않게
    except OSError as e:      # Windows: 다른 프로그램(탐색기·변환 중 등)이 파일을 열고 있으면 실패 — 아무것도 지우지 않음
        return JSONResponse({"error": f"지우지 못했습니다 — 이 폴더의 파일을 연 프로그램을 닫고 다시 하세요 ({e})"},
                            status_code=400)
    if scope == "run":
        om.assign_to_project("models", run, "")
    return {"ok": True}
