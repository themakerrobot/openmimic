"""가상 팔 — 기존 기능과 섞이지 않는지. MuJoCo 없이도 됩니다 (팔 프로세스는 물리 없이 띄움)."""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from conftest import ORIGIN


@pytest.fixture
def va(main_mod, monkeypatch):
    VA = main_mod.VA
    om = main_mod
    keep = json.loads(json.dumps(om.CFG))
    tool = [sys.executable, str(VA.TOOL)]
    real = om.start_job

    def start_job(kind, argv, **kw):       # 물리·카메라 렌더링 없이 — 테스트는 서버 쪽 규칙만 봅니다
        assert argv[:2] == tool
        return real(kind, argv + ["--physics", "none"], **kw)
    monkeypatch.setattr(om, "start_job", start_job)
    yield VA
    if VA.active():
        VA.stop()
    om._write_active_config(keep)
    om.sync_active_env()


def _post(client, path, body=None):
    return client.post(path, json=body or {}, headers=ORIGIN)


def test_off_by_default_changes_nothing(main_mod, client):
    import cv2
    import serial
    assert not main_mod.VA.active()
    assert "virtual" not in serial.Serial.__module__ and "virtual" not in cv2.VideoCapture.__module__
    page = client.get("/control").text
    assert "class=vabar" not in page and "b-virtual" not in page.split("</style>")[-1]
    assert "vaStart(this)" in client.get("/setup").text and "vaStart(this)" in client.get("/setup/wizard").text
    assert _post(client, "/api/virtual/cmd", {"cmd": "reset"}).status_code == 400


@pytest.mark.parametrize("port", ["COM7", "/dev/openmimic-test"])       # 하나는 이 OS 의 검증에 걸리는 값 — 그래도 그대로 돌아와야 함
def test_on_and_off_restores_the_real_environment(main_mod, client, va, port):
    import serial
    om, real = main_mod, serial.Serial
    cfg = json.loads(json.dumps(om.CFG))
    cfg["arms"][0]["follower_port"] = port
    om._write_active_config(cfg)
    name = om.env_name()
    before = json.loads(json.dumps(om.CFG))

    r = _post(client, "/api/virtual/start", {"robot": "so101", "mode": "single"})
    assert r.status_code == 200, r.text
    assert va.active() and va.state() and om.env_name() == "virtual-so101-single"
    assert {p["dev"] for p in om.list_serial_ports()} == {"virtual://main_follower", "virtual://main_leader"}
    assert om.port_present("virtual://main_follower") and not om.port_present("virtual://nope")
    assert all(c["ok"] for roles in om.calib_status().values() for c in roles.values())
    for p in ("/", "/setup", "/setup/wizard", "/control", "/collect", "/rollout", "/train", "/jobs"):
        html = client.get(p).text
        assert "class=vabar" in html and "b-virtual" in html, p
    assert port not in client.get("/setup").text.split("</style>")[-1]
    # 실제 팔 설정을 바꾸는 요청은 막습니다
    for path in sorted(va.LOCKED):
        r = _post(client, path, {"name": name, "robot": "omx", "mode": "bimanual"})
        assert r.status_code == 400 and r.json()["error"] == va.LOCK_MSG, path
    assert _post(client, "/api/virtual/start", {"robot": "so101", "mode": "single"}).status_code == 400
    assert _post(client, "/api/virtual/cmd", {"cmd": "w", "board": 1}).status_code == 200
    for bad in ({"cmd": "w", "board": 9}, {"cmd": "v", "board": 1, "value": "9\nq"}, {"cmd": "q"}, {"cmd": "w", "board": True}):
        assert _post(client, "/api/virtual/cmd", bad).status_code == 400

    pid = va.state()["pid"]
    assert _post(client, "/api/virtual/stop").status_code == 200
    assert {**om.CFG, "env_name": name} == {**before, "env_name": name} and om.env_name() == name
    assert serial.Serial is real
    assert not any(e["name"].startswith("virtual") for e in om.list_envs())
    end = time.monotonic() + 5
    while va.P.pid_exists(pid) and time.monotonic() < end:
        time.sleep(0.1)
    assert not va.state()


def test_server_restart_goes_back_to_the_real_arm(main_mod, va):
    name = main_mod.env_name()
    va.start("omx", "single")
    assert main_mod.robot_key() == "omx"
    va.boot()
    assert not va.active() and main_mod.env_name() == name and not va.state()


def test_a_person_s_environment_with_the_same_name_is_kept(main_mod, va):
    f = main_mod._env_file("virtual-so101-single")
    mine = dict(json.loads(json.dumps(main_mod.DEFAULT_CONFIG)), env_name="virtual-so101-single")
    main_mod.save_json(f, mine)
    try:
        va.start("so101", "single")
        assert main_mod.env_name() == "virtual-so101-single-2"
        va.stop()
        assert main_mod.load_json(f, {}) == mine
    finally:
        f.unlink()


def test_virtual_and_real_data_do_not_mix(main_mod, monkeypatch):
    VA = main_mod.VA
    v = {"features": {"observation.images.virtual_top": {}}}
    v2 = {"features": {"observation.images.left_virtual_wrist": {}}}
    r = {"features": {"observation.images.top": {}, "action": {}}}
    assert VA.is_virtual_dataset(v) and VA.is_virtual_dataset(v2) and not VA.is_virtual_dataset(r)
    assert VA.dataset_mismatch(v) and not VA.dataset_mismatch(r)
    monkeypatch.setattr(VA, "active", lambda cfg=None: True)
    assert not VA.dataset_mismatch(v) and VA.dataset_mismatch(r)
    assert main_mod.active_project() == ("", None)      # 가상 데이터가 실제 프로젝트에 들어가지 않게


@pytest.mark.parametrize("task,status,mine,expect", [
    ({"success": True, "resets": 3}, {}, [], ["success"]),
    ({"success": True, "resets": 2}, {"phase": "done", "elapsed": 30}, [], ["fail"]),    # 큐브를 새로 놓기 전의 성공은 세지 않음
    ({}, {"phase": "done", "elapsed": 30}, [], ["fail"]),
    ({}, {"phase": "done", "elapsed": 8}, [], []),                                       # 사람이 중간에 멈춤
    ({}, {"phase": "error", "elapsed": 30}, [], []),
    ({}, {"phase": "done", "elapsed": 30}, ["success"], ["success"]),                    # 사람이 먼저 적음
])
def test_rollout_is_judged_by_the_server(main_mod, monkeypatch, tmp_path, task, status, mine, expect):
    om, VA = main_mod, main_mod.VA
    monkeypatch.setattr(om, "TRIALS_FILE", tmp_path / "t.json")
    om.save_json(om.TRIALS_FILE, {"m": [{"t": "", "result": x, "job": "j"} for x in mine]})
    killed, alive = [], iter([True, False])
    monkeypatch.setattr(om, "job_alive", lambda j: next(alive))
    monkeypatch.setattr(om, "kill_job", lambda jid, **k: killed.append(jid))
    monkeypatch.setattr(om, "run_dir", lambda jid: tmp_path)
    monkeypatch.setattr(VA, "state", lambda: {"task": task})
    monkeypatch.setattr(VA.time, "sleep", lambda s: None)
    om.save_json(tmp_path / "status.json", status)
    VA.watch("j", "m", {"virtual_task": True, "resets0": 2, "duration": 30})
    assert [x["result"] for x in om.load_trials().get("m", [])] == expect
    assert killed == (["j"] if expect == ["success"] and not mine else [])


def test_auto_demo_moves_the_cube_in_simulation(monkeypatch, tmp_path):
    """물리만 — 화면(OpenGL) 없이도 자동 시연 궤적이 큐브를 초록 칸에 놓는지. 모델은 한글·공백이 든 폴더에서 읽습니다."""
    pytest.importorskip("mujoco")
    monkeypatch.setenv("MUJOCO_GL", "disable")
    import openmimic_virtual_world as W
    monkeypatch.setattr(W, "gl_ready", lambda: True)
    here = tmp_path / "바탕 화면"
    here.mkdir()
    src = W.ROBOTS["so101"]["mjcf"]
    for f in (src, *src.parent.glob("*.stl")):
        shutil.copy(f, here)
    monkeypatch.setitem(W.ROBOTS["so101"], "mjcf", here / src.name)
    w = W.World(seed=3)
    pts = w.plan_demo()
    assert not w.state()["success"]
    t, on = 0.0, [True] * len(w.qadr)
    while t < pts[-1][0] + 1 and not w.success:
        w.set_targets(w.ticks(W.interp(pts, t)), on)
        w.step(0.02)
        t += 0.02
    assert w.success


def test_cube_task_with_cameras_and_leader_follow(main_mod, client, monkeypatch):
    """물리 · 카메라 렌더링 · 제어 탭의 리더 팔로우까지 실제로. OpenGL 이 없는 PC 는 건너뜁니다 (CI 는 OPENMIMIC_TEST_GL=1 로 강제)."""
    pytest.importorskip("mujoco")
    import cv2
    import numpy as np
    om, VA = main_mod, main_mod.VA
    keep = json.loads(json.dumps(om.CFG))
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    try:
        VA.start("so101", "single")
        if not VA.physics():
            assert not os.environ.get("OPENMIMIC_TEST_GL"), "MuJoCo 화면을 만들지 못했습니다"
            pytest.skip("OpenGL 없음")
        for name in ("top", "wrist"):
            cap, end = cv2.VideoCapture(f"virtual://cam_{name}"), time.monotonic() + 20
            while True:
                ok, img = cap.read()
                b, g, r = (img[..., i].astype(int) for i in range(3))
                green = int(np.sum((g > r + 40) & (g > b + 40)))
                if (ok and img.std() > 10 and (name == "wrist" or green > 50)) or time.monotonic() > end:
                    break
            cap.release()
            assert img.std() > 10 and (name == "wrist" or green > 50), (name, img.std(), green)      # top 에는 초록 칸이 보여야 함
        n = VA.state()["task"]["resets"]
        with client.websocket_connect("/ws/control", headers=ORIGIN) as ws:
            def until(cond, secs):
                end = time.monotonic() + secs
                while time.monotonic() < end:
                    m = ws.receive_json()
                    if cond(m):
                        return True
                return False
            assert until(lambda m: m["type"] == "state" and m["arms"]["main"]["actual"], 20)
            ws.send_json({"type": "follow", "on": True})
            assert until(lambda m: m["type"] == "state" and m["arms"]["main"]["follow"], 10)
            assert _post(client, "/api/virtual/cmd", {"cmd": "demo"}).status_code == 200
            assert until(lambda m: VA.state()["task"]["success"], 60), VA.state()["task"]
        assert VA.state()["task"]["resets"] >= n
    finally:
        end = time.monotonic() + 10
        while om.robot_busy() and time.monotonic() < end:
            time.sleep(0.1)
        VA.stop()
        om._write_active_config(keep)
        om.sync_active_env()


def test_english_message_has_no_stray_space(main_mod):
    en = main_mod.to_en(main_mod.VA.LOCK_MSG)
    assert "'Turn off virtual arm'" in en
    assert main_mod.to_en("'x'를 누른 뒤 하세요").startswith("'x' at the bottom")


def test_the_arm_process_exits_when_openmimic_is_gone(tmp_path, main_mod):
    """OpenMimic 이 강제로 꺼지면 가상 팔도 스스로 끝납니다 (10초 뒤)."""
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    p = subprocess.Popen([sys.executable, str(main_mod.VA.TOOL), "--physics", "none", "--parent", str(gone.pid)],
                         env={**os.environ, "OPENMIMIC_HOME": str(tmp_path)})
    try:
        assert p.wait(timeout=30) == 0
    finally:
        p.kill()
