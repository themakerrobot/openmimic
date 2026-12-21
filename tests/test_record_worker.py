"""수집 worker(main.worker_record) 상태 기계 — 팔·lerobot record_loop 만 가짜로 바꾸고 실제 LeRobotDataset 에 씁니다.

키(s·n·r·q·p)는 웹과 같은 경로(send_cmd → run_dir/cmd 파일)로 넣습니다.
"""
import threading
import time

import numpy as np
import pytest

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


class FakeArm:
    name = "so101_follower"
    calibration = {"ok": True}
    bus = None

    @property
    def observation_features(self):
        return {k: float for k in JOINTS}

    @property
    def action_features(self):
        return {k: float for k in JOINTS}

    def get_observation(self):
        return {k: 0.0 for k in JOINTS}


class FakeGuard:
    def __init__(self, buses):
        pass

    def start(self):
        pass

    def poll(self, force=False):
        return ""

    def state(self):
        return {"level": "ok", "msgs": [], "temp": {}, "maxtemp": None}


def fake_record_loop(robot, events, fps, dataset=None, control_time_s=None, single_task=None, **_):
    """lerobot record_loop 과 같은 약속만: exit_early 를 보면 지우고 끝, dataset 이 있으면 프레임을 더함."""
    t_end = time.monotonic() + control_time_s
    while time.monotonic() < t_end:
        obs = robot.get_observation()
        if dataset is not None:
            a = np.array([obs[k] for k in JOINTS], dtype="float32")
            dataset.add_frame({"observation.state": a, "action": a, "task": single_task})
        if events["exit_early"]:
            events["exit_early"] = False
            break
        time.sleep(1.0 / fps)


@pytest.fixture
def worker(main_mod, monkeypatch, tmp_path):
    import lerobot.scripts.lerobot_record as lrr
    import openmimic_health
    M = main_mod
    monkeypatch.setattr(lrr, "record_loop", fake_record_loop)
    monkeypatch.setattr(openmimic_health, "HealthGuard", FakeGuard)
    monkeypatch.setattr(M, "make_devices", lambda spec: (FakeArm(), FakeArm(), [FakeArm()]))
    monkeypatch.setattr(M, "connect_follower", lambda d: None)
    monkeypatch.setattr(M, "connect_leader", lambda d: None)
    monkeypatch.setattr(M, "close_arm", lambda d, **k: None)
    monkeypatch.setattr(M.P, "install_stop_handlers", lambda fn: None)
    monkeypatch.setattr(M, "READY_CHUNK_S", 0.2)

    def go(reset_s, script):
        name = f"rw_{reset_s}_{int(time.time() * 1000) % 100000}"
        jid = f"record_{name}"
        spec = {"robot": "so101", "mode": "single", "arms": [], "cameras": {}, "fps": 30, "task": "pick",
                "num_episodes": 5, "episode_time_s": 30, "reset_time_s": reset_s,
                "repo_id": f"local/{name}", "root": str(M.DATA_ROOT / name), "resume": False,
                "streaming_encoding": False, "max_relative_target": None}
        M.save_json(M.JOB_DIR / f"{jid}.json", {"id": jid, "kind": "record", "spec": spec})
        seen = []
        err = []

        def drive():
            try:
                script(lambda: M.record_status(jid), lambda k: M.send_cmd(jid, k), seen)
            except Exception as e:      # noqa: BLE001
                err.append(e)
                M.send_cmd(jid, "q")

        th = threading.Thread(target=drive, daemon=True)
        th.start()
        rc = M.worker_record(jid)
        th.join(5)
        assert not err, err
        info = M.load_json(M.DATA_ROOT / name / "meta/info.json", {})
        return rc, info, seen

    return go


def wait(get, cond, timeout=20.0, seen=None):
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        st = get()
        if seen is not None and st.get("phase") and (not seen or seen[-1] != (st["phase"], bool(st.get("auto")))):
            seen.append((st["phase"], bool(st.get("auto"))))
        if cond(st):
            return st
        time.sleep(0.03)
    raise AssertionError(f"시간 초과 — 마지막 상태 {get()}")


def test_reset_time_auto_starts_next_episode(worker):
    def script(get, key, seen):
        wait(get, lambda s: s.get("phase") == "ready", seen=seen)
        st = get()
        assert not st.get("auto") and not st.get("phase_len")      # 첫 에피소드는 직접 시작
        key("s")
        wait(get, lambda s: s.get("phase") == "record", seen=seen)
        time.sleep(0.3)
        key("n")
        st = wait(get, lambda s: s.get("phase") == "ready" and s.get("recorded") == 1, seen=seen)
        assert st["auto"] and st["phase_len"] == 1                 # 리셋 1 초
        t0 = time.monotonic()
        wait(get, lambda s: s.get("phase") == "record", seen=seen)   # 키 없이 자동 시작
        assert 0.7 < time.monotonic() - t0 < 4.0
        time.sleep(0.3)
        key("n")
        wait(get, lambda s: s.get("phase") == "ready" and s.get("recorded") == 2 and s.get("auto"), seen=seen)
        key("p")                                                    # 이번 리셋은 멈춤 → 직접 시작
        wait(get, lambda s: s.get("phase") == "ready" and not s.get("auto"), seen=seen)
        time.sleep(1.6)
        assert get()["phase"] == "ready"
        key("q")

    rc, info, seen = worker(1, script)
    assert rc == 0 and info["total_episodes"] == 2


def test_reset_zero_keeps_manual_start(worker):
    def script(get, key, seen):
        wait(get, lambda s: s.get("phase") == "ready", seen=seen)
        key("s")
        wait(get, lambda s: s.get("phase") == "record", seen=seen)
        time.sleep(0.3)
        key("n")
        wait(get, lambda s: s.get("phase") == "ready" and s.get("recorded") == 1, seen=seen)
        key("p")                    # 자동 시작이 없으면 무시
        time.sleep(1.2)
        st = get()
        assert st["phase"] == "ready" and not st.get("auto")
        key("q")

    rc, info, seen = worker(0, script)
    assert rc == 0 and info["total_episodes"] == 1
