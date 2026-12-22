"""수집 worker(main.worker_record) 상태 기계 — 팔·lerobot record_loop 만 가짜로 바꾸고 실제 LeRobotDataset 에 씁니다.

키(s·n·r·q·p)는 웹과 같은 경로(send_cmd → run_dir/cmd 파일)로 넣습니다.
"""
import threading
import time
import types

import numpy as np
import pytest

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


class FakeArm:
    name = "so101_follower"
    calibration = {"ok": True}

    def __init__(self, pos=0.0, log=None):
        self.pos, self.log = pos, log if log is not None else []
        self.bus = types.SimpleNamespace(sync_read=None)

    @property
    def observation_features(self):
        return {k: float for k in JOINTS}

    @property
    def action_features(self):
        return {k: float for k in JOINTS}

    def get_observation(self):
        return {k: self.pos for k in JOINTS}

    def send_action(self, action):
        self.log.append((time.monotonic(), action[JOINTS[0]], action[JOINTS[-1]]))
        self.pos = action[JOINTS[0]]
        return action

    def get_action(self):
        return {k: self.pos for k in JOINTS}


class FakeGuard:
    def __init__(self, buses):
        pass

    def start(self):
        pass

    def poll(self, force=False):
        return ""

    def state(self):
        return {"level": "ok", "msgs": [], "temp": {}, "maxtemp": None}


def fake_record_loop(robot, events, fps, teleop=None, dataset=None, control_time_s=None, single_task=None, **_):
    """lerobot record_loop 과 같은 약속만: exit_early 를 보면 지우고 끝, dataset 이 있으면 프레임을 더함."""
    t_end = time.monotonic() + control_time_s
    while time.monotonic() < t_end:
        obs = robot.get_observation()
        robot.send_action(teleop.get_action())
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

    def go(reset_s, script, devices=None):
        if devices:
            monkeypatch.setattr(M, "make_devices", lambda spec: (*devices, [FakeArm()]))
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


def test_follower_approaches_leader_slowly(main_mod, worker):
    """켤 때와 저장 뒤에 리더가 멀리 있어도 한 번에 튀지 않고, 따라잡은 뒤에 녹화가 시작되는지."""
    M, log = main_mod, []
    robot, leader = FakeArm(0.0, log), FakeArm(60.0)
    marks = {}

    def script(get, key, seen):
        wait(get, lambda s: s.get("phase") == "ready", seen=seen)
        key("s")                                                    # 아직 다가가는 중에 누름
        wait(get, lambda s: s.get("phase") == "record", seen=seen)
        marks["rec"] = robot.pos
        time.sleep(0.3)
        leader.pos = 0.0                                            # 저장하는 동안 리더를 옮긴 것과 같은 상황
        key("n")
        wait(get, lambda s: s.get("phase") == "ready" and s.get("recorded") == 1, seen=seen)
        time.sleep(0.8)
        key("q")

    rc, info, _ = worker(0, script, devices=(robot, leader))
    assert rc == 0 and info["total_episodes"] == 1
    assert marks["rec"] >= 60 - M.FOLLOW_NEAR_DEG
    start = [p for _t, p, _g in log[:12]]
    assert start[0] <= M.FOLLOW_DEG_S * 0.05 + 1e-6 and start == sorted(start)
    assert max(b - a for a, b in zip(start, start[1:])) <= M.FOLLOW_DEG_S * 0.05 + 1e-6
    assert log[-1][1] == 0.0


@pytest.mark.parametrize("when", ["ready", "record", "saving"])
def test_estop_releases_at_once_and_keeps_saved_episodes(main_mod, worker, monkeypatch, when):
    """대기·녹화·저장 중 어디서 눌러도 바로 토크를 풀고, 그 뒤에는 팔에 보내지 않습니다."""
    M, log, freed = main_mod, [], []
    robot, leader = FakeArm(0.0, log), FakeArm(0.0)
    monkeypatch.setattr(M, "close_arm", lambda d, **k: freed.append((d, time.monotonic())) or [])
    if when == "saving":
        from lerobot.datasets import LeRobotDataset
        orig = LeRobotDataset.save_episode

        def slow(self, *a, **k):
            time.sleep(1.5)
            return orig(self, *a, **k)
        monkeypatch.setattr(LeRobotDataset, "save_episode", slow)
    marks = {}

    def script(get, key, seen):
        wait(get, lambda s: s.get("phase") == "ready", seen=seen)
        if when != "ready":
            key("s")
            wait(get, lambda s: s.get("phase") == "record", seen=seen)
            time.sleep(0.3)
        if when == "saving":
            key("n")
            wait(get, lambda s: s.get("phase") == "saving", seen=seen)
        marks["t"] = time.monotonic()
        key("e")
        wait(get, lambda s: s.get("estop"), seen=seen)

    rc, info, _ = worker(0, script, devices=(robot, leader))
    assert rc == 0
    assert [d for d, _t in freed] == [robot, leader]                # 한 번씩만
    t_free = freed[0][1]
    assert t_free - marks["t"] < 0.5
    assert all(t <= t_free for t, *_ in log)
    assert info.get("total_episodes", 0) == (1 if when == "saving" else 0)


def test_soft_follow_units_and_gap(main_mod, monkeypatch):
    M, clock = main_mod, {"t": 10.0}
    monkeypatch.setattr(M, "time", types.SimpleNamespace(perf_counter=lambda: clock["t"]))
    r, sent = types.SimpleNamespace(get_observation=lambda: {"a.pos": 0.0, "gripper.pos": 0.0, "cam": 1}), []
    r.send_action = sent.append
    s = M.SoftFollow(r, 1.8)                                        # OMX: 1 단위 = 1.8°
    r.get_observation()
    r.send_action({"a.pos": 100.0, "gripper.pos": 100.0})
    assert sent[-1]["a.pos"] == pytest.approx(M.FOLLOW_DEG_S * 0.05 / 1.8)
    assert sent[-1]["gripper.pos"] == pytest.approx(M.FOLLOW_DEG_S * 0.05)
    for _ in range(60):
        clock["t"] += 1 / 30
        r.send_action({"a.pos": 100.0, "gripper.pos": 100.0})
    assert s.caught and sent[-1] == {"a.pos": 100.0, "gripper.pos": 100.0}
    clock["t"] += 1 / 30
    r.send_action({"a.pos": 60.0, "gripper.pos": 100.0})            # 따라잡은 뒤에는 lerobot 그대로
    assert sent[-1]["a.pos"] == 60.0
    clock["t"] += 5                                                 # 저장하느라 끊김 → 마지막 명령에서 다시 천천히
    r.send_action({"a.pos": -60.0, "gripper.pos": 100.0})
    assert not s.caught and sent[-1]["a.pos"] == pytest.approx(60 - M.FOLLOW_DEG_S * 0.05 / 1.8)
