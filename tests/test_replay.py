"""에피소드 재생(openmimic_rollout.replay_main) — 가짜 팔로 순서·중지·E-STOP·서보 이상을 봅니다.

실제 lerobot 설정 파서·LeRobotDataset 을 쓰고, 팔만 가짜로 바꿉니다 (make_robot_from_config).
연결 준비(_prepare_bus · _goal_before_torque)는 test_arm_safety 가 따로 봅니다.
"""
import json
import sys
import types

import numpy as np
import pytest

import openmimic_rollout as R

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
N = 12


@pytest.fixture(scope="module")
def ds_root(tmp_path_factory):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = tmp_path_factory.mktemp("rp") / "rp_ds"
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
             "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}}
    ds = LeRobotDataset.create(repo_id="local/rp_ds", fps=30, root=root, robot_type="so101_follower",
                               features=feats, use_videos=False)
    for ep in range(2):
        for i in range(N):
            a = np.full(6, 100 * ep + 10 + i, dtype="float32")     # 에피소드 1: 110, 111, ... — 알아보기 쉬운 값
            ds.add_frame({"observation.state": a, "action": a, "task": "pick"})
        ds.save_episode()
    ds.finalize()
    return root


class FakeRobot:
    def __init__(self):
        self.pos = {k: 0.0 for k in JOINTS}
        self.sent = []
        self.hook = None

    @property
    def action_features(self):
        return {k: float for k in JOINTS}

    def connect(self):
        pass

    def get_observation(self):
        return dict(self.pos)

    def send_action(self, a):
        self.sent.append(dict(a))
        self.pos.update(a)
        if self.hook:
            self.hook(self)
        return a


class FakeGuard:
    reason = ""
    after = 10 ** 9

    def __init__(self, buses):
        self.n = 0

    def start(self):
        pass

    def poll(self, force=False):
        self.n += 1
        return FakeGuard.reason if self.n > FakeGuard.after else ""

    def state(self):
        return {"level": "ok", "msgs": []}


@pytest.fixture
def run(tmp_path, ds_root, monkeypatch):
    import lerobot.robots as lr_robots
    import openmimic_health
    robot = FakeRobot()
    released = []
    monkeypatch.setattr(lr_robots, "make_robot_from_config", lambda cfg: robot)
    monkeypatch.setattr(R, "_prepare_bus", lambda arm: None)
    monkeypatch.setattr(R, "_goal_before_torque", lambda bus: None)
    monkeypatch.setattr(R, "_release", lambda r: released.append(r))
    monkeypatch.setattr(R, "MOVE_MIN_S", 0.1)
    monkeypatch.setattr(openmimic_health, "HealthGuard", FakeGuard)
    monkeypatch.setattr(FakeGuard, "reason", "")
    monkeypatch.setattr(FakeGuard, "after", 10 ** 9)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    robot.bus = types.SimpleNamespace(sync_read=None)
    rd = tmp_path / "run"

    def go(speed=1.0):
        R.replay_main(["--robot.type=so101_follower", "--robot.port=/dev/null", "--robot.id=f", "--robot.cameras={}",
                       "--dataset.repo_id=local/rp_ds", f"--dataset.root={ds_root}", "--dataset.episode=1"],
                      {"run_dir": str(rd), "speed": str(speed)})
        return json.loads((rd / "status.json").read_text())

    return robot, released, rd, go


def _frames(sent):
    """보낸 명령 중 데이터셋 프레임 값(110~121)과 정확히 같은 것의 순서."""
    return [int(a["gripper.pos"]) for a in sent if float(a["gripper.pos"]).is_integer() and 110 <= a["gripper.pos"] < 110 + N]


def test_replay_approach_frames_return(run):
    robot, released, rd, go = run
    st = go()
    sent = robot.sent
    first = next(i for i, a in enumerate(sent) if a["gripper.pos"] == 110)            # 천천히 이동의 마지막 = 첫 프레임 자세
    assert first > 0 and all(0 < a["gripper.pos"] <= 110 for a in sent[:first])     # 0 → 110 을 여러 번에 나눠 (튀지 않게)
    assert _frames(sent[first + 1:first + 1 + N]) == list(range(110, 110 + N))       # 프레임 순서 그대로
    tail = sent[first + 1 + N:]
    assert tail and tail[-1] == {k: 0.0 for k in JOINTS}                              # 시작 자세로 복귀
    assert all(b["gripper.pos"] <= a["gripper.pos"] for a, b in zip(tail, tail[1:]))
    assert st["phase"] == "done" and st["err"] == "" and st["frame"] == N and st["total"] == N
    assert released == [robot]


def test_replay_estop_releases_without_return(run):
    robot, released, rd, go = run

    def hook(r):
        if r.sent[-1]["gripper.pos"] == 115:
            (rd / "cmd").write_text("estop\n")
    robot.hook = hook
    st = go()
    assert robot.sent[-1]["gripper.pos"] == 115        # E-STOP 뒤로는 한 번도 보내지 않음 (복귀 없음)
    assert st["phase"] == "done" and st["err"] == "E-STOP"
    assert released == [robot]


def test_replay_health_stop_releases_without_return(run):
    robot, released, rd, go = run
    FakeGuard.reason, FakeGuard.after = "gripper: 서보 보호 동작 (Overload)", 8
    st = go()
    assert not any(a == {k: 0.0 for k in JOINTS} for a in robot.sent[1:])     # 복귀하지 않음
    assert st["phase"] == "error" and "서보 상태 이상" in st["err"]
    assert st["health_stop"].startswith("gripper")
    assert released == [robot]


def test_replay_stop_returns_to_start(run):
    robot, released, rd, go = run

    def hook(r):
        if r.sent[-1]["gripper.pos"] == 113:
            r.hook = None
            raise KeyboardInterrupt        # 작업 탭 '중지' (SIGINT)
    robot.hook = hook
    st = go()
    assert robot.sent[-1] == {k: 0.0 for k in JOINTS}
    assert 114 not in _frames(robot.sent)
    assert st["phase"] == "done" and st["err"] == "중지됨"


def test_replay_api_rejects(client, main_mod, ds_root, monkeypatch):
    from conftest import ORIGIN
    import shutil
    dst = main_mod.DATA_ROOT / "rp_ds"
    if not dst.exists():
        shutil.copytree(ds_root, dst)
    post = lambda b: client.post("/api/replay", json=b, headers=ORIGIN)    # noqa: E731
    assert post({"ds": "nope", "ep": 0}).status_code == 400
    r = post({"ds": "rp_ds", "ep": 5})
    assert r.status_code == 400 and "범위" in r.json()["error"]
    r = post({"ds": "rp_ds", "ep": 0, "speed": 3})
    assert r.status_code == 400
    assert client.get("/api/replay/status").json() == {"alive": False, "job": ""}
    assert client.post("/api/estop/replay_x", headers=ORIGIN).status_code == 400
