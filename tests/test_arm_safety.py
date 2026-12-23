"""팔 연결·해제 순서 — 토크를 켜기 직전 Goal_Position 재설정, 실행 준비, 실패 시 토크 해제, 제어 WebSocket 정리."""
import threading
import time
import types

import pytest
from lerobot.motors.motors_bus import MotorsBus

import openmimic_rollout as R
from conftest import ORIGIN


# ---------------------------------------------------------------- 실행(롤아웃) 준비 · 해제
class PrepBus:
    def __init__(self, name, log, calibrated=True):
        self.n, self.log = name, log
        self.is_connected, self.torque, self.cal, self.goal = False, True, calibrated, None

    def connect(self):
        self.is_connected = True
        self.log.append(f"{self.n}.connect")

    def disable_torque(self, num_retry=0):
        self.torque = False
        self.log.append(f"{self.n}.torque_off")

    @property
    def is_calibrated(self):
        return self.cal

    def write_calibration(self, c):
        self.cal = True
        self.log.append(f"{self.n}.write_cal")

    def sync_read(self, k, normalize=True, num_retry=0):
        return {"a": 100}

    def sync_write(self, k, v, normalize=True):
        self.goal = v
        self.log.append(f"{self.n}.goal")

    def disconnect(self, disable_torque=True):
        if disable_torque:
            self.torque = False
        self.is_connected = False
        self.log.append(f"{self.n}.disconnect(dt={disable_torque})")


@pytest.fixture
def fake_motors(monkeypatch):
    """_release 는 lerobot bus.disconnect 대신 모터별로 푸는 openmimic_motors 를 씁니다 — 가짜 버스에 맞춘 대역."""
    def off(bus):
        bus.log.append(f"{bus.n}.torque_off")
        bus.torque = False
        return list(getattr(bus, "dead", []))

    monkeypatch.setattr(R.M, "torque_off_all", off)
    monkeypatch.setattr(R.M, "close_port", lambda bus: setattr(bus, "is_connected", False))


class Cam:
    def __init__(self, log):
        self.is_connected, self.log = True, log

    def disconnect(self):
        self.is_connected = False
        self.log.append("cam.disconnect")


class PrepArm:
    def __init__(self, name, log, calibrated=True):
        self.id = name
        self.bus = PrepBus(name, log, calibrated)
        self.calibration = {"a": 1}
        self.cameras = {"c": Cam(log)}
        self.config = types.SimpleNamespace(disable_torque_on_disconnect=True)

    @property
    def is_connected(self):
        return self.bus.is_connected and all(c.is_connected for c in self.cameras.values())


class Bi:
    def __init__(self, log):
        self.left_arm = PrepArm("L", log, calibrated=False)
        self.right_arm = PrepArm("R", log)

    @property
    def is_connected(self):
        return self.left_arm.is_connected and self.right_arm.is_connected


def test_prepare_bus_writes_calibration_only_when_needed_and_leaves_port_closed():
    log = []
    b = Bi(log)
    for a in (b.left_arm, b.right_arm):
        R._prepare_bus(a)
    assert "L.write_cal" in log and "R.write_cal" not in log
    assert "L.goal" in log and "R.goal" in log
    assert not b.left_arm.bus.is_connected and not b.right_arm.bus.is_connected
    assert "L.disconnect(dt=False)" in log           # 준비 단계는 토크를 다시 켜지 않음


def test_release_frees_connected_arm_when_other_arm_failed(fake_motors):
    log = []
    b = Bi(log)
    b.left_arm.bus.is_connected, b.left_arm.bus.torque = True, True
    b.right_arm.cameras["c"].is_connected = False       # 오른팔 연결 실패 상태
    R._release(b)
    assert not b.left_arm.bus.is_connected and not b.left_arm.bus.torque
    assert not b.left_arm.cameras["c"].is_connected


# ---------------------------------------------------------------- 실행 중 E-STOP
def _running(tmp_path, fake_calls):
    log = []
    arm = PrepArm("A", log)
    arm.bus.is_connected = True
    arm.get_observation = lambda: fake_calls.append("obs") or {"a.pos": 1.0}
    arm.send_action = lambda a: fake_calls.append("act") or a
    arm.connect = lambda: None
    mon = R.Monitor(str(tmp_path), engine="torch")
    robot = mon.wrap_robot(arm)
    mon.robot = robot
    mon.shutdown_event = threading.Event()
    mon.watch_estop()
    return mon, robot, log


def _until(cond, secs=5.0):
    """고정 시간 대신 조건을 기다립니다 — 첫 Monitor 는 배경에서 cv2 를 불러와, 느린 디스크에서는 그동안 다른 스레드도 밀립니다."""
    end = time.monotonic() + secs
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


def test_rollout_estop_releases_while_policy_is_computing(tmp_path, fake_motors):
    """제어 루프가 추론 계산에 묶여 있어도 곧바로 토크를 풀고, 그 뒤 통신은 하지 않습니다."""
    calls = []
    mon, robot, log = _running(tmp_path, calls)
    robot.get_observation()
    (tmp_path / "cmd").write_text("estop\n")
    assert _until(lambda: mon.status.get("estop"))       # 루프는 '계산 중' — 팔 함수를 부르지 않음
    assert not robot.bus.torque and not robot.bus.is_connected
    assert mon.shutdown_event.is_set() and mon.status["estop"] and not mon.status["estop_err"]
    n = len(calls)
    with pytest.raises(R._Estop):
        robot.send_action({"a.pos": 5.0})
    assert len(calls) == n
    mon.estop()                                          # 끝나는 쪽이 다시 불러도 한 번만
    assert log.count("A.torque_off") == 1
    mon.stop()


def test_rollout_estop_waits_for_the_packet_in_flight(tmp_path, fake_motors):
    """통신 중에 누르면 그 패킷이 끝난 뒤에 풉니다 (반이중 버스에서 섞이지 않게)."""
    calls = []
    mon, robot, log = _running(tmp_path, calls)
    with mon.lock:
        (tmp_path / "cmd").write_text("estop\n")
        assert _until(lambda: mon.estopped)
        time.sleep(0.1)
        assert robot.bus.torque                          # 잠금을 쥔 동안은 풀지 않음
    mon.estop()                                          # main 이 먼저 와도 다 풀린 뒤에 돌아옴
    assert not robot.bus.torque and log.count("A.torque_off") == 1
    mon.stop()


def test_rollout_estop_reports_motor_that_did_not_answer(tmp_path, fake_motors):
    mon, robot, _ = _running(tmp_path, [])
    robot.bus.dead = ["elbow_flex"]
    (tmp_path / "cmd").write_text("estop\n")
    assert _until(lambda: mon.status.get("estop"))
    assert "전원" in mon.status["estop_err"]
    mon.stop()


# ---------------------------------------------------------------- 토크 켜기 직전 Goal 재설정
class GoalBus:
    torque_disabled = MotorsBus.torque_disabled          # 실제 lerobot 구현 그대로

    def __init__(self, log):
        self.log = log
        self.motors = {"a": types.SimpleNamespace(id=1)}
        self.present = {"a": 100}
        self.is_connected = self.is_calibrated = True

    def write(self, *a, **k):
        if a and a[0] == "Torque_Enable":
            self.log.append("torque_off")

    def connect(self):
        self.log.append("connect")

    def disable_torque(self, motors=None, num_retry=0):
        self.log.append("torque_off")

    def enable_torque(self, motors=None, num_retry=0):
        self.log.append("torque_on")

    def sync_read(self, k, motors=None, normalize=True, num_retry=0):
        self.log.append(f"read{self.present['a']}")
        return dict(self.present)

    def sync_write(self, k, v, normalize=True, num_retry=0):
        self.log.append(f"goal{v['a']}")

    def write_calibration(self, c):
        pass


class GoalArm:
    def __init__(self, log):
        self.bus = GoalBus(log)
        self.cameras, self.calibration, self.log = {}, {}, log

    def configure(self):
        with self.bus.torque_disabled():
            self.log.append("mode/gain")
            self.bus.present = {"a": 90}                  # 토크가 꺼진 사이 팔이 처짐


SAFE_ORDER = ["torque_off", "mode/gain", "read90", "goal90", "torque_on"]


def test_rollout_sets_goal_to_sagged_position_right_before_torque_on():
    log = []
    a = GoalArm(log)
    R._goal_before_torque(a.bus)
    a.configure()
    assert log == SAFE_ORDER


def test_control_connect_sets_goal_before_torque_and_unwraps(main_mod, monkeypatch):
    log = []
    a = GoalArm(log)

    class LateCam:
        def connect(self):
            log.append("cam")
            a.bus.present = {"a": 80}

    a.cameras = {"c": LateCam()}
    monkeypatch.setattr(main_mod, "torque_off_all", lambda b: log.append("torque_off_all"))
    monkeypatch.setattr(main_mod, "_snapshot_calib", lambda b, c: None)
    main_mod.connect_follower(a)
    assert log[-5:] == SAFE_ORDER
    assert "enable_torque" not in vars(a.bus)            # 감싼 함수는 configure 뒤에 떼어 냄


# ---------------------------------------------------------------- 제어 WebSocket 정리
def test_control_ws_releases_arm_when_camera_open_fails(main_mod, client, monkeypatch):
    calls, closed = [], []

    class FakeArm:
        connected = follow = torque = False
        health_stop = ""

        def connect(self):
            self.connected = True
            calls.append("connect")

        def disconnect(self):
            self.connected = False
            calls.append("disconnect")

        def stop_loop(self):
            calls.append("stop_loop")

    def boom():
        raise RuntimeError("cam open fail")

    monkeypatch.setattr(main_mod, "ARMS", {"left": FakeArm()})
    monkeypatch.setattr(main_mod, "LEADERS", {})
    monkeypatch.setattr(main_mod.CAMS, "open", boom)
    monkeypatch.setattr(main_mod.CAMS, "close", lambda: closed.append(1))
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/control", headers=ORIGIN) as ws:
            ws.receive_text()
    for _ in range(20):
        if "disconnect" in calls and closed and main_mod.CTL_OWNER is None:
            break
        time.sleep(0.1)
    assert "disconnect" in calls and closed and main_mod.CTL_OWNER is None
