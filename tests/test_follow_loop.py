"""제어 탭 팔 루프 — 추종 경고 판정, 리더 팔로우 속도 상한, 토크 끄기가 밀리지 않는지. 시계를 직접 돌려 실제 시간과 무관합니다."""
import math
import threading
import time
import types

import pytest


class Arm:
    """명령을 DELAY 초 늦게, 최고 300°/초로 따라가는 모형 팔. jam 에 든 관절은 움직이지 않습니다."""
    DELAY = 0.08

    def __init__(self, joints, jam=()):
        self.q, self.jam, self.sent, self.goal = dict.fromkeys(joints, 0.0), jam, [], dict.fromkeys(joints, 0.0)
        self.bus = types.SimpleNamespace()

    def send_action(self, a):
        self.goal.update({k[:-4]: v for k, v in a.items()})
        self.sent.append((self.now, dict(self.goal)))

    def advance(self, now, dt):
        self.now = now
        old = [g for t, g in self.sent if t <= now - self.DELAY]
        if old:
            for n in self.q:
                if n not in self.jam:
                    self.q[n] += max(-300 * dt, min(300 * dt, old[-1][n] - self.q[n]))


@pytest.fixture
def drive(main_mod, monkeypatch):
    """drive(리더 각도 함수, 초, …) → (팔, 경고가 뜬 관절, 스텝마다 보낸 속도 목록)"""
    monkeypatch.setattr(main_mod, "kind", lambda: {"deg_per_unit": 1.0})
    clock = {"t": 100.0}
    monkeypatch.setattr(main_mod, "time", types.SimpleNamespace(
        perf_counter=lambda: clock["t"], time=time.time, sleep=time.sleep, strftime=time.strftime))

    def run(leader, secs, jam=(), limits=(-170.0, 170.0), hz=None, arm=None):
        joints, dt = main_mod.CTL_JOINTS, 1.0 / (hz or main_mod.ARM_HZ)
        a = arm or main_mod.ArmCtl({"side": "t"})
        if arm is None:
            a.robot = Arm(joints, jam)
            a.robot.now = clock["t"]
            a.limits = {n: (0.0, 100.0) if n == "gripper" else limits for n in joints}
            a.cmd, a.target, a.actual = (dict.fromkeys(joints, 0.0) for _ in range(3))
            a.torque = a.follow = True
        since, stuck, speed, t0 = {}, set(), [], clock["t"]
        while clock["t"] - t0 < secs:
            clock["t"] += dt
            a.robot.advance(clock["t"], dt)
            a.actual = dict(a.robot.q)
            a.target = {n: 0.0 if n == "gripper" else leader(clock["t"] - t0) for n in joints}
            before = a.cmd["shoulder_pan"]
            a.step()
            speed.append(abs(a.cmd["shoulder_pan"] - before) / dt)
            for n in joints:
                if a.off_track(n) > main_mod.track_limit(n):
                    if clock["t"] - since.setdefault(n, clock["t"]) >= main_mod.STUCK_HOLD_S:
                        stuck.add(n)
                else:
                    since.pop(n, None)
        return a, stuck, speed
    return run


def test_fast_leader_is_not_flagged(drive):
    a, stuck, _ = drive(lambda t: 60 * math.sin(math.pi * t), 6)        # 최고 약 190°/초
    assert stuck == set() and a.caught
    _, stuck, _ = drive(lambda t: 90 * t, 1.8)                          # 한 방향으로 계속
    assert stuck == set()


def test_jammed_joint_is_flagged(drive):
    _, stuck, _ = drive(lambda t: min(40.0, 40 * t), 4, jam=("elbow_flex",))
    assert stuck == {"elbow_flex"}
    _, stuck, _ = drive(lambda t: 60 * min(t, 1) + 30 * math.sin(math.pi * t), 6, jam=("elbow_flex",))   # 리더가 계속 움직여도
    assert stuck == {"elbow_flex"}


def test_follow_speed_limits(main_mod, drive):
    a, _, speed = drive(lambda t: 100.0, 0.5)                           # 켤 때 자세가 100° 벌어져 있음
    assert not a.caught and max(speed) <= main_mod.FOLLOW_DEG_S + 1e-6
    a, _, _ = drive(lambda t: 100.0, 1.0, arm=a)
    assert a.caught
    _, _, speed = drive(lambda t: 100 - 1000 * t, 0.2, arm=a)           # 따라잡은 뒤
    assert main_mod.FOLLOW_DEG_S < max(speed) <= main_mod.FOLLOW_FAST_DEG_S + 1e-6
    a.follow = False
    _, _, speed = drive(lambda t: 100.0, 0.3, arm=a)                    # 슬라이더
    assert not a.caught and max(speed) <= main_mod.SLIDER_DEG_S + 1e-6


def test_catches_up_when_leader_is_out_of_range(drive):
    a, stuck, _ = drive(lambda t: 90.0, 2, limits=(-45.0, 45.0))
    assert a.caught and a.cmd["shoulder_pan"] == 45.0 and stuck == set()


def test_slow_link_and_gap(main_mod, drive):
    a, _, _ = drive(lambda t: 0.0, 0.2)
    assert a.caught
    a.last_step -= 1.0                                                  # 통신이 1초 끊겼다 이어짐
    before = a.cmd["shoulder_pan"]
    a.target["shoulder_pan"] = 90.0
    a.step()
    assert not a.caught
    assert a.cmd["shoulder_pan"] - before <= main_mod.FOLLOW_DEG_S / main_mod.ARM_HZ + 1e-6


def test_torque_off_is_not_starved(main_mod, monkeypatch):
    """한 주기 통신이 주기보다 길어도(느린 USB) 토크 끄기가 잠금을 얻어야 합니다."""
    monkeypatch.setattr(main_mod, "torque_off_all", lambda bus: [])
    a = main_mod.ArmCtl({"side": "t"})
    a.robot = types.SimpleNamespace(bus=None, get_observation=lambda: {})
    a.torque, a.cmd = True, {}
    a._last_temp = time.perf_counter() + 1e6
    monkeypatch.setattr(a, "step", lambda: time.sleep(1.5 / main_mod.ARM_HZ))
    a.running = True
    th = threading.Thread(target=a._loop, daemon=True)
    th.start()
    try:
        time.sleep(0.1)
        t0 = time.monotonic()
        a.set_torque(False)
        assert time.monotonic() - t0 < 1.0 and a.torque is False
    finally:
        a.running = False
        th.join(2)


def test_single_dropped_packet_is_not_shown(main_mod, monkeypatch):
    """패킷 하나 빠진 것은 화면에 오류로 띄우지 않고, 계속 실패하면 띄웁니다."""
    a = main_mod.ArmCtl({"side": "t"})
    a.robot = types.SimpleNamespace(bus=None, get_observation=lambda: {})
    a._last_temp = time.perf_counter() + 1e6
    n, shown, dead = {"i": 0}, [], {"on": False}

    def step():
        shown.append(a.err)
        n["i"] += 1
        if dead["on"] or n["i"] % 5 == 0:
            raise ConnectionError("There is no status packet!")

    monkeypatch.setattr(a, "step", step)
    a.running = True
    th = threading.Thread(target=a._loop, daemon=True)
    th.start()
    try:
        time.sleep(0.8)
        assert n["i"] >= 10 and not any(shown)
        dead["on"] = True
        time.sleep(main_mod.ERR_HOLD_S + 0.4)
        assert "no status packet" in a.err
        dead["on"], n["i"] = False, 0
        time.sleep(0.1)
        assert a.err == ""
    finally:
        a.running = False
        th.join(2)


def test_arm_loop_uses_one_fine_clock(main_mod):
    """팔 루프와 그 시각을 읽는 화면 상태가 같은 perf_counter 를 쓰는지 — Windows 의 monotonic 은 15.6 ms 단위이고 기준 시각도 달라
    섞이면 이동량이 들쭉날쭉하거나 막힘 경고가 틀립니다. Linux 는 두 시계가 같아 실행 시험으로는 드러나지 않습니다."""
    import inspect

    import openmimic_routes_control as C
    for obj in (main_mod.ArmCtl, main_mod.SoftFollow, C._arms_state):
        src = inspect.getsource(obj)
        assert "perf_counter()" in src and "monotonic()" not in src, obj
