"""ROS2 연결 — 단위 변환 · 명령을 받는 조건 · 기본 꺼짐. 네트워크로 주고받는 것은 cyclonedds 가 있을 때만."""
import math
import threading
import time
from types import SimpleNamespace

import pytest

import openmimic_ros2 as R

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def _arm(**kw):
    d = dict(torque=True, health_stop="", follow=False, fb_hz=None, actual=dict.fromkeys(J, 0.0), target={},
             limits={j: ((0.0, 100.0) if j == "gripper" else (-90.0, 90.0)) for j in J})
    return SimpleNamespace(**{**d, **kw})


@pytest.fixture
def link(main_mod, monkeypatch, tmp_path):
    monkeypatch.setattr(R, "FILE", tmp_path / "ros2.json")
    ln = R.Link()
    ln.k3, ln.urdf, ln.joints = main_mod.kind3d(main_mod.ROBOT_KINDS["so101"]), main_mod.URDF_DIR / "so101.urdf", J
    ln.grip = R.gripper_range(ln.k3, ln.urdf)
    yield ln
    ln.detach()


@pytest.mark.parametrize("robot", ["so101", "omx"])
def test_units_match_the_3d_view(main_mod, robot):
    k = main_mod.ROBOT_KINDS[robot]
    k3 = main_mod.kind3d(k)
    grip = R.gripper_range(k3, main_mod.URDF_DIR / k["urdf"])
    assert R.to_rad("shoulder_pan", 90 if robot == "so101" else 50, k3, grip) == pytest.approx(math.pi / 2)
    assert (R.to_rad("gripper", 0, k3, grip), R.to_rad("gripper", 100, k3, grip)) == pytest.approx(grip)
    for j in J:
        assert R.from_rad(j, R.to_rad(j, 37.5, k3, grip), k3, grip) == pytest.approx(37.5)


def test_nothing_runs_until_switched_on(link):
    link.attach({"main": _arm()}, J, link.k3, link.urdf)
    assert link._thread is None and not link.publish and not link.commands


def test_commands_are_filtered_and_clamped(link):
    a = _arm()
    link.arms = {"main": a}
    link._command(["shoulder_pan", "nope", "wrist_roll", "elbow_flex"], [math.pi / 4, 1.0, math.nan, 99.0], link.grip)
    assert a.target == {"shoulder_pan": pytest.approx(45.0), "elbow_flex": 90.0}
    assert link.got == 1
    for blocked in (_arm(torque=False), _arm(health_stop="과열"), _arm(follow=True)):
        link.arms = {"main": blocked}
        link._command(["shoulder_pan"], [0.5], link.grip)
        assert blocked.target == {}
    assert link.got == 1


def test_two_arms_need_a_prefix(link):
    a, b = _arm(), _arm()
    link.arms = {"left": a, "right": b}
    link._command(["left_shoulder_pan", "shoulder_pan", "right_gripper"], [0.0, 1.0, link.grip[1]], link.grip)
    assert a.target == {"shoulder_pan": 0.0} and b.target == {"gripper": 100.0}
    assert link._positions(link.grip)[0][0] == "left_shoulder_pan" and len(link._positions(link.grip)[0]) == 12


def test_domain_is_checked_and_remembered(link, monkeypatch):
    for bad in (-1, 102, True, "3", None, 2.0):
        with pytest.raises(ValueError):
            link.set_domain(bad)
    link.commands = True
    link.set_domain(7)
    assert R.load_domain() == 7 and not link.commands
    R.FILE.unlink()
    monkeypatch.setenv("ROS_DOMAIN_ID", "12")
    assert R.load_domain() == 12


def test_missing_package_leaves_the_control_tab_working(client, main_mod, monkeypatch):
    monkeypatch.setattr(R, "_types", None)
    monkeypatch.setitem(__import__("sys").modules, "cyclonedds.core", None)
    assert R.missing()
    monkeypatch.setattr(main_mod, "ports_configured", lambda: True)
    monkeypatch.setattr(main_mod, "calib_status", lambda: {})
    html = client.get("/control").text
    assert "cyclonedds" in html and "id=btrq" in html


def test_every_adapter_is_used(monkeypatch):
    """Hyper-V·WSL·VPN 어댑터가 있어도 실제 네트워크가 빠지지 않게 — 켜져 있는 것만, 기본 경로가 먼저, 4개까지."""
    import socket

    import psutil
    nets = {"lo": ("127.0.0.1", True), "vEthernet (WSL)": ("172.20.0.1", True), "Wi-Fi": ("192.168.0.7", True), "꺼짐": ("10.0.0.9", False),
            "직결": ("169.254.3.4", True), "VPN": ("10.8.0.2", True), "VM": ("192.168.56.1", True)}
    monkeypatch.setattr(psutil, "net_if_stats", lambda: {k: SimpleNamespace(isup=u) for k, (_, u) in nets.items()})
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {k: [SimpleNamespace(family=socket.AF_INET, address=a)] for k, (a, _) in nets.items()})

    class Sock:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def connect(self, a): pass
        def getsockname(self): return ("192.168.0.7", 1)
    monkeypatch.setattr(socket, "socket", Sock)
    assert R.addresses() == ["192.168.0.7", "172.20.0.1", "10.8.0.2", "192.168.56.1"]


@pytest.mark.skipif(bool(R.missing()), reason="cyclonedds 없음")
def test_publish_and_receive(link):
    a = _arm(actual=dict.fromkeys(J, 45.0))
    link.domain = 91
    link.attach({"main": a}, J, link.k3, link.urdf)
    link.set_publish(True)
    link.set_commands(True)
    assert a.fb_hz == R.RATE_HZ
    d = R._dds()
    dp = d["DomainParticipant"](91)
    r = d["DataReader"](dp, d["Topic"](dp, R.STATES, d["JointState"]), qos=d["rqos"])
    w = d["DataWriter"](dp, d["Topic"](dp, R.COMMANDS, d["JointState"]), qos=d["wqos"])
    seen, end = [], time.monotonic() + 15
    while time.monotonic() < end and not (seen and a.target):
        w.write(d["JointState"](d["Header"](d["Time"](0, 0), ""), ["shoulder_pan"], [0.1], [], []))
        seen += [m for m in r.take(N=10) if isinstance(m, d["JointState"])]
        time.sleep(0.05)
    assert list(seen[0].name) == J and seen[0].position[0] == pytest.approx(math.pi / 4)
    assert a.target["shoulder_pan"] == pytest.approx(math.degrees(0.1))
    a.health_stop = "과열"                       # 서보 감시가 멈추면 받기도 꺼집니다
    end = time.monotonic() + 3
    while link.commands and time.monotonic() < end:
        time.sleep(0.02)
    assert not link.commands
    link.detach()
    assert a.fb_hz is None and not any(t.name == "ros2" for t in threading.enumerate())
