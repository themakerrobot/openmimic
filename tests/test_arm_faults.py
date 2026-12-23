"""제어 탭 — 통신이 끊기거나 토크가 풀렸을 때 어느 팔·어느 모터인지, 왜인지 맞게 알려 주는지.
실제 lerobot 클래스와 팔 루프를 가상 보드(진짜 Feetech 패킷)에 이어 돌립니다."""
import json
import threading
import time

import pytest

import openmimic_routes_control as C


@pytest.fixture
def rig(main_mod, monkeypatch, tmp_path):
    """팔로우 중인 (팔, 팔로워 보드, 리더 보드)."""
    import openmimic_virtual_serial as VS
    import tools_virtualarm as T
    om = main_mod
    sims = {r: T.SimArm("so101", "main", r) for r in ("follower", "leader")}
    server = VS.PortServer({s.name: s.serve for s in sims.values()})
    monkeypatch.setattr(VS, "state", lambda: {"endpoint": server.endpoint()})
    monkeypatch.setattr(om, "kind", lambda cfg=None: om.ROBOT_KINDS["so101"])
    ids, files = {n: i for i, n in enumerate(om.CTL_JOINTS, 1)}, []
    for r in sims:
        f = om.calib_file(r, f"fault_{r}")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({n: {"id": i, "drive_mode": 0, "homing_offset": 0, "range_min": 1000, "range_max": 3000}
                                 for n, i in ids.items()}))
        files.append(f)
    cfg = {"side": "main", **{f"{r}_{k}": v for r, s in sims.items() for k, v in (("port", s.port), ("id", f"fault_{r}"))}}
    VS.install()
    a, ldr = om.ArmCtl(cfg), om.LeaderCtl(cfg)
    monkeypatch.setattr(om, "ARMS", {"main": a})
    monkeypatch.setattr(om, "LEADERS", {"main": ldr})
    try:
        a.connect()
        ldr.connect()
        a.set_torque(True)
        a.follow = True
        a.start_loop(ldr)
        time.sleep(0.3)
        assert not a.err and not a.fault
        yield a, sims["follower"].board.servos, sims["leader"].board.servos
    finally:
        a.disconnect()
        ldr.disconnect()
        VS.uninstall()
        server.close()
        for f in files:
            f.unlink()


def wait(cond, secs=5.0):
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def lose_torque(servos, status=0):
    """어깨·팔꿈치의 토크가 풀리고 팔이 처짐. status = 보호 비트 (전원이 끊겼다 켜진 서보는 0)."""
    for i in (2, 3):
        servos[i].mem[40], servos[i].mem[65] = 0, status
        servos[i].actual -= 300
        servos[i].sync_present()


def test_silent_motor_is_named(rig):
    a, fol, _ = rig
    gone = {i: fol.pop(i) for i in (3, 4)}
    assert wait(lambda: a.err)
    assert "팔로워 통신 끊김" in a.err and "elbow_flex(3), wrist_flex(4)." in a.err and "shoulder_lift" not in a.err.split("(Failed")[0]
    fol.update(gone)
    assert wait(lambda: not a.err)
    assert "elbow_flex(3)" in C._arms_state()["main"]["fault"]          # 다시 이어져도 기록은 남음


def test_dead_leader_is_not_blamed_on_the_follower(rig):
    a, _, lead = rig
    lead.clear()
    assert wait(lambda: a.err)
    assert "리더 통신 끊김 — 모든 모터가 응답하지 않습니다" in a.err and "팔로워" not in a.err


def test_torque_off_is_quick_while_looking_for_the_motor(main_mod, rig, monkeypatch):
    a, fol, _ = rig
    looking, real = threading.Event(), main_mod.M.responds

    def responds(bus, motor):
        looking.set()
        return real(bus, motor)
    monkeypatch.setattr(main_mod.M, "responds", responds)
    fol.pop(1)
    assert looking.wait(5)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="shoulder_pan"):             # 없는 모터는 실패로 알리되
        a.set_torque(False)
    assert time.monotonic() - t0 < 1.0
    assert all(s.mem[40] == 0 for s in fol.values())                    # 나머지는 모두 풀림


@pytest.mark.parametrize("status,expect", [(0, "전원이 순간적으로 끊겨"), (32, "보호로 토크를 뺐습니다 (과부하 보호)")])
def test_lost_torque_cause(rig, status, expect):
    a, fol, _ = rig
    lose_torque(fol, status)
    assert wait(lambda: "shoulder_lift" in C._arms_state()["main"]["diag"]
                and C._arms_state()["main"]["diag"]["shoulder_lift"]["torque_enable"] == 0)
    d = C._arms_state()["main"]["diag"]["shoulder_lift"]
    assert expect in d["why"] and d["volt"] == d["volt_min"] == 12.0


def test_lowest_voltage_is_kept(rig):
    a, fol, _ = rig
    fol[2].mem[62] = 95
    assert wait(lambda: a.guard.volt_min.get("shoulder_lift") == 9.5)
    fol[2].mem[62] = 120
    assert wait(lambda: a.guard.volt.get("shoulder_lift") == 12.0)
    assert a.guard.volt_min["shoulder_lift"] == 9.5
