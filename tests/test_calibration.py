"""캘리브레이션 저장 — 첫 저장이 통신 오류로 실패해도 다시 누르면 같은 값을 씁니다 (그 사이 팔이 움직여도)."""
import threading
import time
import types


def test_save_retry_reuses_frozen_values(main_mod):
    J = main_mod.CTL_JOINTS
    written = []

    class Bus:
        motors = {m: types.SimpleNamespace(id=i + 1) for i, m in enumerate(J)}
        fail = True

        def write_calibration(self, c):
            written.append({m: v.homing_offset for m, v in c.items()})
            if Bus.fail:
                Bus.fail = False
                raise RuntimeError("gripper no status")

        def sync_read(self, *a, **k):
            return {m: 2047 for m in J}

        def write(self, *a, **k):
            pass

    class Dev:
        bus = Bus()
        calibration = None
        calibration_fpath = "/nonexistent/x.json"

        def _save_calibration(self):
            pass

    cs = main_mod.CalibSession()
    cs.device = Dev()
    cs.stage = "ranging"
    cs.pos = {m: 2847 for m in J}
    cs.lo = {m: 2600 for m in J}
    cs.hi = {m: 3100 for m in J}
    cs._close = lambda: None
    try:
        cs.finish()
        raise AssertionError("첫 저장은 실패해야 합니다")
    except RuntimeError as e:
        assert "다시" in str(e)
    cs.pos = {m: 2047 for m in J}                         # 저장 실패 뒤 팔이 움직임
    for m in J:
        cs.lo[m] -= 800
        cs.hi[m] -= 800
    cs.finish()
    assert written[0] == written[1]
    assert cs.stage == "done" and cs.committed


class SweepBus:
    """sync_read 할 때마다 values 의 다음 값을 돌려줍니다 (마지막 값은 계속)."""

    def __init__(self, values):
        self.values, self.i = values, 0

    def sync_read(self, *a, **k):
        v = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return {"wrist_flex": v}


def _run_loop(main_mod, values, pending):
    cs = main_mod.CalibSession()
    cs.device = types.SimpleNamespace(bus=SweepBus(values))
    start = values[0]
    cs.pos = {"wrist_flex": start}
    cs.prev_raw, cs.unw, cs.lo, cs.hi = dict(cs.pos), dict(cs.pos), dict(cs.pos), dict(cs.pos)
    cs.stage, cs.pending, cs.on = "ranging", pending, True
    t = threading.Thread(target=cs._loop, daemon=True)
    t.start()
    deadline = time.time() + 5
    while cs.device.bus.i < len(values) + 1 and time.time() < deadline:
        time.sleep(0.01)
    cs.on = False
    t.join(timeout=5)
    return cs


def test_range_unwraps_across_encoder_wrap(main_mod):
    cs = _run_loop(main_mod, [4000, 4090, 10, 100], pending=None)    # 4095 → 0 을 넘어감
    assert cs.lo["wrist_flex"] == 4000
    assert cs.hi["wrist_flex"] == 4096 + 100                          # 펼친 값 (한 바퀴 더한 위치)


def test_saved_range_stays_on_screen(main_mod):
    """min 이 음수여도 저장값은 0~4095 안이고, 저장한 뒤에도 '저장될 범위' 칸에 그 값이 보입니다."""
    cs = main_mod.CalibSession()
    cs.stage = "ranging"
    cs.lo, cs.hi = {"elbow_flex": -1569}, {"elbow_flex": 651}
    off, lo, hi = cs._calib_values("elbow_flex")
    assert (off, lo, hi) == (1590, 937, 3157)
    cs.stage, cs.pending = "done", {"elbow_flex": types.SimpleNamespace(range_min=lo, range_max=hi)}
    row = {r["name"]: r for r in cs.state()["rows"]}["elbow_flex"]
    assert (row["min"], row["max"], row["out_min"], row["out_max"]) == (-1569, 651, 937, 3157)


def test_range_is_frozen_after_values_are_pending(main_mod):
    cs = _run_loop(main_mod, [2000, 2500, 1500], pending={"wrist_flex": "frozen"})
    assert cs.lo["wrist_flex"] == 2000 and cs.hi["wrist_flex"] == 2000
