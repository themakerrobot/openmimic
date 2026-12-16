#!/usr/bin/env python
"""OpenMimic 롤아웃 실행기 — lerobot-rollout 을 같은 프로세스에서 그대로 돌리면서
웹 화면용 실시간 상태(카메라·관절 실측/명령·추론 시간·제어 주기)를 파일로 내보냅니다.

  python openmimic_rollout.py --openmimic.run_dir=<RUN_DIR/jid> [--openmimic.engine=torch|ov]
                          [--ov.device=NPU --ov.precision=fp16 --ov.fps=30]
                          <lerobot-rollout 인자 그대로...>

  출력 (OpenMimic 수집 worker 와 같은 규칙, 원자적 교체):
    <run_dir>/status.json     phase · 경과 · 관절 실측(obs)/명령(act) · 추론 ms · 제어 Hz
    <run_dir>/cam_<이름>.jpg  카메라 미리보기

로봇 연결·max_relative_target·중지(SIGINT) 시 시작 자세 복귀·토크 해제는 lerobot 코드 그대로입니다.
이 파일은 관찰만 합니다 — 로봇에 보내는 명령을 바꾸지 않습니다.
서보 상태 감시(openmimic_health)가 정지 판정을 내면 중지 버튼과 같은 SIGINT 를 자기 자신에게 보냅니다.
"""
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import openmimic_platform as P

PREVIEW_FPS = 10
PREVIEW_W = 480         # 미리보기 JPEG 최대 가로(px) — 원본 해상도는 데이터셋에만


def say(*a):
    print(*a, flush=True)


def _split_key(k):
    """'left_shoulder_pan.pos' → ('left', 'shoulder_pan'), 'gripper.pos' → ('main', 'gripper')"""
    j = k[:-4] if k.endswith(".pos") else k
    for side in ("left", "right"):
        if j.startswith(side + "_"):
            return side, j[len(side) + 1:]
    return "main", j


def _joints(d):
    out = {}
    for k, v in (d or {}).items():
        if not k.endswith(".pos"):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        side, j = _split_key(k)
        out.setdefault(side, {})[j] = round(fv, 2)
    return out


class Monitor:
    """lerobot 내부 몇 곳을 감싸 최신 값을 잡아 두고, 별도 스레드가 PREVIEW_FPS 로 파일을 씁니다.
    제어 루프에는 JPEG 인코딩·파일 쓰기 비용을 얹지 않습니다."""

    def __init__(self, rd, engine="torch", device="", precision=""):
        self.rd = Path(rd)
        self.rd.mkdir(parents=True, exist_ok=True)
        self.frames = {}
        self.obs, self.act = {}, {}
        self.ticks = deque(maxlen=60)          # get_observation 시각 → 실제 제어 주기
        self.calls = deque(maxlen=300)         # (시각, get_action ms)
        self.n_calls = 0
        self.status = {"phase": "loading", "t0": time.time(), "run_t0": None, "engine": engine,
                       "device": device, "precision": precision, "err": ""}
        self.extra = None                      # OVEngine 같은 곳에서 추가 통계 (callable)
        self.guard = None                      # openmimic_health.HealthGuard — 연결 뒤 생성
        self.robot = None                      # 연결한 팔 — 시작 도중 실패하면 토크를 풀려고 잡아 둡니다
        self.shutdown_event = None             # lerobot 의 종료 이벤트 (build_rollout_context 에서 받음)
        self.on = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # --- lerobot 감싸기 ---
    def wrap_robot(self, robot):
        mon = self
        g, s, c = robot.get_observation, robot.send_action, robot.connect

        def get_observation(*a, **k):
            o = g(*a, **k)
            if mon.guard is not None:          # 제어 루프와 같은 스레드 — 반이중 버스에서 안전
                why = mon.guard.poll()
                if why:
                    say(f"[openmimic] 서보 상태 이상으로 멈춥니다: {why}")
                    mon.set(health_stop=why)
                    # 작업 탭 '중지' 와 같은 정리 경로(시작 자세 복귀·토크 해제)지만 신호는 쓰지 않습니다 —
                    # lerobot 은 두 번째 신호에서 sys.exit 하므로, 여기서 신호를 쓰면 사람이 누른 '중지' 가
                    # 시작 자세 복귀 도중의 강제 종료가 돼 토크가 남을 수 있습니다. 종료 이벤트만 켭니다.
                    if mon.shutdown_event is not None:
                        mon.shutdown_event.set()
                    else:
                        P.interrupt_self()
            mon.ticks.append(time.monotonic())
            for key, v in o.items():
                if getattr(v, "ndim", 0) == 3:
                    mon.frames[key] = v
            mon.obs = o
            return o

        def send_action(action, *a, **k):
            mon.act = dict(action)
            return s(action, *a, **k)

        def connect(*a, **k):
            mon.set(phase="connecting")
            mon.robot = robot
            for arm in ([robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]):
                _prepare_bus(arm)
                _goal_before_torque(arm.bus)
            r = c(*a, **k)
            try:
                import openmimic_health
                buses = ([("left", robot.left_arm.bus), ("right", robot.right_arm.bus)]
                         if hasattr(robot, "left_arm") else [("", robot.bus)])
                guard = openmimic_health.HealthGuard(buses)
                guard.start()
                mon.guard = guard
            except Exception as e:      # noqa: BLE001 — 감시를 못 켜도 실행은 계속 (화면에 표시)
                say(f"[openmimic] 서보 상태 감시를 켜지 못했습니다: {e}")
                mon.set(health_err=str(e)[:200])
            mon.set(phase="running", run_t0=time.time())
            return r

        robot.get_observation, robot.send_action, robot.connect = get_observation, send_action, connect
        return robot

    def install(self):
        import lerobot.rollout as lr_pkg
        import lerobot.rollout.context as ctx
        orig_make = ctx.make_robot_from_config
        ctx.make_robot_from_config = lambda cfg: self.wrap_robot(orig_make(cfg))

        # lerobot_rollout 이 'from lerobot.rollout import build_rollout_context' 로 가져가기 전에 감쌉니다 (main 에서 그 뒤에 import).
        # 종료 이벤트를 받아 두고, 팔을 연결한 뒤 준비 단계(관측 확인·엔진 생성 등)에서 실패하면 토크를 풀고 끝냅니다 —
        # 그 단계는 lerobot 의 try/finally(teardown) 밖이라 그냥 두면 팔이 힘이 들어간 채 남습니다.
        orig_build = lr_pkg.build_rollout_context
        mon_ = self

        def build_rollout_context(cfg, shutdown_event, *a, **k):
            mon_.shutdown_event = shutdown_event
            try:
                return orig_build(cfg, shutdown_event, *a, **k)
            except BaseException:
                _release(mon_.robot)
                raise

        lr_pkg.build_rollout_context = build_rollout_context

        from lerobot.rollout.inference.sync import SyncInferenceEngine
        orig_get = SyncInferenceEngine.get_action
        mon = self

        def get_action(eng, obs_frame):
            t = time.perf_counter()
            r = orig_get(eng, obs_frame)
            mon.calls.append((time.monotonic(), (time.perf_counter() - t) * 1000))
            mon.n_calls += 1
            return r

        SyncInferenceEngine.get_action = get_action

        # 종료 단계 표시 — 각 전략의 teardown 이 공통으로 부르는 _teardown_hardware 를 감쌉니다
        from lerobot.rollout.strategies.core import RolloutStrategy
        td = RolloutStrategy._teardown_hardware

        def _teardown_hardware(strategy, hw, *a, **k):
            mon.set(phase="returning")
            try:
                return td(strategy, hw, *a, **k)
            finally:
                # 시작 자세 복귀 도중 두 번째 '중지'(SystemExit) 등으로 lerobot 이 disconnect 를 건너뛰어도 토크는 풉니다
                _release(getattr(hw.robot_wrapper, "inner", None))

        RolloutStrategy._teardown_hardware = _teardown_hardware

    # --- 상태 ---
    def set(self, **kw):
        self.status.update(kw)

    def snapshot(self):
        st = dict(self.status)
        now = time.monotonic()
        st["elapsed"] = round(time.time() - st["run_t0"], 1) if st.get("run_t0") else 0.0
        tk = list(self.ticks)
        st["hz"] = round((len(tk) - 1) / (tk[-1] - tk[0]), 1) if len(tk) > 5 and tk[-1] > tk[0] else None
        recent = [ms for t, ms in self.calls if now - t < 5.0]
        if recent:
            srt = sorted(recent)
            st["tick_ms"] = round(srt[len(srt) // 2], 1)                  # 보통 틱 (큐에서 꺼내기)
            st["chunk_ms"] = round(srt[-1], 1)                            # 최근 5초 최대 ≈ 청크 계산
            st["p95_ms"] = round(srt[min(len(srt) - 1, int(len(srt) * 0.95))], 1)
        st["n_calls"] = self.n_calls
        st["obs"] = _joints(self.obs)
        st["act"] = _joints(self.act)
        st["cams"] = sorted(self.frames)
        if self.guard is not None:
            st["health"] = self.guard.state()
        if self.extra:
            try:
                st.update(self.extra())
            except Exception:      # noqa: BLE001 — 표시용 통계 실패는 무시
                pass
        return st

    def write(self):
        tmp = self.rd / "status.json.tmp"
        tmp.write_text(json.dumps(self.snapshot()))
        P.replace_file(tmp, self.rd / "status.json")

    def _loop(self):
        try:
            import cv2
        except ImportError:
            cv2 = None
        sent = {}
        while self.on:
            t0 = time.monotonic()
            try:
                self.write()
                if cv2 is not None:
                    for k, frame in list(self.frames.items()):
                        if sent.get(k) is frame:        # 새 프레임이 없으면(저장 중 등) 다시 인코딩하지 않습니다
                            continue
                        sent[k] = frame
                        h, w = frame.shape[:2]
                        if w > PREVIEW_W:               # 미리보기는 작게 — 인코딩·디스크 쓰기 부담을 줄입니다
                            frame = cv2.resize(frame, (PREVIEW_W, max(1, h * PREVIEW_W // w)),
                                               interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_JPEG_QUALITY, 60])
                        if ok:
                            tmp = self.rd / f"cam_{k}.jpg.tmp"
                            tmp.write_bytes(buf.tobytes())
                            P.replace_file(tmp, self.rd / f"cam_{k}.jpg")
            except Exception:      # noqa: BLE001 — 미리보기 실패가 롤아웃을 멈추면 안 됩니다
                pass
            time.sleep(max(0.0, 1.0 / PREVIEW_FPS - (time.monotonic() - t0)))

    def stop(self, phase="done", err=""):
        self.set(phase=phase, err=err)
        self.on = False
        self.thread.join(timeout=2)
        try:
            self.write()
        except OSError:
            pass


def _pop_opts(argv, prefix):
    opts, rest = {}, []
    for a in argv:
        if a.startswith(prefix):
            k, _, v = a[len(prefix):].partition("=")
            opts[k] = v
        else:
            rest.append(a)
    return opts, rest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    P.forward_break_to_sigint()         # Windows 작업 탭 '중지'(CTRL_BREAK) = SIGINT 와 같은 정리 경로
    lw, rest = _pop_opts(argv, "--openmimic.")
    ov_opts, rest = _pop_opts(rest, "--ov.")
    engine = (lw.get("engine") or ("ov" if ov_opts else "torch")).lower()
    run_dir = lw.get("run_dir")
    mon = ov_eng = None
    if run_dir:
        mon = Monitor(run_dir, engine=engine, device=(ov_opts.get("device") or "").upper(),
                      precision=ov_opts.get("precision") or "")
    try:
        if engine == "ov":
            import openmimic_ov
            ov_eng, rest = openmimic_ov.prepare_rollout(ov_opts, rest)
            if mon:
                mon.set(device=ov_eng.device)
                mon.extra = lambda: {"ov_last_ms": round(ov_eng.ts[-1], 1) if ov_eng.ts else None,
                                     "ov_n": ov_eng.n, "ov_over": ov_eng.over}
        elif engine != "torch":
            raise SystemExit(f"--openmimic.engine 은 torch | ov: {engine}")
        rest = _skip_backbone_download(rest)
        _answer_calibration_prompt()
        if mon:
            mon.install()
        sys.argv = ["lerobot-rollout"] + rest
        from lerobot.scripts.lerobot_rollout import main as lr_main
        lr_main()
    except BaseException as e:
        _ov_summary(ov_eng)
        if mon:
            # SystemExit(0) / KeyboardInterrupt 는 정상 종료로 봅니다
            normal = isinstance(e, KeyboardInterrupt) or (isinstance(e, SystemExit) and not e.code)
            mon.stop("done" if normal else "error", "" if normal else f"{type(e).__name__}: {e}"[:300])
        raise
    _ov_summary(ov_eng)
    if mon:
        mon.stop("done")
    return 0


def _prepare_bus(arm):
    """lerobot connect() 앞에 OpenMimic 제어·수집과 같은 순서를 한 번 거칩니다 (DEVELOPMENT.md '연결·토크 순서').
    lerobot 은 configure() 끝에서 토크를 켜는데, 그때 RAM 에 남은 예전 Goal_Position 으로 팔이 튑니다
    (max_relative_target 은 send_action 에만 걸려 이 움직임을 막지 못합니다). 또 보드 캘리브레이션이 파일과 다르면
    OMX 는 공장값으로 다시 캘리브레이션해 파일을 덮어씁니다. 그래서 토크를 끈 채 파일 캘리브레이션을 쓰고
    Goal_Position=현재 위치로 맞춘 뒤 포트를 닫습니다 — 이어지는 lerobot connect 는 캘리브레이션이 맞아 그대로 지나갑니다."""
    bus = arm.bus
    try:
        bus.connect()
        bus.disable_torque(num_retry=3)
        if arm.calibration and not bus.is_calibrated:
            bus.write_calibration(arm.calibration)
            say(f"[openmimic] {getattr(arm, 'id', '') or '팔'}: 캘리브레이션 파일 값을 모터에 썼습니다")
        pos = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", pos, normalize=False)
    except Exception as e:
        raise RuntimeError(f"팔 연결 준비 실패 ({getattr(arm, 'id', '') or bus.port}): {e}") from e
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def _goal_before_torque(bus):
    """토크를 켜기 바로 전에 Goal_Position = Present_Position 을 다시 씁니다 (이 버스의 enable_torque 를 감쌈).
    _prepare_bus 에서 맞춘 뒤 lerobot connect 가 카메라를 열고(워밍업 1 초 이상) configure 를 하는 동안 토크가 꺼져 있어
    팔이 처지면, 토크가 켜지는 순간 처지기 전 자세로 돌아갑니다. configure 의 모드·게인 쓰기(OMX Operating_Mode 포함)가
    끝난 뒤인 이 자리에서 다시 맞추면 그 틈이 수 ms 로 줄어듭니다. 맞추지 못하면 토크를 켜지 않고 예외를 냅니다."""
    orig = bus.enable_torque

    def enable_torque(motors=None, num_retry=0):
        names = [motors] if isinstance(motors, str) else motors
        pos = bus.sync_read("Present_Position", names, normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", pos, normalize=False, num_retry=3)
        return orig(motors, num_retry=num_retry)

    bus.enable_torque = enable_torque


def _release(robot):
    """열려 있는 모터 버스마다 토크 해제 + 포트 닫기, 카메라 닫기. 실패해도 예외를 내지 않습니다.
    robot.disconnect() 에 맡기지 않습니다 — 양팔은 is_connected 가 '두 팔 모두 연결' 이라, 한쪽 연결이 실패하면
    이미 configure(토크 ON)까지 끝난 다른 팔을 그냥 두고, lerobot 의 disconnect 는 그 상태에서 예외를 냅니다.
    한팔도 카메라 하나가 안 열리면 is_connected 가 False 라 버스가 열린 채 남습니다."""
    if robot is None:
        return
    arms = [robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]
    ok = True
    for arm in arms:
        bus = getattr(arm, "bus", None)
        try:
            if bus is not None and bus.is_connected:
                bus.disconnect(getattr(arm.config, "disable_torque_on_disconnect", True))
                say(f"[openmimic] {getattr(arm, 'id', '') or '팔'} 토크를 풀고 연결을 닫았습니다")
        except Exception as e:      # noqa: BLE001
            ok = False
            say(f"[openmimic] 팔 연결 해제 실패 — 전원을 내려 토크를 푸세요: {e}")
        for cam in (getattr(arm, "cameras", None) or {}).values():
            try:
                if cam.is_connected:
                    cam.disconnect()
            except Exception:      # noqa: BLE001
                pass
    if not ok:
        say("[openmimic] 일부 팔의 토크를 풀지 못했습니다")


def _answer_calibration_prompt():
    """lerobot 은 모터 값이 캘리브레이션 파일과 다르면 input() 으로 묻습니다. 웹 작업은 stdin 이 없어 EOFError 로 죽습니다.
    'ENTER = 파일을 모터에 쓰기' 만 자동으로 답합니다 — OpenMimic 제어 탭의 연결(토크 OFF → 파일 캘리브레이션 쓰기)과
    같은 동작입니다. 처음부터 하는 캘리브레이션(팔을 움직여야 함)이 필요하면 멈추고 캘리브레이션 탭으로 안내합니다."""
    import builtins

    def _input(prompt=""):
        say(prompt)
        if "use provided calibration file" in str(prompt):
            say("[openmimic] 모터 값이 캘리브레이션 파일과 달라 파일 값을 모터에 씁니다 (제어 탭 연결과 같은 동작)")
            return ""
        raise EOFError("캘리브레이션 파일이 없습니다 — 캘리브레이션 탭에서 먼저 캘리브레이션하세요")

    builtins.input = _input


def _skip_backbone_download(rest):
    """ACT·Diffusion 은 모델을 만들 때 torchvision 이 ImageNet ResNet 가중치를 내려받습니다. 곧바로 체크포인트
    가중치로 덮어써지므로 쓸모가 없고, 인터넷이 없는 기기에서는 이 다운로드에서 죽습니다.
    (BatchNorm/GroupNorm 구조는 별도 설정(use_group_norm)이 정하므로 구조는 그대로입니다)"""
    pol = next((a.split("=", 1)[1] for a in rest if a.startswith("--policy.path=")), "")
    if not pol or any(a.startswith("--policy.pretrained_backbone_weights=") for a in rest):
        return rest
    try:
        cfg = json.loads((Path(pol) / "config.json").read_text())
    except (OSError, ValueError):
        return rest
    if cfg.get("pretrained_backbone_weights"):
        return rest + ["--policy.pretrained_backbone_weights=null"]
    return rest


def _ov_summary(eng):
    if eng is None or not eng.ts:
        return
    ts = sorted(eng.ts)
    say(f"[ov] 종료: 추론 {eng.n}회, 평균 {sum(ts) / len(ts):.1f} ms, "
        f"p95 {ts[min(len(ts) - 1, int(len(ts) * 0.95))]:.1f} ms, 예산 초과 {eng.over}회 @ {eng.device}")


if __name__ == "__main__":
    sys.exit(main())
