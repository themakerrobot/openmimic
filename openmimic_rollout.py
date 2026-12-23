#!/usr/bin/env python
"""OpenMimic 롤아웃 실행기 — lerobot-rollout 을 같은 프로세스에서 그대로 돌리면서
웹 화면용 실시간 상태(카메라·관절 실측/명령·추론 시간·제어 주기)를 파일로 내보냅니다.

  python openmimic_rollout.py --openmimic.run_dir=<RUN_DIR/jid> [--openmimic.engine=torch|ov]
                          [--ov.device=NPU --ov.precision=fp16 --ov.fps=30]
                          <lerobot-rollout 인자 그대로...>

  python openmimic_rollout.py --openmimic.run_dir=<RUN_DIR/jid> --openmimic.mode=replay [--openmimic.speed=0.5]
                          --robot.* --dataset.repo_id=local/<이름> --dataset.root=<폴더> --dataset.episode=<번호>
    데이터셋 에피소드의 action 을 팔로워로 다시 보냅니다 (replay_main). 연결 순서·서보 감시·토크 해제는 롤아웃과 같고,
    시작 전에 첫 프레임 자세로, 끝난 뒤 시작 자세로 천천히 옮깁니다. <run_dir>/cmd 에 estop 을 쓰면 곧바로 토크를 풉니다.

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

import openmimic_motors as M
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
        self.lock = threading.RLock()          # 팔 통신은 이 잠금 안에서만 — E-STOP 스레드가 토크를 풀 때 패킷이 섞이지 않게
        self.estopped = self.estop_done = False
        self.shutdown_event = None             # lerobot 의 종료 이벤트 (build_rollout_context 에서 받음)
        self.on = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # --- lerobot 감싸기 ---
    def wrap_robot(self, robot):
        mon = self
        g, s, c = robot.get_observation, robot.send_action, robot.connect

        def locked(fn):
            """팔 통신을 잠금 안에서. E-STOP 뒤에는 부르지 않고 _Estop — lerobot 루프가 여기서 끝납니다."""
            def call(*a, **k):
                with mon.lock:
                    if mon.estopped:
                        raise _Estop()
                    return fn(*a, **k)
            return call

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
            for arm in ([robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]):
                M.retry_reads(arm.bus)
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

        robot.get_observation, robot.send_action, robot.connect = locked(get_observation), locked(send_action), locked(connect)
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
            if mon.estopped:                # 복귀·lerobot disconnect 가 토크를 푸는 통신과 겹치지 않게 엔진만 멈춥니다
                mon.estop()
                if strategy._engine is not None:
                    strategy._engine.stop()
                return None
            mon.set(phase="returning")
            try:
                return td(strategy, hw, *a, **k)
            finally:
                # 시작 자세 복귀 도중 두 번째 '중지'(SystemExit) 등으로 lerobot 이 disconnect 를 건너뛰어도 토크는 풉니다
                _release(getattr(hw.robot_wrapper, "inner", None))

        RolloutStrategy._teardown_hardware = _teardown_hardware

    def estop(self):
        """복귀 없이 토크 해제 (한 번만). 감시 스레드와 끝나는 쪽(main)이 모두 부릅니다 —
        main 이 먼저 끝나 프로세스가 사라지면 감시 스레드가 풀던 중에 끊겨 토크가 남기 때문입니다."""
        with self.lock:
            if self.estop_done:
                return
            self.estop_done = True
            say("[openmimic] E-STOP — 복귀 없이 토크를 풉니다")
            failed = _release(self.robot)
            self.set(estop=True, estop_err="토크를 풀지 못했습니다 — 팔을 받치고 전원을 내리세요" if failed else "")

    def watch_estop(self):
        """<run_dir>/cmd 의 estop 을 따로 봅니다 — 추론 계산(수 초까지)이나 저장으로 제어 루프가 멈춰 있어도 바로 토크를 풀려고."""
        def loop():
            while self.on:
                if _cmd_estop(self.rd):
                    self.estopped = True
                    if self.shutdown_event is not None:
                        self.shutdown_event.set()
                    self.estop()
                    return
                time.sleep(0.03)
        threading.Thread(target=loop, daemon=True).start()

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
    if any("virtual://" in a for a in argv):        # 가상 팔의 포트·카메라일 때만 (실제 팔에서는 아무것도 바꾸지 않음)
        import openmimic_virtual_cam
        import openmimic_virtual_serial
        openmimic_virtual_serial.install()
        openmimic_virtual_cam.install()
    P.forward_break_to_sigint()         # Windows 작업 탭 '중지'(CTRL_BREAK) = SIGINT 와 같은 정리 경로
    lw, rest = _pop_opts(argv, "--openmimic.")
    if lw.get("mode") == "replay":
        return replay_main(rest, lw)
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
            mon.watch_estop()
        sys.argv = ["lerobot-rollout"] + rest
        from lerobot.scripts.lerobot_rollout import main as lr_main
        lr_main()
    except BaseException as e:
        _ov_summary(ov_eng)
        if mon:
            # SystemExit(0) / KeyboardInterrupt 는 정상 종료로 봅니다
            if mon.estopped:                # 여기의 예외는 루프를 끊으려고 낸 것
                mon.estop()
                mon.stop("done", "E-STOP")
                return 0
            normal = isinstance(e, KeyboardInterrupt) or (isinstance(e, SystemExit) and not e.code)
            mon.stop("done" if normal else "error", "" if normal else f"{type(e).__name__}: {e}"[:300])
        raise
    _ov_summary(ov_eng)
    if mon:
        if mon.estopped:
            mon.estop()
        mon.stop("done", "E-STOP" if mon.estopped else "")
    return 0


# ----------------------------- 에피소드 재생 (replay) ------------------------------
# lerobot-replay 와 같은 일(데이터셋 action → send_action, 데이터셋 fps)을 하되 OpenMimic 안전 장치를 겁니다:
#   연결 순서(_prepare_bus · _goal_before_torque) · 서보 상태 감시 · max_relative_target(설정값 그대로) ·
#   첫 프레임까지 천천히 이동(lerobot 은 바로 첫 action 을 보내 팔이 한 번에 튐) · 끝나거나 '중지' 면 시작 자세로 천천히 복귀 ·
#   E-STOP(cmd 파일)·서보 이상이면 복귀 없이 곧바로 토크 해제.
MOVE_UNITS_PER_S = 40.0      # 천천히 이동 속도 (관절 단위/초 — SO 는 도, 그리퍼는 0~100)
MOVE_MIN_S, MOVE_MAX_S = 1.5, 6.0


class _Estop(Exception):
    pass


def _cmd_estop(rd):
    try:
        return "estop" in (Path(rd) / "cmd").read_text()
    except OSError:
        return False


def _pos(obs, keys):
    return {k: float(obs[k]) for k in keys if k in obs}


def _move_to(robot, target, mon, phase, ev, rd, fps=30):
    """지금 자세 → target 까지 직선 보간으로 천천히 보냅니다. ev(서보 이상)·E-STOP 이면 _Estop."""
    cur = _pos(robot.get_observation(), target)
    if not cur:
        return
    d = max(abs(target[k] - cur[k]) for k in cur)
    n = max(1, int(min(MOVE_MAX_S, max(MOVE_MIN_S, d / MOVE_UNITS_PER_S)) * fps))
    mon.set(phase=phase)
    for i in range(1, n + 1):
        t0 = time.perf_counter()
        if ev.is_set() or _cmd_estop(rd):
            raise _Estop()
        a = i / n
        robot.send_action({k: cur[k] + (target[k] - cur[k]) * a for k in cur})
        robot.get_observation()
        time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))


def replay_main(rest, lw):
    rd = lw.get("run_dir")
    if not rd:
        raise SystemExit("--openmimic.run_dir 가 필요합니다")
    try:
        speed = min(1.0, max(0.1, float(lw.get("speed") or 1.0)))
    except ValueError:
        raise SystemExit("--openmimic.speed 는 0.1~1.0") from None
    mon = Monitor(rd, engine="replay")
    ev = threading.Event()
    mon.shutdown_event = ev                 # 서보 이상 → 이 이벤트 (신호를 쓰지 않음 — '중지' 와 겹치지 않게)
    robot = None
    end = ("error", "중단됨")
    try:
        _answer_calibration_prompt()
        from lerobot.configs import parser
        from lerobot.datasets import LeRobotDataset
        from lerobot.robots import make_robot_from_config
        from lerobot.scripts.lerobot_replay import ReplayConfig
        from lerobot.utils.constants import ACTION
        from lerobot.utils.import_utils import register_third_party_plugins
        register_third_party_plugins()
        got = {}

        @parser.wrap()
        def _parse(cfg: ReplayConfig):
            got["cfg"] = cfg

        sys.argv = ["openmimic-replay"] + rest
        _parse()
        cfg = got["cfg"]
        ds = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, episodes=[cfg.dataset.episode])
        names = list(ds.features[ACTION]["names"])
        actions = ds.select_columns(ACTION)
        total, fps = ds.num_frames, ds.fps
        mon.set(ep=cfg.dataset.episode, total=total, frame=0, speed=speed, ds_fps=fps)
        robot = mon.wrap_robot(make_robot_from_config(cfg.robot))
        robot.connect()
        if not set(names) <= set(robot.action_features):
            raise RuntimeError(f"데이터셋 관절 {names} 이 지금 팔({sorted(robot.action_features)})과 다릅니다")
        start = _pos(robot.get_observation(), names)
        stopped = False
        try:
            first = actions[0][ACTION]
            _move_to(robot, {n: float(first[i]) for i, n in enumerate(names)}, mon, "approach", ev, rd)
            mon.set(phase="running", run_t0=time.time())
            period = 1.0 / (fps * speed)
            for idx in range(total):
                t0 = time.perf_counter()
                if ev.is_set() or _cmd_estop(rd):
                    raise _Estop()
                a = actions[idx][ACTION]
                robot.get_observation()
                robot.send_action({n: float(a[i]) for i, n in enumerate(names)})
                mon.set(frame=idx + 1)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        except KeyboardInterrupt:
            stopped = True                  # '중지' — 시작 자세로 돌아간 뒤 풉니다
        try:
            _move_to(robot, start, mon, "returning", ev, rd)
        except KeyboardInterrupt:
            say("[openmimic] 복귀 중 다시 중지 — 곧바로 토크를 풉니다")
        end = ("done", "중지됨" if stopped else "")
    except _Estop:
        why = mon.status.get("health_stop")
        say(f"[openmimic] {'서보 상태 이상' if why else 'E-STOP'} — 복귀 없이 토크를 풉니다" + (f": {why}" if why else ""))
        end = ("error", f"서보 상태 이상: {why}") if why else ("done", "E-STOP")
    except BaseException as e:
        normal = isinstance(e, KeyboardInterrupt) or (isinstance(e, SystemExit) and not e.code)
        end = ("done", "") if normal else ("error", f"{type(e).__name__}: {e}"[:300])
        if not normal:
            raise
    finally:
        mon.set(phase="releasing")
        _release(robot if robot is not None else mon.robot)
        mon.stop(*end)          # 토크를 푼 뒤에 '끝' 으로 — 화면이 끝을 보면 팔은 이미 힘이 빠진 상태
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
    """열려 있는 모터 버스마다 토크 해제 + 포트 닫기, 카메라 닫기. 실패해도 예외를 내지 않습니다. 반환: 풀지 못한 팔이 있는지.
    robot.disconnect() 에 맡기지 않습니다 — 양팔은 is_connected 가 '두 팔 모두 연결' 이라, 한쪽 연결이 실패하면
    이미 configure(토크 ON)까지 끝난 다른 팔을 그냥 두고, lerobot 의 disconnect 는 그 상태에서 예외를 냅니다.
    한팔도 카메라 하나가 안 열리면 is_connected 가 False 라 버스가 열린 채 남습니다."""
    if robot is None:
        return False
    arms = [robot.left_arm, robot.right_arm] if hasattr(robot, "left_arm") else [robot]
    ok = True
    for arm in arms:
        bus = getattr(arm, "bus", None)
        try:
            if bus is not None and bus.is_connected:
                # bus.disconnect 는 과부하 비트가 선 모터 하나에서 예외를 내고 멈춰, 뒤쪽 모터에 토크가 남습니다
                failed = M.torque_off_all(bus) if getattr(arm.config, "disable_torque_on_disconnect", True) else []
                M.close_port(bus)
                if failed:
                    raise RuntimeError("응답 없는 모터 " + ", ".join(failed))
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
    return not ok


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
