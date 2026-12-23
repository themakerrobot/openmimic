"""ROS2 연결 — 제어 탭이 잡고 있는 팔을 ROS2 토픽으로 내보내고, 켜면 명령도 받습니다. ROS2 를 설치하지 않아도 됩니다.

ROS2 의 통신 방식(DDS)을 cyclonedds 로 직접 씁니다. 같은 팀 번호(ROS_DOMAIN_ID) · 같은 네트워크의 ROS2 에서 바로 보입니다.
    내보내기   /joint_states    sensor_msgs/JointState   관절 실측 (rad)   — RViz · ros2 topic echo
    받기       /joint_commands  sensor_msgs/JointState   name + position (rad)
관절 이름은 lerobot 이름 그대로(양팔은 left_ · right_ 를 앞에), 각도는 화면 3D(kind3d)와 같은 기준입니다.

여기는 토픽과 단위 변환만 합니다. 팔은 ArmCtl 이 움직이고, 명령은 ArmCtl.target 에만 넣으므로 슬라이더와 같은
속도 제한 · 관절 한계 · 서보 감시 · E-STOP 이 그대로 적용됩니다. 명령 받기는 제어 탭에 들어올 때마다 꺼진 채로 시작합니다.
"""
import json
import math
import os
import threading
import time
from pathlib import Path

HOME = Path(os.environ.get("OPENMIMIC_HOME") or Path(__file__).resolve().parent)
FILE = HOME / "openmimic_ros2.json"        # {"domain": 팀 번호}
RATE_HZ = 30
STATES, COMMANDS = "rt/joint_states", "rt/joint_commands"      # ROS2 토픽 /x 의 DDS 이름은 rt/x
MAX_DOMAIN = 101                           # 이보다 크면 OS 가 임시로 쓰는 포트와 겹칩니다 (ROS2 문서의 안전한 범위)
MAX_IFACES = 4                             # cyclonedds 가 한 번에 쓸 수 있는 어댑터 수

_types = None


def _dds():
    """cyclonedds 와 메시지 형식. 없으면 ImportError."""
    global _types
    if _types is None:
        from dataclasses import dataclass

        from cyclonedds.core import Policy, Qos
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.idl import IdlStruct
        from cyclonedds.idl.types import float64, int32, sequence, uint32
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from cyclonedds.util import duration

        @dataclass
        class Time(IdlStruct, typename="builtin_interfaces::msg::dds_::Time_"):
            sec: int32
            nanosec: uint32

        @dataclass
        class Header(IdlStruct, typename="std_msgs::msg::dds_::Header_"):
            stamp: Time
            frame_id: str

        @dataclass
        class JointState(IdlStruct, typename="sensor_msgs::msg::dds_::JointState_"):
            header: Header
            name: sequence[str]
            position: sequence[float64]
            velocity: sequence[float64]
            effort: sequence[float64]

        # 보내기는 reliable (RViz 기본 구독과 맞음), 받기는 best effort (어떤 발행자와도 맞음)
        wqos = Qos(Policy.Reliability.Reliable(duration(milliseconds=100)), Policy.History.KeepLast(10))
        rqos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(10))
        _types = {"DomainParticipant": DomainParticipant, "Topic": Topic, "DataWriter": DataWriter, "DataReader": DataReader,
                  "Time": Time, "Header": Header, "JointState": JointState, "wqos": wqos, "rqos": rqos}
    return _types


def addresses():
    """이 PC 의 IPv4 주소 — 인터넷으로 나가는 어댑터가 맨 앞. 켜져 있는 것만, 루프백 제외."""
    import socket

    import psutil
    up = {n for n, s in psutil.net_if_stats().items() if s.isup}
    out = [a.address for n, addrs in psutil.net_if_addrs().items() if n in up for a in addrs
           if a.family == socket.AF_INET and not a.address.startswith("127.")]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))               # UDP 라 아무것도 보내지 않습니다 — 어느 어댑터를 쓸지만 물어봄
            first = s.getsockname()[0]
    except OSError:
        first = ""
    return sorted(dict.fromkeys(out), key=lambda ip: (ip != first, ip.startswith("169.254.")))[:MAX_IFACES]


def open_domain(domain):
    """DDS 설정. cyclonedds 는 어댑터를 하나만 고르는데 Hyper-V·WSL·VPN 이 있으면 엉뚱한 것을 고를 수 있어 모두 적어 줍니다.
    CYCLONEDDS_URI 를 직접 정해 두었으면 그대로 둡니다. 반환값은 쓰는 동안 들고 있어야 합니다."""
    ips = [] if os.environ.get("CYCLONEDDS_URI") else addresses()
    if len(ips) < 2:
        return None
    from cyclonedds.domain import Domain
    nets = "".join(f'<NetworkInterface address="{ip}"/>' for ip in ips)
    try:
        return Domain(domain, f"<CycloneDDS><Domain><General><Interfaces>{nets}</Interfaces></General></Domain></CycloneDDS>")
    except Exception:       # noqa: BLE001 — 이 구성을 못 쓰면 cyclonedds 가 고르는 대로
        return None


def missing():
    """쓸 수 없으면 까닭, 쓸 수 있으면 ''."""
    try:
        _dds()
        return ""
    except Exception as e:      # noqa: BLE001 — 없음(ImportError)뿐 아니라 네이티브 라이브러리를 못 읽는 경우도
        return f"{type(e).__name__}: {e}"


def valid_domain(v):
    return type(v) is int and 0 <= v <= MAX_DOMAIN


def load_domain():
    for get in (lambda: json.loads(FILE.read_text(encoding="utf-8"))["domain"], lambda: int(os.environ["ROS_DOMAIN_ID"])):
        try:
            v = get()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if valid_domain(v):
            return v
    return 0


# ----------------------------- 단위 --------------------------------------------
def gripper_range(k3, urdf):
    """그리퍼 0~100 에 해당하는 라디안 (lo, hi) — 화면 3D 와 같은 규칙: 기종 정보에 있으면 그 값, 없으면 URDF 의 관절 한계."""
    if k3.get("gripper"):
        return float(k3["gripper"]["lo"]), float(k3["gripper"]["hi"])
    import xml.etree.ElementTree as ET
    name = k3["map"].get("gripper", "gripper")
    for j in ET.parse(urdf).getroot().iter("joint"):
        lim = j.find("limit")
        if j.get("name") == name and lim is not None:
            return float(lim.get("lower")), float(lim.get("upper"))
    raise ValueError(f"URDF 에 {name} 관절 한계가 없습니다")


def to_rad(joint, v, k3, grip):
    if joint == "gripper":
        return grip[0] + (grip[1] - grip[0]) * v / 100.0
    return v * k3["scale"] * k3["sign"].get(joint, 1)


def from_rad(joint, r, k3, grip):
    if joint == "gripper":
        return (r - grip[0]) / (grip[1] - grip[0]) * 100.0
    return r / (k3["scale"] * k3["sign"].get(joint, 1))


# ----------------------------- 연결 --------------------------------------------
class Link:
    """제어 탭 하나의 ROS2 연결. arms: {side: ArmCtl}. 스레드 하나가 보내기와 받기를 같이 합니다."""

    def __init__(self):
        self.domain = load_domain()
        self.publish = False        # 서버가 켜져 있는 동안 기억 (탭을 나갔다 와도 유지)
        self.commands = False       # 제어 탭에 들어올 때마다 꺼짐
        self.sent = self.got = 0
        self.last = None            # 마지막으로 명령을 받은 시각
        self.err = ""
        self.arms = {}
        self._stop = threading.Event()
        self._thread = None

    def attach(self, arms, joints, k3, urdf):
        """제어 탭이 팔을 잡았을 때."""
        self.arms, self.joints, self.k3, self.urdf = dict(arms), list(joints), k3, urdf
        self.commands, self.err = False, ""
        self._restart()

    def detach(self):
        self.commands = False
        self._halt()
        self.arms = {}

    def set_publish(self, on):
        self.publish = bool(on)
        self._restart()

    def set_commands(self, on):
        """받기를 켜고 끕니다. 토크를 켜고 리더 팔로우를 끄는 것은 부르는 쪽(제어 탭)이 먼저 합니다."""
        if bool(on) != self.commands:
            self.got, self.last = 0, None
            self.commands = bool(on)
            self._restart()

    def set_domain(self, v):
        if not valid_domain(v):
            raise ValueError(f"팀 번호는 0~{MAX_DOMAIN} 사이의 정수로 넣으세요")
        self.commands = False                  # 다른 팀의 명령이 갑자기 들어오지 않게
        self.domain = v
        tmp = FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"domain": v}), encoding="utf-8")
        os.replace(tmp, FILE)
        self._restart()

    def state(self):
        return {"publish": self.publish, "commands": self.commands, "domain": self.domain, "sent": self.sent, "got": self.got,
                "age": None if self.last is None else round(time.monotonic() - self.last, 1), "err": self.err}

    # --- 스레드 ---
    def _halt(self):
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)
        for a in self.arms.values():
            a.fb_hz = None

    def _restart(self):
        """켜진 것에 맞춰 스레드를 다시 만듭니다. 둘 다 꺼져 있으면 네트워크를 전혀 쓰지 않습니다."""
        running = self._thread is not None and self._thread.is_alive()
        want = bool(self.arms) and (self.publish or self.commands)
        if want and running and self._domain == self.domain:
            self._feedback()
            return
        self._halt()
        if want:
            self._stop, self._domain, self.err, self.sent = threading.Event(), self.domain, "", 0
            self._feedback()
            self._thread = threading.Thread(target=self._run, args=(self._stop, self.domain), name="ros2", daemon=True)
            self._thread.start()

    def _feedback(self):
        for a in self.arms.values():           # 내보내는 동안만 실측을 더 자주 읽습니다
            a.fb_hz = RATE_HZ if self.publish else None

    def _run(self, stop, domain):
        try:
            d = _dds()
            grip = gripper_range(self.k3, self.urdf)
            dom = open_domain(domain)              # noqa: F841 — 들고 있는 동안만 설정이 유지됩니다
            dp = d["DomainParticipant"](domain)
            w = d["DataWriter"](dp, d["Topic"](dp, STATES, d["JointState"]), qos=d["wqos"])
            r = d["DataReader"](dp, d["Topic"](dp, COMMANDS, d["JointState"]), qos=d["rqos"])
            nxt = time.monotonic()
            while not stop.is_set():
                if self.commands and any(x.health_stop for x in self.arms.values()):
                    self.commands = False          # 리더 팔로우와 같게 — 서보 이상이 풀려도 저절로 다시 움직이지 않게
                for m in r.take(N=20):
                    if self.commands and isinstance(m, d["JointState"]):       # 발행자가 사라졌다는 알림은 다른 형식으로 옵니다
                        self._command(m.name, m.position, grip)
                if self.publish and time.monotonic() >= nxt:
                    nxt = max(nxt + 1.0 / RATE_HZ, time.monotonic())
                    names, pos = self._positions(grip)
                    if names:
                        t = time.time_ns()
                        w.write(d["JointState"](d["Header"](d["Time"](t // 10**9, t % 10**9), ""), names, pos, [], []))
                        self.sent += 1
                stop.wait(0.005)
        except Exception as e:      # noqa: BLE001 — ROS2 쪽 오류로 제어 탭이 멈추면 안 됩니다
            self.commands = False
            self.err = f"{type(e).__name__}: {e}"

    def _prefix(self, side):
        return "" if len(self.arms) == 1 else f"{side}_"

    def _positions(self, grip):
        names, pos = [], []
        for side, a in self.arms.items():
            act = a.actual
            for j in self.joints:
                if j in act:
                    names.append(self._prefix(side) + j)
                    pos.append(float(to_rad(j, act[j], self.k3, grip)))
        return names, pos

    def _command(self, names, position, grip):
        """모르는 이름과 숫자가 아닌 값은 버리고, 토크가 꺼졌거나 서보 감시가 멈춘 팔에는 넣지 않습니다."""
        used = False
        for side, a in self.arms.items():
            if not a.torque or a.health_stop or a.follow:
                continue
            pre = self._prefix(side)
            for n, r in zip(names, position):
                j = n[len(pre):]
                if n.startswith(pre) and j in self.joints and math.isfinite(r):
                    lo, hi = a.limits[j]
                    a.target[j] = min(max(from_rad(j, r, self.k3, grip), lo), hi)
                    used = True
        if used:
            self.got += 1
            self.last = time.monotonic()


LINK = Link()
