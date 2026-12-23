"""가상 팔 시리얼 포트 (virtual://<이름>) — Linux·Windows 공통.

가상 팔 도구(tools_virtualarm.py)는 보드(Feetech STS3215 · Dynamixel X 흉내)와 MuJoCo 장면을 한 프로세스에 둡니다.
서버·수집/실행 worker·점검 도구 등 여러 프로세스가 같은 가상 팔을 쓰므로(캘리브레이션 레지스터·물리 상태를 공유)
보드를 프로세스마다 따로 만들지 않고, 각 프로세스의 FakeSerial 이 127.0.0.1 소켓으로 그 보드에 바이트를 주고받습니다.
PTY·com0com 같은 OS 기능이나 드라이버가 필요 없습니다.

    import openmimic_virtual_serial; openmimic_virtual_serial.install()   # 시리얼을 여는 프로세스마다 한 번

install() 뒤에는 serial.Serial(port="virtual://main_follower", …) 만 FakeSerial 이 되고,
실제 포트(/dev/ttyACM0 · COM5 …)는 원래 pyserial 객체가 그대로 만들어집니다.
scservo_sdk · dynamixel_sdk 의 PortHandler 가 serial.Serial(…) 을 만들므로 lerobot 코드는 손대지 않습니다.

연결 절차: 클라이언트가 "OMVIRT1 <토큰> <보드 이름>\\n" 을 보내면 서버가 "OK\\n".
그 뒤로는 틀(4바이트 길이 + 내용) 단위로 주고받습니다 — 클라이언트의 write 한 번이 틀 하나, 서버는 틀마다 응답 틀 하나
(응답할 패킷이 없으면 빈 틀). 그래서 클라이언트는 '보낸 패킷의 답이 아직 안 왔는지' 를 알고,
가상 팔 프로세스가 잠깐 늦어도(Windows 스레드 전환·GIL) lerobot 의 짧은 응답 제한 시간(수십 ms)에 걸리지 않게
답이 올 때까지 기다렸다가 넘깁니다. 실제 보드처럼 '답이 없는' 경우(없는 id·SYNC WRITE)는 빈 틀이 바로 와서 기다리지 않습니다.
주소·토큰은 가상 팔 도구가 openmimic_virtual.json 의 "endpoint" 에 씁니다.
"""
from __future__ import annotations

import json
import os
import secrets
import select
import socket
import struct
import threading
import time
import zlib
from pathlib import Path

import openmimic_platform as P

HOME = Path(os.environ.get("OPENMIMIC_HOME") or Path(__file__).resolve().parent)     # main.PROJ 와 같은 규칙
STATE_FILE = HOME / "openmimic_virtual.json"     # tools_virtualarm.py 가 켜져 있을 때만 있음
VDIR = HOME / "openmimic_virtual"                # 화면이 보내는 명령 파일(cmd)
FRAME_DIR = P.frame_dir(f"openmimic_virtual_{zlib.crc32(str(HOME.resolve()).encode()):08x}")   # 카메라 렌더 프레임 — 설치 폴더마다 따로
PREFIX = P.VIRTUAL_PREFIX
HELLO = "OMVIRT1"                  # 틀 단위 프로토콜의 판 — 바뀌면 올립니다
ACK_WAIT = 2.0                    # 보낸 패킷의 응답 틀을 기다리는 최대 시간 (초)
_LEN = struct.Struct("<I")
_installed = False


def is_virtual_port(port) -> bool:
    return P.is_virtual(port) and not port.startswith(PREFIX + "cam_")


def port_name(port: str) -> str:
    """virtual://main_follower → main_follower"""
    return port[len(PREFIX):]


def state() -> dict:
    """가상 팔 도구가 켜져 있으면 상태 파일 내용, 아니면 {}."""
    try:
        d = json.loads(P.read_text(STATE_FILE))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or not P.pid_exists(d.get("pid")):
        return {}
    return d


def port_alive(port: str) -> bool:
    """그 가상 포트가 지금 열 수 있는지 (가상 팔 도구가 켜져 있고 그 보드가 있음)."""
    if not is_virtual_port(port):
        return False
    names = {p.get("name") for p in state().get("ports", [])}
    return port_name(port) in names


# ============================================================================ 클라이언트 (serial.Serial 대역)
class FakeSerial:
    """pyserial Serial 과 같은 이름의 속성·메서드 (servo SDK 가 쓰는 범위 + 흔히 쓰는 것).
    timeout: None = size 만큼 올 때까지 기다림, 0 = 있는 만큼 바로, 양수 = 그 시간까지 기다림 (pyserial 과 같음)."""

    def __init__(self, port=None, baudrate=9600, bytesize=8, parity="N", stopbits=1, timeout=None,
                 xonxoff=False, rtscts=False, write_timeout=None, dsrdtr=False, inter_byte_timeout=None,
                 exclusive=None, **_kw):
        self._port = port
        self.baudrate = baudrate
        self.bytesize, self.parity, self.stopbits = bytesize, parity, stopbits
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.xonxoff, self.rtscts, self.dsrdtr = xonxoff, rtscts, dsrdtr
        self.is_open = False
        self._sock = None
        self._buf = bytearray()           # 읽을 수 있는 바이트 (응답 틀의 내용)
        self._raw = bytearray()           # 소켓에서 받은, 아직 틀로 못 자른 바이트
        self._pending = 0                 # 보냈지만 응답 틀이 아직 안 온 write 수
        if port is not None:
            self.open()

    # ---------------------------------------------------------------- 열기·닫기
    @property
    def port(self):
        return self._port

    @port.setter
    def port(self, value):
        was = self.is_open
        if was:
            self.close()
        self._port = value
        if was:
            self.open()

    @property
    def name(self):
        return self._port

    def open(self):
        import serial
        if self.is_open:
            raise serial.SerialException("Port is already open.")
        if not is_virtual_port(self._port):
            raise serial.SerialException(f"가상 포트가 아닙니다: {self._port}")
        info = state()
        ep = info.get("endpoint") or {}
        if not ep.get("port"):
            raise serial.SerialException(f"could not open port {self._port}: 가상 팔이 꺼져 있습니다")
        try:
            s = socket.create_connection((ep.get("host", "127.0.0.1"), int(ep["port"])), timeout=3)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.sendall(f"{HELLO} {ep.get('token', '')} {port_name(self._port)}\n".encode())
            reply = b""
            while not reply.endswith(b"\n") and len(reply) < 128:
                chunk = s.recv(128 - len(reply))
                if not chunk:
                    break
                reply += chunk
        except OSError as e:
            raise serial.SerialException(f"could not open port {self._port}: {e}") from e
        if reply.strip() != b"OK":
            s.close()
            why = reply.decode(errors="ignore").strip()
            if why.startswith("NO bad hello"):
                why = "가상 팔이 예전 판으로 켜져 있습니다 — 껐다 다시 켜세요"
            raise serial.SerialException(f"could not open port {self._port}: {why}")
        s.setblocking(False)
        self._sock = s
        self._buf.clear()
        self._raw.clear()
        self._pending = 0
        self.is_open = True

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self.is_open = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- 읽기·쓰기
    def _check(self):
        if not self.is_open:
            import serial
            raise serial.PortNotOpenError()

    def _pump(self, wait):
        """소켓에 온 바이트를 버퍼로. wait 초까지 기다립니다 (0 = 기다리지 않음, None = 올 때까지)."""
        import serial
        r, _, _ = select.select([self._sock], [], [], wait)
        if not r:
            return
        try:
            data = self._sock.recv(65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError as e:
            self.close()
            raise serial.SerialException(f"{self._port}: 가상 팔 연결이 끊겼습니다 ({e})") from e
        if not data:
            self.close()
            raise serial.SerialException(f"{self._port}: 가상 팔이 꺼졌습니다")
        self._raw += data
        while len(self._raw) >= _LEN.size:
            n = _LEN.unpack_from(self._raw)[0]
            if len(self._raw) < _LEN.size + n:
                break
            self._buf += self._raw[_LEN.size:_LEN.size + n]
            del self._raw[:_LEN.size + n]
            self._pending = max(0, self._pending - 1)

    def _settle(self):
        """보낸 패킷들의 응답 틀이 모두 올 때까지 (ACK_WAIT 까지) 기다립니다. 가상 보드는 늦더라도 반드시 틀을 돌려줍니다."""
        end = time.monotonic() + ACK_WAIT
        self._pump(0)
        while self._pending and self._sock is not None:
            left = end - time.monotonic()
            if left <= 0:
                break
            self._pump(left)

    @property
    def in_waiting(self):
        self._check()
        self._settle()
        return len(self._buf)

    def inWaiting(self):        # pyserial 옛 이름
        return self.in_waiting

    @property
    def out_waiting(self):
        return 0

    def read(self, size=1):
        self._check()
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        self._pump(0)
        if len(self._buf) < size:
            # 답을 기다리는 패킷이 있으면 그 답부터 — timeout=0(servo SDK)이어도 가상 팔이 늦어서 끊기지 않게
            self._settle()
        while len(self._buf) < size:
            if deadline is None:
                self._pump(None)
                continue
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self._pump(left)
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def read_all(self):
        self._check()
        self._settle()
        out = bytes(self._buf)
        self._buf.clear()
        return out

    def read_until(self, expected=b"\n", size=None):
        out = bytearray()
        while True:
            c = self.read(1)
            if not c:
                break
            out += c
            if out.endswith(expected) or (size is not None and len(out) >= size):
                break
        return bytes(out)

    readline = read_until

    def write(self, data):
        self._check()
        data = bytes(data)
        try:
            self._sock.setblocking(True)
            self._sock.sendall(_LEN.pack(len(data)) + data)
            self._pending += 1
        except OSError as e:
            import serial
            self.close()
            raise serial.SerialException(f"{self._port}: 가상 팔 연결이 끊겼습니다 ({e})") from e
        finally:
            if self._sock is not None:
                self._sock.setblocking(False)
        return len(data)

    def flush(self):
        self._check()

    def reset_input_buffer(self):
        self._check()
        self._settle()                    # 늦게 올 답이 비운 뒤에 들어와 다음 응답과 섞이지 않게
        self._buf.clear()

    def reset_output_buffer(self):
        self._check()

    flushInput = reset_input_buffer
    flushOutput = reset_output_buffer

    def fileno(self):
        self._check()
        return self._sock.fileno()

    # 제어선은 가상 보드에 의미가 없습니다 — 설정만 받아 둡니다
    dtr = rts = True
    break_condition = False
    cts = dsr = ri = cd = False

    def send_break(self, duration=0.25):
        self._check()

    def __repr__(self):
        return f"FakeSerial(port={self._port!r}, open={self.is_open})"


def install():
    """serial.Serial(port="virtual://…") 만 FakeSerial 로. 실제 포트는 원래 클래스 그대로 (isinstance 도 둘 다 통과)."""
    global _installed
    if _installed:
        return
    try:
        import serial
    except ImportError:
        return
    real = serial.Serial

    class _Meta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, (real, FakeSerial))

        def __subclasscheck__(cls, sub):
            return issubclass(sub, (real, FakeSerial))

    class Serial(metaclass=_Meta):
        """serial.Serial(…) — virtual:// 포트면 FakeSerial, 아니면 원래 pyserial Serial 객체를 그대로 돌려줍니다."""

        def __new__(cls, *a, **k):
            port = k.get("port", a[0] if a else None)
            if is_virtual_port(port):
                return FakeSerial(*a, **k)
            return real(*a, **k)

    Serial.real = real
    serial.Serial = Serial
    _installed = True


def uninstall():
    """serial.Serial 을 원래 pyserial 클래스로 되돌립니다 (가상 팔을 끌 때)."""
    global _installed
    if _installed:
        import serial
        serial.Serial = serial.Serial.real
        _installed = False


# ============================================================================ 서버 (tools_virtualarm 쪽)
class PortServer:
    """가상 보드들을 127.0.0.1 의 TCP 포트 하나로 내놓습니다. 연결마다 스레드 하나.
    handlers = {보드 이름: handle(buf: bytearray) -> list[bytes]} — buf 에서 완성된 패킷을 꺼내 응답들을 돌려줌."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.clients = 0                  # 지금 붙어 있는 연결 수 (수집·실행이 쓰는 중인지)
        self._lock = threading.Lock()
        self.token = secrets.token_hex(12)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.host, self.port = self.sock.getsockname()[:2]
        threading.Thread(target=self._accept, daemon=True).start()

    def endpoint(self):
        return {"host": self.host, "port": self.port, "token": self.token}

    def _accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        joined = False
        try:
            conn.settimeout(3)
            line = b""
            while not line.endswith(b"\n") and len(line) < 256:
                chunk = conn.recv(256 - len(line))
                if not chunk:
                    return
                line += chunk
            parts = line.decode(errors="ignore").split()
            if len(parts) != 3 or parts[0] != HELLO or not secrets.compare_digest(parts[1], self.token):
                conn.sendall(b"NO bad hello\n")
                return
            handle = self.handlers.get(parts[2])
            if handle is None:
                conn.sendall(f"NO 없는 보드 {parts[2]}\n".encode())
                return
            conn.sendall(b"OK\n")
            with self._lock:
                self.clients += 1
                joined = True
            conn.settimeout(None)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw, buf = bytearray(), bytearray()
            while True:
                data = conn.recv(4096)
                if not data:
                    return
                raw += data
                while len(raw) >= _LEN.size:          # 클라이언트 write 하나 = 틀 하나 → 응답 틀 하나 (없으면 빈 틀)
                    n = _LEN.unpack_from(raw)[0]
                    if len(raw) < _LEN.size + n:
                        break
                    buf += raw[_LEN.size:_LEN.size + n]
                    del raw[:_LEN.size + n]
                    out = b"".join(handle(buf))
                    conn.sendall(_LEN.pack(len(out)) + out)
        except OSError:
            return
        finally:
            if joined:
                with self._lock:
                    self.clients -= 1
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
