"""lerobot 모터 버스의 내부(SDK) 기능을 쓰는 곳을 이 파일 하나로 모읍니다.

lerobot 공개 API(sync_read · sync_write · write · enable/disable_torque · write_calibration …)로는 안 되는 일만 여기 둡니다.
  · 에러 비트(과부하 보호 등)가 있어도 예외 없이 쓰기 — 모터 하나가 멈춰도 나머지 토크 해제를 끝까지 하려고
  · 토크를 건드리지 않고 포트만 닫기 / 오류 뒤 남은 포트 상태 정리
  · 보드레이트별 ID 스캔, 엔코더 해상도
  · 진단 도구(tools_armcheck · tools_dxlcheck)용 (값, 에러바이트) 읽기·쓰기

지금 구현은 lerobot e40b58a(0.6.1, Feetech·Dynamixel SDK 기반 버스) 기준입니다.
lerobot 0.7 은 버스가 rustypot 기반 SerialMotorsBus 로 바뀌어 여기 쓰는 내부 이름(port_handler · packet_handler ·
_write · _is_comm_success · broadcast_ping · model_ctrl_table …)이 없습니다. 올릴 때는 이 파일만 바꾸면 되도록
main.py 와 도구들은 이 함수들만 부릅니다.
"""


def write_nothrow(bus, motor, reg, value, tries=3):
    """레지스터 쓰기 — 서보가 에러 비트를 돌려줘도 예외를 내지 않습니다. 반환: 통신 성공 여부.
    lerobot bus.write 는 에러 비트만 있어도 RuntimeError 라, 과부하로 멈춘 모터 하나 때문에
    나머지 모터의 토크 해제까지 건너뛰게 됩니다. 이 모터에 없는 레지스터(Dynamixel 의 Lock 등)는 False."""
    from lerobot.motors.motors_bus import get_address
    m = bus.motors[motor]
    try:
        addr, n = get_address(bus.model_ctrl_table, m.model, reg)
    except KeyError:
        return False
    for _ in range(tries):
        try:
            comm, _err = bus._write(addr, n, m.id, value, raise_on_error=False)
        except Exception:
            continue
        if bus._is_comm_success(comm):
            return True
    return False


def retry_reads(bus, n=2):
    """이 버스의 sync_read 가 실패하면 n 번 더 읽습니다. lerobot 의 get_observation·get_action 은 다시 시도하지 않아(num_retry=0)
    USB 패킷 하나만 빠져도 예외가 나고 수집·실행이 통째로 끝납니다. 읽기라 다시 해도 안전하고, 케이블이 빠진 경우는 그대로 예외가 납니다."""
    orig = bus.sync_read

    def sync_read(data_name, motors=None, *, normalize=True, num_retry=0):
        return orig(data_name, motors, normalize=normalize, num_retry=max(num_retry, n))

    bus.sync_read = sync_read


def responds(bus, motor):
    """이 모터가 지금 ping 에 답하는지 — sync_read 오류는 요청한 ID 를 모두 적어서, 어느 모터가 끊겼는지는 이걸로 가립니다."""
    try:
        release_port(bus)
        _model, comm, _err = bus.packet_handler.ping(bus.port_handler, bus.motors[motor].id)
        return bus._is_comm_success(comm)
    except Exception:
        return False


def release_port(bus):
    """앞 통신이 예외로 끊겨 남은 수신 버퍼·사용 중 표시를 지웁니다 (다음 쓰기가 'port is in use' 로 실패하지 않게)."""
    try:
        bus.port_handler.clearPort()
        bus.port_handler.is_using = False
    except Exception:
        pass


def torque_off_all(bus):
    """모든 모터 Torque_Enable=0 (+ Lock=0). 한 모터가 실패해도 끝까지 갑니다. 반환: 실패한 모터 목록."""
    release_port(bus)
    failed = []
    for motor in bus.motors:
        if not write_nothrow(bus, motor, "Torque_Enable", 0):
            failed.append(motor)
        write_nothrow(bus, motor, "Lock", 0, tries=1)     # Feetech 만 (Dynamixel 은 건너뜀)
    return failed


def close_port(bus):
    """토크를 건드리지 않고 시리얼 포트만 닫습니다. 예외를 내지 않습니다."""
    try:
        bus.port_handler.closePort()
    except Exception:
        pass


def open_port(bus):
    """모터 확인(handshake) 없이 포트만 엽니다 — 모터 목록이 비어 있는 스캔용 버스에 씁니다."""
    bus._connect(handshake=False)


def scan_ids(bus):
    """지금 보드레이트에서 응답하는 {ID: 모델 번호}. 응답이 없으면 {}."""
    return bus.broadcast_ping() or {}


def baudrates(bus):
    """이 버스 종류가 지원하는 보드레이트 목록 (전체 스캔용)."""
    return list(bus.available_baudrates)


def find_single_motor(bus, motor):
    """보드레이트를 모두 훑어 하나만 연결된 모터를 찾습니다. 반환: (보드레이트, 현재 ID)."""
    return bus._find_single_motor(motor)


def resolution(bus, model):
    """모델의 한 바퀴 엔코더 스텝 수 (예: sts3215 · xl430 은 4096)."""
    return bus.model_resolution_table[model]


def model_number(bus, model):
    """모델 이름 → 모터가 ping 에 돌려주는 모델 번호."""
    return bus.model_number_table[model]


class RawIO:
    """진단용 원시 입출력. 모든 호출이 (값, 에러바이트) 를 돌려주고 예외를 던지지 않습니다 —
    불량 팔을 검사하는 도구라 실패도 결과입니다. model 은 레지스터 주소를 찾을 기준 모델입니다."""

    def __init__(self, bus, model):
        from lerobot.motors.motors_bus import get_address
        self.bus = bus
        self.model = model
        self._get_address = get_address

    def _addr(self, name):
        return self._get_address(self.bus.model_ctrl_table, self.model, name)

    def ping(self, id_):
        model, comm, err = self.bus.packet_handler.ping(self.bus.port_handler, id_)
        return (model if self.bus._is_comm_success(comm) else None), err

    def scan(self):
        """broadcast ping. 실패하면 None."""
        try:
            return scan_ids(self.bus)
        except Exception:
            return None

    def read(self, id_, name):
        addr, n = self._addr(name)
        v, comm, err = self.bus._read(addr, n, id_, raise_on_error=False)
        if not self.bus._is_comm_success(comm):
            return None, 0
        return self.bus._decode_sign(name, {id_: v})[id_], err

    def write(self, id_, name, value):
        addr, n = self._addr(name)
        v = self.bus._encode_sign(name, {id_: int(value)})[id_]
        comm, err = self.bus._write(addr, n, id_, v, raise_on_error=False)
        return self.bus._is_comm_success(comm), err

    def close(self):
        close_port(self.bus)
