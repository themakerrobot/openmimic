"""openmimic_motors — lerobot 모터 버스 내부 기능을 모은 계층.

lerobot 저장소의 모의 시리얼 모터(tests/mocks)로 실제 SDK 패킷을 주고받아 확인합니다.
mock-serial 은 Windows 용이 없어 Windows 에서는 이 파일을 건너뜁니다.
"""
import pytest

import openmimic_motors as M
from conftest import lerobot_mocks

if lerobot_mocks() is None:
    pytest.skip("lerobot 소스 tests/mocks 또는 mock-serial 이 없습니다", allow_module_level=True)

from lerobot.motors import Motor, MotorNormMode  # noqa: E402
from lerobot.motors.dynamixel import DynamixelMotorsBus  # noqa: E402
from lerobot.motors.feetech import MODEL_NUMBER, MODEL_NUMBER_TABLE, FeetechMotorsBus  # noqa: E402
from lerobot.motors.motors_bus import get_address  # noqa: E402
from lerobot_tests.mocks.mock_dynamixel import MockMotors as DxlMock  # noqa: E402
from lerobot_tests.mocks.mock_feetech import MockMotors as FtMock  # noqa: E402

OVERLOAD = 0x20     # Feetech 상태 패킷 에러 비트 — 과부하 보호


@pytest.fixture
def ft():
    m = FtMock()
    m.open()
    yield m
    m.close()


@pytest.fixture
def ft_bus(ft):
    bus = FeetechMotorsBus(ft.port, {"a": Motor(1, "sts3215", MotorNormMode.DEGREES),
                                     "b": Motor(2, "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    ph, orig = bus.port_handler, bus.port_handler.setPacketTimeout
    # 가짜 시리얼은 다른 스레드가 답합니다 — PC 가 바쁘면 기본 50 ms 안에 못 답해 '패킷 없음' 이 됩니다
    ph.setPacketTimeout = lambda n: (orig(n), setattr(ph, "packet_timeout", ph.packet_timeout + 250))[0]
    yield bus
    M.close_port(bus)


def _addr(bus, model, reg):
    return get_address(bus.model_ctrl_table, model, reg)


def test_write_nothrow_succeeds_despite_error_bit(ft, ft_bus):
    addr, n = _addr(ft_bus, "sts3215", "Torque_Enable")
    stub = ft.build_write_stub(addr, n, 1, 0, error=OVERLOAD)
    with pytest.raises(RuntimeError):
        ft_bus.write("Torque_Enable", "a", 0)         # lerobot 공개 API 는 에러 비트만으로 예외
    before = ft.stubs[stub].calls
    assert M.write_nothrow(ft_bus, "a", "Torque_Enable", 0) is True
    assert ft.stubs[stub].calls == before + 1      # 한 번에 성공 — 에러 비트로 다시 시도하지 않음


def test_write_nothrow_false_without_reply(ft, ft_bus):
    addr, n = _addr(ft_bus, "sts3215", "Torque_Enable")
    ft.build_write_stub(addr, n, 2, 0, reply=False)
    assert M.write_nothrow(ft_bus, "b", "Torque_Enable", 0, tries=2) is False


def test_write_nothrow_missing_register_on_dynamixel():
    m = DxlMock()
    m.open()
    try:
        bus = DynamixelMotorsBus(m.port, {"a": Motor(1, "xl430-w250", MotorNormMode.RANGE_M100_100)})
        bus.connect(handshake=False)
        assert M.write_nothrow(bus, "a", "Lock", 0) is False      # Dynamixel 에는 Lock 이 없음
        M.close_port(bus)
    finally:
        m.close()


def test_scan_ids_and_close(ft, ft_bus):
    addr, n = MODEL_NUMBER
    ft.build_broadcast_ping_stub([1, 2])
    for i in (1, 2):
        ft.build_read_stub(addr, n, i, MODEL_NUMBER_TABLE["sts3215"])
    assert M.scan_ids(ft_bus) == {1: MODEL_NUMBER_TABLE["sts3215"], 2: MODEL_NUMBER_TABLE["sts3215"]}
    M.close_port(ft_bus)
    assert not ft_bus.port_handler.is_open


def test_scan_ids_empty_when_nothing_answers(ft, ft_bus):
    ft.build_broadcast_ping_stub([])
    assert M.scan_ids(ft_bus) == {}


def test_tables(ft_bus):
    assert M.resolution(ft_bus, "sts3215") == 4096
    assert M.model_number(ft_bus, "sts3215") == MODEL_NUMBER_TABLE["sts3215"]
    assert 1_000_000 in M.baudrates(ft_bus)


def test_release_port_clears_in_use(ft_bus):
    ft_bus.port_handler.is_using = True
    M.release_port(ft_bus)
    assert ft_bus.port_handler.is_using is False


def test_rawio_reads_value_and_error_byte(ft, ft_bus):
    io = M.RawIO(ft_bus, "sts3215")
    addr, n = _addr(ft_bus, "sts3215", "Present_Temperature")
    ft.build_read_stub(addr, n, 1, 41, error=OVERLOAD)
    assert io.read(1, "Present_Temperature") == (41, OVERLOAD)
    ft.build_ping_stub(2)
    addr, n = MODEL_NUMBER
    ft.build_read_stub(addr, n, 2, MODEL_NUMBER_TABLE["sts3215"])     # SDK ping 은 모델 번호도 읽음
    model, err = io.ping(2)
    assert model == MODEL_NUMBER_TABLE["sts3215"] and err == 0
    addr, n = _addr(ft_bus, "sts3215", "Goal_Position")
    ft.build_write_stub(addr, n, 1, 2048)
    assert io.write(1, "Goal_Position", 2048) == (True, 0)


def test_torque_off_all_reaches_every_motor(ft, ft_bus, main_mod):
    """과부하 에러 비트를 돌려주는 모터가 있어도 나머지 모터까지 Torque_Enable=0 · Lock=0 을 씁니다."""
    t_addr, t_n = _addr(ft_bus, "sts3215", "Torque_Enable")
    l_addr, l_n = _addr(ft_bus, "sts3215", "Lock")
    stubs = [ft.build_write_stub(t_addr, t_n, 1, 0, error=OVERLOAD), ft.build_write_stub(t_addr, t_n, 2, 0),
             ft.build_write_stub(l_addr, l_n, 1, 0), ft.build_write_stub(l_addr, l_n, 2, 0)]
    assert main_mod.torque_off_all(ft_bus) == []
    assert all(ft.stubs[s].called for s in stubs)


def test_torque_off_all_reports_silent_motor(ft, ft_bus, main_mod):
    t_addr, t_n = _addr(ft_bus, "sts3215", "Torque_Enable")
    l_addr, l_n = _addr(ft_bus, "sts3215", "Lock")
    ft.build_write_stub(t_addr, t_n, 1, 0)
    ft.build_write_stub(l_addr, l_n, 1, 0)
    ft.build_write_stub(t_addr, t_n, 2, 0, reply=False)
    assert main_mod.torque_off_all(ft_bus) == ["b"]


def test_retry_reads_survives_a_dropped_packet(ft, ft_bus):
    addr, n = _addr(ft_bus, "sts3215", "Present_Position")
    ft.build_sync_read_stub(addr, n, {1: 1000, 2: 2000}, num_invalid_try=1)
    with pytest.raises(ConnectionError):
        ft_bus.sync_read("Present_Position", normalize=False)     # lerobot 기본 — 패킷 하나 빠지면 예외
    ft.stubs.clear()
    ft.build_sync_read_stub(addr, n, {1: 1000, 2: 2000}, num_invalid_try=2)
    M.retry_reads(ft_bus)
    assert ft_bus.sync_read("Present_Position", normalize=False) == {"a": 1000, "b": 2000}


def test_retry_reads_still_fails_when_unplugged(ft, ft_bus):
    addr, n = _addr(ft_bus, "sts3215", "Present_Position")
    ft.build_sync_read_stub(addr, n, {1: 1000, 2: 2000}, reply=False)
    M.retry_reads(ft_bus)
    with pytest.raises(ConnectionError):
        ft_bus.sync_read("Present_Position", normalize=False)
