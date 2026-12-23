"""OpenMimic 테스트 공용 설정.

main.py 는 import 할 때 OPENMIMIC_HOME 아래에 설정·작업·데이터 폴더를 잡으므로, 어떤 테스트가 main 을 import 하기 전에
여기서 임시 폴더로 돌려 둡니다 (실제 설치 폴더의 데이터·캘리브레이션을 건드리지 않게).
"""
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(tempfile.mkdtemp(prefix="openmimic-test-"))
os.environ["OPENMIMIC_HOME"] = str(HOME)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.pop("OPENMIMIC_TOKEN", None)
os.environ.pop("OPENMIMIC_AUTH", None)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORIGIN = {"origin": "http://testserver"}     # 쓰기 요청은 같은 출처만 받습니다 (CSRF 검사)


@pytest.fixture(scope="session")
def main_mod():
    import main
    return main


@pytest.fixture(scope="session")
def _client(main_mod):
    from fastapi.testclient import TestClient
    return TestClient(main_mod.app)


@pytest.fixture
def client(_client):
    _client.cookies.clear()          # 앞 테스트가 남긴 언어·마법사 쿠키가 다음 테스트 화면을 바꾸지 않게
    return _client


def lerobot_mocks():
    """lerobot 저장소의 tests/mocks (모의 시리얼 모터). lerobot 을 소스(-e)로 설치했고 mock-serial 이 있을 때만.
    이 저장소의 tests 패키지와 이름이 겹치지 않게 'lerobot_tests' 라는 이름으로 불러옵니다."""
    try:
        import lerobot
        import mock_serial  # noqa: F401  (Windows 용 휠 없음)
    except ImportError:
        return None
    base = Path(lerobot.__file__).resolve().parents[2] / "tests"
    if not (base / "mocks" / "mock_feetech.py").is_file():
        return None
    if "lerobot_tests" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "lerobot_tests", base / "__init__.py", submodule_search_locations=[str(base)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["lerobot_tests"] = mod
        spec.loader.exec_module(mod)
    return base
