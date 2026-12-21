"""한 줄 설치 스크립트 (get.sh · get.ps1) — 설치 단계(OPENMIMIC_NO_INSTALL)는 빼고 받기·명령·바로 가기까지.
이 레포를 원격 대신 써서 인터넷 없이 돌립니다. 각 OS 의 CI 에서 해당 스크립트만 돕니다."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _branch():
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
    b = r.stdout.strip()
    if r.returncode or not b or b == "HEAD":
        pytest.skip("레포가 브랜치에 있지 않음 (detached HEAD)")
    return b


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("git") is None, reason="Linux·git 전용")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="get.sh 는 root 실행을 막습니다")
def test_get_sh_clone_and_command(tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "OPENMIMIC_REPO": str(ROOT), "OPENMIMIC_BRANCH": _branch(),
           "OPENMIMIC_NO_INSTALL": "1"}
    script = (ROOT / "get.sh").read_text(encoding="utf-8")
    r = subprocess.run(["bash"], input=script, capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "project" / "openmimic"
    assert (d / "main.py").is_file() and os.access(d / "openmimic.sh", os.X_OK)
    cmd = tmp_path / ".local" / "bin" / "openmimic"
    assert os.access(cmd, os.X_OK) and str(d / "openmimic.sh") in cmd.read_text()
    s = subprocess.run([str(cmd), "status"], capture_output=True, text=True, env=env, timeout=60)
    assert "꺼져 있음" in s.stdout
    # 두 번째 실행은 pull — 고친 파일이 있으면 멈춤
    r = subprocess.run(["bash"], input=script, capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0 and "이미 받은 레포" in r.stdout
    (d / "README.md").write_text("changed", encoding="utf-8")
    r = subprocess.run(["bash"], input=script, capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode != 0 and "고친 파일" in r.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 전용")
def test_get_ps1_clone_and_shortcuts(tmp_path):
    d = tmp_path / "om"
    env = {**os.environ, "OPENMIMIC_REPO": str(ROOT), "OPENMIMIC_BRANCH": _branch(), "OPENMIMIC_DIR": str(d),
           "OPENMIMIC_NO_INSTALL": "1"}
    # irm … | iex 와 같게 — 파일을 UTF-8 문자열로 읽어 iex 로 돌립니다
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
           f"iex (Get-Content -Raw -Encoding UTF8 -LiteralPath '{ROOT / 'get.ps1'}')"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    out = r.stdout + r.stderr
    assert "XX" not in out and (d / "main.py").is_file() and (d / "OpenMimic.bat").is_file(), out
    lnks = [Path(line.strip()) for line in out.splitlines() if line.strip().endswith("OpenMimic.lnk")]
    assert lnks and all(p.is_file() for p in lnks), out
    for p in lnks:
        p.unlink()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**env, "OPENMIMIC_NO_SHORTCUT": "1"}, timeout=300)
    assert "이미 받은 레포" in r.stdout and "XX" not in r.stdout, r.stdout + r.stderr
