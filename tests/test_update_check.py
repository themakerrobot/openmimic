"""업데이트 알림 — git fetch 로 원격 브랜치가 앞서 있는지만 보고, 받거나 바꾸지 않는지."""
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git 없음")


def _g(cwd, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "init.defaultBranch=main",
                    *a], cwd=cwd, check=True, capture_output=True)


def test_update_check_counts_new_commits(main_mod, monkeypatch, tmp_path):
    remote, work, other = tmp_path / "remote.git", tmp_path / "work", tmp_path / "other"
    _g(tmp_path, "init", "--bare", str(remote))
    _g(tmp_path, "clone", str(remote), str(work))
    (work / "a.txt").write_text("1")
    _g(work, "add", "a.txt")
    _g(work, "commit", "-m", "1")
    _g(work, "push", "origin", "HEAD:main")
    _g(work, "branch", "-u", "origin/main")
    monkeypatch.setattr(main_mod, "UPDATE_DIR", work)
    monkeypatch.setitem(main_mod.UPDATE, "behind", 0)
    assert main_mod.check_update()["behind"] == 0 and main_mod.update_chip() == ""

    _g(tmp_path, "clone", str(remote), str(other))      # 다른 곳에서 새 커밋 두 개를 올림
    for i in (2, 3):
        (other / "a.txt").write_text(str(i))
        _g(other, "commit", "-am", str(i))
    _g(other, "push", "origin", "HEAD:main")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True).stdout
    u = main_mod.check_update()
    assert u["behind"] == 2 and u["branch"] == "main" and u["error"] == ""
    assert "업데이트 있음" in main_mod.update_chip() and main_mod.UPDATE_CMD in main_mod.update_chip()
    # 알림만 — 작업 폴더는 그대로
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True).stdout == head
    assert (work / "a.txt").read_text() == "1"


def test_update_check_quiet_without_upstream(main_mod, monkeypatch, tmp_path):
    monkeypatch.setattr(main_mod, "UPDATE_DIR", tmp_path)          # git 저장소가 아님 (zip 으로 받은 경우)
    monkeypatch.setitem(main_mod.UPDATE, "behind", 0)
    u = main_mod.check_update()
    assert u["behind"] == 0 and u["error"] and main_mod.update_chip() == ""


def test_update_checker_opt_out(main_mod, monkeypatch):
    started = []
    monkeypatch.setenv("OPENMIMIC_UPDATE_CHECK", "0")
    monkeypatch.setattr(main_mod.threading, "Thread", lambda *a, **k: started.append(1))
    main_mod.start_update_checker()
    assert started == []


@pytest.mark.parametrize("mine,latest,behind", [("0.1.0", "0.1.1", 1), ("0.9.0", "0.10.0", 1), ("0.2.0", "0.2.0", 0), ("0.3.0", "0.2.9", 0)])
def test_bundle_compares_latest_json(main_mod, monkeypatch, tmp_path, mine, latest, behind):
    """압축을 풀어 쓰는 Windows 판 — git 대신 latest.json 의 버전과 비교."""
    import io
    import json
    import urllib.request
    url = "https://example.invalid/latest.json"
    (tmp_path / "openmimic_bundle.json").write_text(json.dumps({"version": mine, "latest": url}), encoding="utf-8")
    monkeypatch.setattr(main_mod, "UPDATE_DIR", tmp_path)
    monkeypatch.setitem(main_mod.UPDATE, "behind", 0)
    monkeypatch.setattr(urllib.request, "urlopen", lambda u, timeout: io.BytesIO(json.dumps({"version": latest}).encode()))
    assert main_mod.check_update()["behind"] == behind and main_mod.UPDATE["error"] == ""
    assert ("업데이트 있음" in main_mod.update_chip()) == bool(behind)
    assert ("ImportOldData.bat" in main_mod.update_chip()) == bool(behind) and main_mod.UPDATE_CMD not in main_mod.update_chip()


def test_bundle_trial_build_never_asks(main_mod, monkeypatch, tmp_path):
    import urllib.request
    (tmp_path / "openmimic_bundle.json").write_text('{"version": "", "latest": ""}', encoding="utf-8")
    monkeypatch.setattr(main_mod, "UPDATE_DIR", tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("시험 빌드가 네트워크를 썼습니다"))
    assert main_mod.check_update()["behind"] == 0
