"""예전 폴더 가져오기(tools_import.py) — 데이터를 덮어쓰지 않고, 설정은 백업하고 바꾸고, 예전 폴더는 그대로인지."""
import hashlib
import json

import pytest

import openmimic_platform as P
import tools_import as T


def w(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def snap(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    old, new = tmp_path / "예전 판" / "OpenMimic", tmp_path / "새 판" / "OpenMimic"
    for d, v in ((old, "0.1.1"), (new, "0.1.2")):
        w(d / "main.py", v)
        w(d / "openmimic_bundle.json", json.dumps({"version": v}))
        w(d / "openmimic_i18n_en.json", json.dumps({"v": v}))
        w(d / "data/torch/w.pth", v)
    loc = "data/hf/lerobot/local"
    w(old / loc / "컵 집기/meta/info.json", "old-cup")
    w(old / loc / "same/meta/info.json", "old-same")
    w(new / loc / "same/meta/info.json", "new-same")
    w(old / "outputs/act_1/checkpoints/000100/config.json", "ck")
    P.link_dir(old / "outputs/act_1/checkpoints/last", "000100")          # Windows 는 정션(절대 경로)
    w(old / "openmimic_jobs/train_1.json", "{}")
    w(old / "data/hf/hub/models--a/blobs/x", "blob")
    w(old / "data/hf/lerobot/calibration/robots/so/left.json", "old-calib")
    w(new / "data/hf/lerobot/calibration/robots/so/left.json", "new-calib")
    w(old / "openmimic_envs/양팔.json", "{}")
    w(old / "openmimic_config.json", json.dumps({"mode": "bimanual"}))
    w(new / "openmimic_config.json", json.dumps({"mode": "single"}))      # 새 버전을 한 번 켜면 생기는 기본 설정
    w(old / "openmimic_marks.json", json.dumps({"컵 집기": [1], "same": [2]}))
    w(new / "openmimic_marks.json", json.dumps({"same": [9]}))
    monkeypatch.setattr(T, "HERE", new.resolve())
    monkeypatch.setattr(T, "running_from", lambda d: [])
    return old, new, loc


def test_import_copies_without_overwriting(dirs):
    old, new, loc = dirs
    before = snap(old)
    assert T.main([str(old.parent), "--yes"]) == 0                 # 바깥 폴더를 줘도 됨
    assert snap(old) == before
    r = lambda p: (new / p).read_text(encoding="utf-8")            # noqa: E731
    assert r(loc + "/컵 집기/meta/info.json") == "old-cup" and r(loc + "/same/meta/info.json") == "new-same"
    assert r("outputs/act_1/checkpoints/last/config.json") == "ck" and r("data/hf/hub/models--a/blobs/x") == "blob"
    assert (new / "openmimic_jobs/train_1.json").is_file() and (new / "openmimic_envs/양팔.json").is_file()
    assert json.loads(r("openmimic_config.json"))["mode"] == "bimanual"
    assert r("data/hf/lerobot/calibration/robots/so/left.json") == "old-calib"
    assert json.loads(r("openmimic_marks.json")) == {"컵 집기": [1], "same": [9]}
    last = new / "outputs/act_1/checkpoints/last"                  # 예전 폴더가 아니라 새 폴더의 체크포인트를 가리킴
    assert P.is_link(last) and last.resolve() == (new / "outputs/act_1/checkpoints/000100").resolve()
    for keep in ("main.py", "data/torch/w.pth"):
        assert r(keep) == "0.1.2"
    assert json.loads(r("openmimic_bundle.json"))["version"] == "0.1.2" and json.loads(r("openmimic_i18n_en.json"))["v"] == "0.1.2"
    b = next((new / "openmimic_before_import").iterdir())
    assert json.loads((b / "openmimic_config.json").read_text(encoding="utf-8"))["mode"] == "single"
    assert (b / "data/hf/lerobot/calibration/robots/so/left.json").read_text() == "new-calib"
    assert not list(new.rglob("*" + T.TMP))


def test_interrupted_copy_resumes(dirs, monkeypatch):
    old, new, loc = dirs
    orig = T.copy_tree

    def broken(src, dst):
        orig(src, dst)
        raise OSError("디스크 오류")
    monkeypatch.setattr(T, "copy_tree", broken)
    assert T.main([str(old), "--yes"]) == 1
    assert not (new / loc / "컵 집기").exists()                     # 반쪽짜리가 제 이름으로 남지 않음
    monkeypatch.setattr(T, "copy_tree", orig)
    assert T.main([str(old), "--yes"]) == 0
    assert (new / loc / "컵 집기/meta/info.json").is_file() and not list(new.rglob("*" + T.TMP))


def test_refuses_when_it_would_be_unsafe(dirs, monkeypatch, tmp_path):
    old, new, _ = dirs
    before = snap(new)
    assert T.main([str(new), "--yes"]) == 1 and T.main([str(tmp_path), "--yes"]) == 1
    monkeypatch.setattr(T, "running_from", lambda d: [123])
    assert T.main([str(old), "--yes"]) == 1
    monkeypatch.setattr(T, "running_from", lambda d: [])
    monkeypatch.setattr(T.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    assert T.main([str(old), "--yes"]) == 1
    assert snap(new) == before


def test_finds_old_folder_nearby(dirs):
    old, new, _ = dirs
    assert T.find_old(new.resolve()) == [old.resolve()]
