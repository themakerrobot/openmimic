"""데이터 보호·입력 검사·접속 보안·정책 적합성 같은 서버 쪽 방어 로직."""
import json
import os
import tarfile
import zipfile

import pytest

from conftest import ORIGIN


# ---------------------------------------------------------------- 에피소드 삭제
@pytest.fixture
def tiny_ds(main_mod):
    name = "guard_ds"
    root = main_mod.DATA_ROOT / name
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 3}))
    yield name, root


def _set_marks(main_mod, ds, v):
    m = main_mod.load_marks()
    m[ds] = v
    main_mod.save_marks(m)


def test_delete_rejects_out_of_range_mark(main_mod, client, tiny_ds):
    ds, _ = tiny_ds
    _set_marks(main_mod, ds, [5])
    r = client.post(f"/api/delete/{ds}", headers=ORIGIN)
    assert r.status_code == 400 and "없는 에피소드" in r.text


def test_delete_rejects_all_episodes_and_keeps_marks(main_mod, client, tiny_ds):
    ds, _ = tiny_ds
    _set_marks(main_mod, ds, [0, 1, 2])
    r = client.post(f"/api/delete/{ds}", headers=ORIGIN)
    assert r.status_code == 400 and "모든 에피소드" in r.text
    assert main_mod.load_marks()[ds] == [0, 1, 2]


# ---------------------------------------------------------------- 접속 보안
@pytest.mark.parametrize("host", ["192.168.0.5:8080", "[::1]:8080", "localhost:8080", "robotpc:8080",
                                  "robotpc.local:8080", "testserver"])
def test_host_allows_lan_names(main_mod, host):
    assert main_mod.host_ok({"host": host})


def test_host_refuses_public_name(main_mod, client):
    assert not main_mod.host_ok({"host": "evil.example.com:8080"})
    assert client.get("/jobs", headers={"host": "evil.example.com:8080"}).status_code == 403


def test_cross_site_write_refused(client):
    r = client.post("/api/projects/save", json={"name": "x"}, headers={"origin": "http://evil.example.com"})
    assert r.status_code == 403


def test_non_string_field_is_400(client):
    assert client.post("/api/projects/save", json={"name": 1}, headers=ORIGIN).status_code == 400


# ---------------------------------------------------------------- 압축 풀기 · 가져오기
def test_zip_rejects_drive_letter_inside(main_mod, tmp_path):
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("ds/D:/x/evil.bat", "x")
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError):
        main_mod._safe_extract(zp, tmp_path / "out")


def test_zip_backslash_paths_extract(main_mod, tmp_path):
    zp = tmp_path / "win.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("ds\\meta\\info.json", "{}")
    out = tmp_path / "out"
    out.mkdir()
    main_mod._safe_extract(zp, out)
    assert (out / "ds/meta/info.json").is_file()


@pytest.mark.parametrize("what", ["dataset", "model"])
def test_truncated_tar_import_is_not_500(client, tiny_ds, tmp_path, what):
    _, root = tiny_ds
    tg = tmp_path / "t.tar.gz"
    with tarfile.open(tg, "w:gz") as t:
        t.add(root, arcname="guard_ds2")
    r = client.post(f"/api/import/{what}?filename=t.tar.gz", content=tg.read_bytes()[:-40], headers=ORIGIN)
    assert r.status_code < 500


# ---------------------------------------------------------------- 정책 ↔ 로봇 적합성
PRE = "observation.images."


@pytest.fixture
def ckpt(main_mod):
    rel = "fit_m1/checkpoints/last/pretrained_model"
    mp = main_mod.OUT_ROOT / rel
    mp.mkdir(parents=True, exist_ok=True)
    return rel, mp


@pytest.fixture
def two_cams(main_mod, monkeypatch):
    specs = {"top": {"width": 640, "height": 480}, "wrist": {"width": 640, "height": 480}}
    monkeypatch.setattr(main_mod, "CAM_SPECS", specs)
    return specs


def test_rename_map_maps_leftover_camera(main_mod, ckpt, two_cams):
    rel, mp = ckpt
    (mp / "config.json").write_text(json.dumps({"type": "act", "input_features": {
        PRE + "wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
        PRE + "front": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.state": {"type": "STATE", "shape": [6]}}}))
    (mp / "train_config.json").unlink(missing_ok=True)
    rm, _ = main_mod.rollout_rename_map(rel)
    assert rm == {PRE + "top": PRE + "front"}


def test_smolvla_with_fewer_cameras_fits(main_mod, ckpt, two_cams):
    rel, mp = ckpt
    n_act = len(main_mod.CTL_JOINTS) * len(main_mod.SIDES)
    (mp / "config.json").write_text(json.dumps({
        "type": "smolvla", "max_state_dim": 32,
        "input_features": {PRE + f"camera{i}": {"type": "VISUAL", "shape": [3, 256, 256]} for i in (1, 2, 3)}
        | {"observation.state": {"type": "STATE", "shape": [6]}},
        "output_features": {"action": {"type": "ACTION", "shape": [n_act]}}}))
    rmap = {"rename_map": {PRE + "top": PRE + "camera1", PRE + "wrist": PRE + "camera2"}}
    (mp / "train_config.json").write_text(json.dumps(rmap))
    errs, warns = main_mod.policy_fit(rel)
    assert errs == []
    assert any("camera3" in w for w in warns)


def test_joint_count_mismatch_is_error(main_mod, ckpt, two_cams):
    rel, mp = ckpt
    (mp / "config.json").write_text(json.dumps({
        "type": "act",
        "input_features": {PRE + "top": {"type": "VISUAL", "shape": [3, 480, 640]},
                           PRE + "wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
                           "observation.state": {"type": "STATE", "shape": [99]}},
        "output_features": {"action": {"type": "ACTION", "shape": [99]}}}))
    (mp / "train_config.json").unlink(missing_ok=True)
    errs, _ = main_mod.policy_fit(rel)
    assert errs


# ---------------------------------------------------------------- 작업 목록 캐시
def test_job_cache_sees_new_content_with_same_mtime(main_mod):
    main_mod.JOB_DIR.mkdir(parents=True, exist_ok=True)
    jf = main_mod.JOB_DIR / "cache_t.json"
    jf.write_text("{}")
    main_mod._load_job(jf)
    st = jf.stat()
    tmp = jf.with_suffix(".tmp")
    tmp.write_text(json.dumps({"pid": 1}))
    os.replace(tmp, jf)
    os.utime(jf, ns=(st.st_atime_ns, st.st_mtime_ns))
    try:
        assert main_mod._load_job(jf).get("pid") == 1
    finally:
        jf.unlink()


# ---------------------------------------------------------------- 영어 화면 번역
def test_i18n_single_syllable_keys_not_replaced_inside_words(main_mod):
    assert main_mod.to_en("그대로") == "그대로"
    assert main_mod.to_en("2대").strip().endswith("cam(s)")


def test_estop_reaches_every_arm_job_kind(client, main_mod, monkeypatch, tmp_path):
    """상단바 E-STOP — 수집은 키 e, 추론·재생은 cmd 파일. 팔 작업이 아니거나 끝난 작업이면 거부합니다."""
    M = main_mod
    monkeypatch.setattr(M, "job_alive", lambda j: j.get("id") != "rollout_done")
    monkeypatch.setattr(M, "RUN_DIR", tmp_path)
    for jid, kind in (("record_es", "record"), ("rollout_es", "rollout"), ("replay_es", "replay"),
                      ("train_es", "train"), ("rollout_done", "rollout")):
        M.save_json(M.JOB_DIR / f"{jid}.json", {"id": jid, "kind": kind, "argv": []})
        M.run_dir(jid).mkdir(parents=True, exist_ok=True)
    post = lambda j: client.post(f"/api/estop/{j}", headers=ORIGIN).status_code      # noqa: E731
    try:
        assert [post(j) for j in ("record_es", "rollout_es", "replay_es")] == [200, 200, 200]
        assert [p.read_text() for p in M.run_dir("record_es").glob("cmd.*.k")] == ["e"]
        assert "estop" in (M.run_dir("rollout_es") / "cmd").read_text() and "estop" in (M.run_dir("replay_es") / "cmd").read_text()
        assert [post(j) for j in ("train_es", "rollout_done", "no_such")] == [400, 400, 400]
        assert "armEstop" in M.nav_html()
    finally:
        for jid in ("record_es", "rollout_es", "replay_es", "train_es", "rollout_done"):
            (M.JOB_DIR / f"{jid}.json").unlink()
