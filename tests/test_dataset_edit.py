"""데이터셋 편집 — 태스크 설명 바꾸기(백업 포함)·합치기를 실제 lerobot-edit-dataset 작업으로 돌려 봅니다."""
import os
import shutil
import time

import numpy as np
import pytest

from conftest import ORIGIN

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
TASK = '집기 #1: "큐브", 놓기'           # YAML 로 읽으면 깨지는 글자를 일부러 넣음


def _make(root, n_eps, fps=30, task="pick"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
             "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
             "observation.images.top": {"dtype": "video", "shape": (48, 64, 3),
                                        "names": ["height", "width", "channels"]}}
    ds = LeRobotDataset.create(repo_id=f"local/{root.name}", fps=fps, root=root, robot_type="so101_follower",
                               features=feats, use_videos=True)
    rng = np.random.default_rng(0)
    for _ in range(n_eps):
        for _ in range(8):
            a = rng.standard_normal(6).astype("float32")
            ds.add_frame({"observation.state": a, "action": a, "task": task,
                          "observation.images.top": (rng.random((48, 64, 3)) * 255).astype("uint8")})
        ds.save_episode()
    ds.finalize()


def _wait_job(M, jid, timeout=300):
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        j = M.load_json(M.JOB_DIR / f"{jid}.json", {})
        if j and not M.job_alive(j):
            return M.log_tail(jid)
        time.sleep(0.3)
    raise AssertionError(f"작업이 끝나지 않음: {jid}")


@pytest.fixture
def two(main_mod):
    M = main_mod
    if shutil.which("lerobot-edit-dataset") is None:
        pytest.skip("lerobot-edit-dataset 없음")
    names = ["ed_a", "ed_b", "ed_c30"]
    for n in names + ["ed_a_old", "ed_m"]:
        if (M.DATA_ROOT / n).exists():
            shutil.rmtree(M.DATA_ROOT / n)
    _make(M.DATA_ROOT / "ed_a", 2)
    _make(M.DATA_ROOT / "ed_b", 3)
    _make(M.DATA_ROOT / "ed_c30", 1, fps=15)
    return M


def _ep_tasks(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/x", root=root)
    out = {}
    for i in range(ds.num_episodes):
        fr = ds.meta.episodes[i]["dataset_from_index"]
        out[i] = ds[fr]["task"]
    return out


def test_modify_one_episode_task_with_backup(two, client):
    M = two
    r = client.post("/api/dataset/tasks/ed_a", json={"task": TASK, "episodes": [1]}, headers=ORIGIN)
    assert r.status_code == 200, r.text
    log = _wait_job(M, r.json()["job"])
    assert _ep_tasks(M.DATA_ROOT / "ed_a") == {0: "pick", 1: TASK}, log
    assert _ep_tasks(M.DATA_ROOT / "ed_a_old") == {0: "pick", 1: "pick"}          # 백업은 바꾸기 전 그대로
    assert M.load_dsmeta()["ed_a_old"]["backup_of"] == "ed_a"
    v_new = next((M.DATA_ROOT / "ed_a" / "videos").rglob("*.mp4"))
    v_old = M.DATA_ROOT / "ed_a_old" / v_new.relative_to(M.DATA_ROOT / "ed_a")
    assert v_old.is_file() and v_old.stat().st_size == v_new.stat().st_size
    assert os.path.samefile(v_old, v_new)                                        # 영상은 하드링크 (다시 쓰지 않음)
    p_new = next((M.DATA_ROOT / "ed_a" / "data").rglob("*.parquet"))
    p_old = M.DATA_ROOT / "ed_a_old" / p_new.relative_to(M.DATA_ROOT / "ed_a")
    assert not os.path.samefile(p_old, p_new)                                    # 고쳐지는 파일은 따로 복사

    # 두 번째 편집은 이 데이터셋의 백업이라 새 백업으로 바뀝니다 — 다른 데이터셋이면 막음
    meta = M.load_dsmeta()
    meta["ed_a_old"]["backup_of"] = "someone_else"
    M.save_dsmeta(meta)
    r = client.post("/api/dataset/tasks/ed_a", json={"task": "x"}, headers=ORIGIN)
    assert r.status_code == 400 and "_old" in r.json()["error"]


def test_modify_task_rejects(two, client):
    post = lambda ds, b: client.post(f"/api/dataset/tasks/{ds}", json=b, headers=ORIGIN)    # noqa: E731
    assert post("nope", {"task": "a"}).status_code == 400
    assert post("ed_a", {"task": ""}).status_code == 400
    assert post("ed_a", {"task": "a\nb"}).status_code == 400
    assert post("ed_a", {"task": "a", "episodes": [9]}).status_code == 400
    assert post("ed_a", {"task": "a", "episodes": []}).status_code == 400


def test_merge_and_candidates(two, client):
    M = two
    c = {x["name"]: x["ok"] for x in client.get("/api/dataset/merge_candidates/ed_a").json()["candidates"]}
    assert c["ed_b"] is True and c["ed_c30"] is False
    bad = client.post("/api/dataset/merge", json={"sources": ["ed_a", "ed_c30"], "name": "ed_m"}, headers=ORIGIN)
    assert bad.status_code == 400 and "ed_c30" in bad.json()["error"]
    assert client.post("/api/dataset/merge", json={"sources": ["ed_a"], "name": "ed_m"}, headers=ORIGIN).status_code == 400
    assert client.post("/api/dataset/merge", json={"sources": ["ed_a", "ed_b"], "name": "ed_b"},
                       headers=ORIGIN).status_code == 400                                  # 이미 있는 이름
    r = client.post("/api/dataset/merge", json={"sources": ["ed_a", "ed_b"], "name": "ed_m"}, headers=ORIGIN)
    assert r.status_code == 200, r.text
    log = _wait_job(M, r.json()["job"])
    info = M.load_json(M.DATA_ROOT / "ed_m" / "meta/info.json", {})
    assert info.get("total_episodes") == 5 and info.get("total_frames") == 40, log
    assert (M.DATA_ROOT / "ed_a").is_dir() and (M.DATA_ROOT / "ed_b").is_dir()           # 원본 그대로
    assert M.load_dsmeta()["ed_m"]["merged_from"] == ["ed_a", "ed_b"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert len(LeRobotDataset("local/ed_m", root=M.DATA_ROOT / "ed_m")) == 40


def test_job_uses_merge_sources(main_mod):
    M = main_mod
    j = {"kind": "dsedit", "argv": ["lerobot-edit-dataset", "--operation.type=merge",
                                    f"--operation.roots={M.json.dumps([str(M.DATA_ROOT / 'ed_a'), str(M.DATA_ROOT / 'ed_b')])}"]}
    assert M.job_uses_dataset(j, "ed_b") and not M.job_uses_dataset(j, "ed_c30")
