"""학습 탭 메모리·시간 예상 (openmimic_bench) — 참고 실측값·이 기기 측정 파일 읽기·어림 규칙."""
import json

import openmimic_bench as B

RTX5090 = {"ok": True, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4}
XPU = {"ok": False, "xpu": True, "xpu_name": "Intel(R) Arc(TM) 140V GPU (16GB)"}
CPU = {"ok": False, "xpu": False}

MD = """# 정책별 학습 속도·메모리 — cuda NVIDIA GeForce RTX 5090

카메라 2대 480x640 · 관절 6 · 배치 8 · fp32 · 20 step 중 앞 3 step 제외 중앙값 · 임의 입력(데이터 읽기 제외)

| 정책 | 학습 대상 파라미터 | s/step | 메모리 | 기본 step 예상 시간 |
|---|---|---|---|---|
| act | 51.6M | 0.050 | 3.00 GB | 1.1 h (80000 step) |
| diffusion | - | 실패 | - | 메모리 부족 |
"""


def test_variant_mapping():
    assert B.variant("act") == ("act", False)
    assert B.variant("act2", ["aug", "interp"]) == ("act", False)       # 선택지 없는 ACT2 = ACT 모델
    assert B.variant("act2", ["dino"]) == ("act2-dino", False)
    assert B.variant("act2", ["dino", "flow"]) == ("act2-dino", True)
    assert B.variant("act2", ["flow"]) == ("act2-flow", False)
    assert B.variant("diffusion", ["ddim"]) == ("diffusion", False)


def test_reference_exact_profiles(tmp_path):
    e = B.estimate("act", [], 2, 6, 8, 80000, RTX5090, tmp_path)
    assert e["mem_gb"] == 3.68 and e["step_s"] == 0.101 and e["level"] == "ok" and e["hints"] == []
    assert abs(e["hours"] - 0.101 * 80000 / 3600) < 0.01
    e = B.estimate("diffusion", ["ddim"], 3, 12, 8, 80000, RTX5090, tmp_path)
    assert e["mem_gb"] == 10.61 and e["step_s"] == 0.22


def test_batch_and_camera_scaling(tmp_path):
    e = B.estimate("act", [], 2, 6, 4, 80000, RTX5090, tmp_path)
    assert e["mem_gb"] == round(3.68 / 2, 2) and any("(배치 4)" in n for n in e["hints"])
    e = B.estimate("act", [], 4, 12, 8, 80000, RTX5090, tmp_path)         # 2대·3대 측정을 직선으로 연장
    assert abs(e["mem_gb"] - (5.68 + (5.68 - 3.68))) < 0.01 and any("(카메라 수 4)" in n for n in e["hints"])


def test_vram_limit_levels(tmp_path):
    small = {"ok": True, "name": "NVIDIA GeForce RTX 4060", "vram_gb": 8}
    e = B.estimate("diffusion", [], 3, 12, 8, 80000, small, tmp_path)
    assert e["level"] == "bad" and "모자랄" in e["hints"][0]
    assert any("RTX 5090 기준" in n for n in e["hints"])                  # 다른 GPU 면 시간은 참고용이라고 밝힘
    e = B.estimate("act", [], 3, 12, 8, 80000, small, tmp_path)           # 5.68 / 8 = 71 %
    assert e["level"] == "ok"
    e = B.estimate("act", [], 3, 12, 10, 80000, small, tmp_path)          # 7.1 / 8 = 89 %
    assert e["level"] == "warn"


def test_xpu_and_cpu_without_local_data(tmp_path):
    e = B.estimate("act2", ["dino"], 2, 6, 8, 80000, XPU, tmp_path, ram_gb=32)   # XPU 시간 기록이 없는 변형
    assert e["step_s"] is None and "tools_policybench.py" in e["text"] and "XPU 는 확인 필요" in e["text"]
    assert abs(e["mem_gb"] - 2.23) < 0.01 and e["hints"] == []
    # ACT 는 실제 학습 기록(양팔 · 카메라 3대 2.3 s/step, 영상 읽기 포함) — 한팔은 CUDA 비율로 어림
    e = B.estimate("act", [], 3, 12, 8, 80000, XPU, tmp_path, ram_gb=32)
    assert e["step_s"] == 2.3 and "Arc 140V 실제 학습 기록" in e["text"] and "모델 계산만" not in e["text"]
    assert e["hints"] == []
    e = B.estimate("act", [], 2, 6, 8, 80000, XPU, tmp_path, ram_gb=32)
    assert abs(e["step_s"] - 2.3 * 0.101 / 0.154) < 0.001 and any("(카메라 수 2)" in n for n in e["hints"])
    e = B.estimate("act", [], 2, 6, 8, 80000, CPU, tmp_path, ram_gb=32)
    assert e["step_s"] == 10.0 and e["mem_gb"] == 5.2 and "RAM 32" in e["text"]
    e = B.estimate("diffusion", [], 3, 12, 8, 80000, CPU, tmp_path, ram_gb=12)   # 11.2 + 기본 0.8 > 12 × 0.95
    assert e["level"] == "bad"


def test_local_md_from_older_version_wins(tmp_path):
    (tmp_path / "policybench_20261216_141344.md").write_text(MD, encoding="utf-8")
    runs = B.load_local(tmp_path)
    assert len(runs) == 1 and runs[0]["rows"] == {"act": (0.05, 3.0)} and runs[0]["cams"] == 2
    e = B.estimate("act", [], 2, 6, 8, 80000, RTX5090, tmp_path)
    assert e["mem_gb"] == 3.0 and e["step_s"] == 0.05 and "이 기기 실측" in e["text"]
    # 한 구성만 쟀으면 참고 실측의 카메라 수 비율로 늘림 (양팔 5.68/3.68)
    e = B.estimate("act", [], 3, 12, 8, 80000, RTX5090, tmp_path)
    assert abs(e["mem_gb"] - 3.0 * 5.68 / 3.68) < 0.01
    # 이 기기에서 실패한 정책은 참고값으로
    e = B.estimate("diffusion", [], 2, 6, 8, 80000, RTX5090, tmp_path)
    assert e["mem_gb"] == 8.35 and "RTX 5090 실측" in e["text"]


def test_local_json_preferred_over_md_and_batch_normalized(tmp_path):
    (tmp_path / "policybench_20261220_100000.md").write_text(MD, encoding="utf-8")
    (tmp_path / "policybench_20261220_100000.json").write_text(json.dumps({
        "device": "xpu", "device_name": "Intel(R) Arc(TM) 140V GPU (16GB)", "cams": 3, "dim": 12, "batch": 4,
        "size": "480x640", "rows": [{"variant": "act", "step_s": 1.0, "mem_gb": 2.0}, {"variant": "smolvla", "error": "x"}]}),
        encoding="utf-8")
    runs = B.load_local(tmp_path)
    assert [r["kind"] for r in runs] == ["xpu"]
    e = B.estimate("act", [], 3, 12, 8, 80000, XPU, tmp_path, ram_gb=32)  # 배치 4 측정 → 배치 8 로 두 배
    assert e["step_s"] == 2.0 and e["mem_gb"] == 4.0 and "이 기기 실측" in e["text"]


def test_policybench_writes_json(tmp_path, monkeypatch):
    """tools_policybench 의 저장 형식을 openmimic_bench 가 그대로 읽는지 (자식 프로세스 없이 결과만 흉내)."""
    import subprocess
    import sys

    import tools_policybench as T

    def fake_run(argv, **kw):
        v = argv[argv.index("--one") + 1]
        out = "RESULT " + json.dumps({"variant": v, "device": "cpu", "device_name": "", "step_s": 2.5,
                                      "mem_gb": 1.5, "trainable_m": 51.6})
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(T, "PROJ", tmp_path)
    monkeypatch.setattr(T.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["tools_policybench.py", "--policies", "act", "--cams", "3", "--dim", "12"])
    assert T.main() == 0
    runs = B.load_local(tmp_path / "outputs")
    assert len(runs) == 1 and runs[0]["kind"] == "cpu" and runs[0]["cams"] == 3 and runs[0]["rows"]["act"] == (2.5, 1.5)


def test_ds_train_shape():
    import main
    info = {"features": {"observation.images.top": {"dtype": "video", "shape": [480, 640, 3],
                                                    "names": ["height", "width", "channels"]},
                         "observation.images.wrist": {"dtype": "video", "shape": [240, 320, 3]},
                         "observation.state": {"dtype": "float32", "shape": [6]},
                         "action": {"dtype": "float32", "shape": [6]}}}
    assert main.ds_train_shape(info) == (2, 6, (480, 640))
    assert main.ds_train_shape({}) == (0, 0, None)


def test_fmt_hours():
    assert B.fmt_hours(0.001) == "≈ 1 min"
    assert B.fmt_hours(0.5) == "≈ 30 min"
    assert B.fmt_hours(2.25) == "≈ 2.2 h"


def test_train_check_api_returns_estimate(client, main_mod, monkeypatch):
    ds = main_mod.DATA_ROOT / "bench_ds"
    (ds / "meta").mkdir(parents=True, exist_ok=True)
    (ds / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "so101_follower", "fps": 30, "total_episodes": 1,
        "features": {"observation.images.top": {"dtype": "video", "shape": [480, 640, 3],
                                                "names": ["height", "width", "channels"]},
                     "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3],
                                                  "names": ["height", "width", "channels"]},
                     "observation.state": {"dtype": "float32", "shape": [6]},
                     "action": {"dtype": "float32", "shape": [6]}}}), encoding="utf-8")
    monkeypatch.setattr(main_mod, "local_cuda", lambda refresh=False: dict(RTX5090))
    monkeypatch.setattr(main_mod, "policy_train_args", lambda pol, root, opts: ([], "", []))
    d = client.get("/api/train/check", params={"dataset": "bench_ds", "policy": "act", "batch": "x", "steps": "40000"}).json()
    assert d["estimate"]["mem_gb"] == 3.68 and d["estimate"]["step_s"] == 0.101      # 잘못된 배치는 8 로
    assert "40000 step" in d["estimate"]["text"]
    d = client.get("/api/train/check", params={"dataset": "bench_ds", "policy": "act", "target": "a10g-small"}).json()
    assert d["estimate"] is None
