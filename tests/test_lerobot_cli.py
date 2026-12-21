"""OpenMimic 이 만드는 lerobot-train · lerobot-rollout 인자를, 설치된 lerobot 의 파서에 그대로 통과시켜 봅니다.

인자 모양만 보는 검사로는 lerobot 이 옵션 이름을 바꾸거나 없앴을 때(예: 0.7 의 --wandb.* → --trackio.*) 알 수 없습니다.
학습·실행은 작업 프로세스에서 수십 초 뒤에야 죽으므로 여기서 미리 잡습니다.
"""
# `from __future__ import annotations` 를 쓰지 않습니다: parser.wrap 이 타입 주석에서 설정 클래스를 읽습니다.
import json
import sys
from dataclasses import dataclass

import numpy as np
import pytest

import lerobot.scripts.lerobot_rollout  # noqa: F401  (CLI 와 같게 로봇 · 카메라 설정 클래스를 등록)
import lerobot.scripts.lerobot_train  # noqa: F401  (CLI 와 같게 정책 설정 클래스를 등록)
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.robots import RobotConfig
from lerobot.rollout.configs import RolloutConfig
from lerobot.utils.import_utils import register_third_party_plugins

register_third_party_plugins()      # ACT2 정책 · 양팔 OMX 로봇/텔레오퍼레이터 플러그인


@parser.wrap()
def _parse_train(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
    return cfg


@parser.wrap()
def _parse_rollout(cfg: RolloutConfig) -> RolloutConfig:
    return cfg


JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """카메라 2대 · 관절 6 · 에피소드 2개짜리 실제 LeRobotDataset (v3.0, 영상)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = tmp_path_factory.mktemp("ds") / "cli_ds"
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
             "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}}
    for cam in ("top", "wrist"):
        feats[f"observation.images.{cam}"] = {"dtype": "video", "shape": (48, 64, 3),
                                              "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(repo_id="local/cli_ds", fps=30, root=root, robot_type="so101_follower",
                               features=feats, use_videos=True)
    rng = np.random.default_rng(0)
    for _ in range(2):
        for _ in range(10):
            s = rng.standard_normal(6).astype("float32")
            frame = {"observation.state": s, "action": s, "task": "pick"}
            for cam in ("top", "wrist"):
                frame[f"observation.images.{cam}"] = (rng.random((48, 64, 3)) * 255).astype("uint8")
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    return root


def _train_argv(main_mod, pol, root, opts, tmp_path):
    pargs, err, _ = main_mod.policy_train_args(pol, root, opts)
    assert not err, err
    # main.py api_train 과 같은 순서 · 같은 고정 인자
    return ["lerobot-train", "--dataset.repo_id=local/cli_ds", f"--dataset.root={root}", *pargs,
            f"--output_dir={tmp_path / 'out'}", "--steps=10", "--batch_size=2", "--num_workers=4",
            "--save_freq=10000", "--log_freq=50", "--policy.push_to_hub=false", "--policy.use_amp=true"]


LOCAL_CASES = [("act", []), ("act", ["nobb"]), ("act2", []), ("act2", ["aug", "interp", "flow", "nobb"]),
               ("diffusion", ["ddim"])]


@pytest.mark.parametrize(("pol", "opts"), LOCAL_CASES)
def test_train_argv_parses(main_mod, dataset, tmp_path, monkeypatch, pol, opts):
    argv = _train_argv(main_mod, pol, dataset, opts, tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    cfg = _parse_train()
    assert cfg.policy.type == pol
    assert cfg.steps == 10 and cfg.dataset.root == str(dataset)


def test_train_argv_dino_parses(main_mod, dataset, tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    argv = _train_argv(main_mod, "act2", dataset, ["dino", "nobb"], tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    assert _parse_train().policy.vision_backbone == "dinov2_small"


@pytest.mark.network
def test_train_argv_smolvla_parses(main_mod, dataset, tmp_path, monkeypatch):
    """--policy.path=lerobot/smolvla_base 는 Hub 에서 config.json 을 받습니다 (인터넷 필요)."""
    pytest.importorskip("transformers")
    argv = _train_argv(main_mod, "smolvla", dataset, [], tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    # conftest 의 HF_HUB_OFFLINE=1 은 huggingface_hub 가 import 때 상수로 읽어 둡니다 — 환경 변수만 지워서는 안 풀립니다
    import huggingface_hub.constants as hc
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(hc, "HF_HUB_OFFLINE", False)
    cfg = _parse_train()
    cfg._resolve_pretrained_from_cli()       # --policy.path 는 lerobot 이 validate() 에서 불러옵니다
    assert cfg.policy.type == "smolvla"
    assert set(cfg.rename_map.values()) <= {f"observation.images.camera{i}" for i in (1, 2, 3)}


def test_train_resume_argv_parses(main_mod, dataset, tmp_path, monkeypatch):
    """학습을 이어서 할 때의 인자 (main.py api_train_resume) — 저장된 train_config.json 을 읽습니다."""
    monkeypatch.setattr(sys, "argv", _train_argv(main_mod, "act", dataset, [], tmp_path))
    cfg = _parse_train()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    cfg.save_pretrained(ckpt)
    tc = ckpt / "train_config.json"
    monkeypatch.setattr(sys, "argv", ["lerobot-train", f"--config_path={tc}", "--resume=true", "--steps=20",
                                      f"--dataset.root={dataset}"])
    out = _parse_train()
    assert out.resume and out.steps == 20


# ---------------------------------------------------------------- 실행 (롤아웃)
ROBOT_SETUPS = {
    "so101_single": {"robot": "so101", "mode": "single"},
    "so101_bimanual": {"robot": "so101", "mode": "bimanual"},
    "omx_single": {"robot": "omx", "mode": "single"},
    "omx_bimanual": {"robot": "omx", "mode": "bimanual"},
}
CAM = {"index_or_path": 0, "width": 640, "height": 480, "fps": 30}


@pytest.fixture
def robot_setup(main_mod, request):
    """설정 파일을 기종·한팔/양팔로 바꾸고 main 의 파생 전역을 다시 만듭니다. 끝나면 원래대로."""
    f = main_mod.CONFIG_FILE
    before = f.read_bytes() if f.exists() else None
    spec = ROBOT_SETUPS[request.param]
    n = 2 if spec["mode"] == "bimanual" else 1
    arms = [{"follower_port": f"/dev/ttyACM{2 * i}", "leader_port": f"/dev/ttyACM{2 * i + 1}",
             "cameras": {"wrist": dict(CAM)}} for i in range(n)]
    cfg = dict(spec, arms=arms, cameras={"top": dict(CAM)}, max_relative_target=10)
    f.write_text(json.dumps(cfg), encoding="utf-8")
    main_mod._rebind(main_mod.load_config())
    yield request.param
    if before is None:
        f.unlink()
    else:
        f.write_bytes(before)
    main_mod._rebind(main_mod.load_config())


@pytest.fixture(scope="module")
def act_ckpt(tmp_path_factory):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    d = tmp_path_factory.mktemp("ckpt") / "pretrained_model"
    d.mkdir()
    cfg = ACTConfig(device="cpu", pretrained_backbone_weights=None)
    cfg.input_features = {"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                          "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 480, 640))}
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (6,))}
    cfg.save_pretrained(d)
    return d


@pytest.mark.parametrize("robot_setup", list(ROBOT_SETUPS), indirect=True)
def test_rollout_argv_parses(main_mod, robot_setup, act_ckpt, monkeypatch):
    import openmimic_rollout as R
    monkeypatch.setattr(main_mod.P, "resolve_serial_port", lambda p: p)
    monkeypatch.setattr(main_mod.P, "resolve_camera", lambda v: (v, None))
    # main.py api_rollout 의 _argv 와 같은 모양 (+ openmimic_rollout 이 떼어 내는 자체 옵션)
    argv = (["--openmimic.engine=torch", "--openmimic.run_dir=/nonexistent"] + [f"--policy.path={act_ckpt}"]
            + main_mod.robot_cli_args()
            + ["--strategy.type=base", "--duration=3", "--task=pick", f"--fps={main_mod.CFG['fps']}"])
    _, rest = R._pop_opts(argv, "--openmimic.")
    _, rest = R._pop_opts(rest, "--ov.")
    monkeypatch.setattr(sys, "argv", ["lerobot-rollout", *rest])
    cfg = _parse_rollout()
    # lerobot 은 so101_follower 를 so100_follower 와 같은 설정 클래스로 등록해 type 이 so100_follower 로 읽힙니다
    want = {"so101_single": {"so100_follower", "so101_follower"}, "so101_bimanual": {"bi_so_follower"},
            "omx_single": {"omx_follower"}, "omx_bimanual": {"bi_omx_follower"}}[robot_setup]
    assert cfg.robot.type in want
    if robot_setup.endswith("single"):
        assert cfg.robot.max_relative_target == 10.0
        assert set(cfg.robot.cameras) == {"top", "wrist"}
    else:
        assert cfg.robot.left_arm_config.max_relative_target == 10.0
        assert cfg.robot.right_arm_config.port == "/dev/ttyACM2"


def _parse_replay_cfg(main_mod, monkeypatch, argv):
    from lerobot.scripts.lerobot_replay import ReplayConfig
    got = {}

    @parser.wrap()
    def _p(cfg: ReplayConfig):
        got["cfg"] = cfg

    monkeypatch.setattr(sys, "argv", ["openmimic-replay", *argv])
    _p()
    return got["cfg"]


@pytest.mark.parametrize("robot_setup", list(ROBOT_SETUPS), indirect=True)
def test_replay_argv_parses(main_mod, robot_setup, dataset, monkeypatch):
    """api_replay 의 인자 — 카메라는 빼고(팔만), 데이터셋·에피소드를 lerobot ReplayConfig 가 받습니다."""
    import openmimic_rollout as R
    monkeypatch.setattr(main_mod.P, "resolve_serial_port", lambda p: p)
    monkeypatch.setattr(main_mod.P, "resolve_camera", lambda v: (v, None))
    argv = (["--openmimic.run_dir=/nonexistent", "--openmimic.mode=replay", "--openmimic.speed=0.5"]
            + main_mod.robot_cli_args(cameras=False)
            + ["--dataset.repo_id=local/cli_ds", f"--dataset.root={dataset}", "--dataset.episode=1"])
    lw, rest = R._pop_opts(argv, "--openmimic.")
    assert lw["mode"] == "replay"
    cfg = _parse_replay_cfg(main_mod, monkeypatch, rest)
    assert cfg.dataset.episode == 1 and str(cfg.dataset.root) == str(dataset)
    if robot_setup.endswith("single"):
        assert cfg.robot.cameras == {} and cfg.robot.max_relative_target == 10.0
    else:
        assert cfg.robot.cameras == {} and cfg.robot.left_arm_config.cameras == {}
        assert cfg.robot.right_arm_config.cameras == {}


@dataclass
class _RobotOnly:
    robot: RobotConfig


@parser.wrap()
def _parse_robot(cfg: _RobotOnly) -> _RobotOnly:
    return cfg


@pytest.mark.parametrize("robot_setup", ["so101_single", "omx_bimanual"], indirect=True)
def test_rollout_camera_rotation(main_mod, robot_setup, monkeypatch):
    """90° 회전 카메라는 lerobot 에 회전 뒤 크기(480x640)와 rotation=90 으로 넘어갑니다 — 카메라는 640x480 으로 열림."""
    from lerobot.cameras.configs import Cv2Rotation
    monkeypatch.setattr(main_mod.P, "resolve_serial_port", lambda p: p)
    monkeypatch.setattr(main_mod.P, "resolve_camera", lambda v: (v, None))
    monkeypatch.setitem(main_mod.CFG["cameras"]["top"], "rotation", 90)
    monkeypatch.setattr(sys, "argv", ["x", *main_mod.robot_cli_args()])
    top = _parse_robot().robot.cameras["top"]
    assert (top.width, top.height) == (480, 640)
    assert Cv2Rotation(top.rotation) == Cv2Rotation.ROTATE_90
    assert main_mod.cam_out_wh(main_mod.CFG["cameras"]["top"]) == (480, 640)


@pytest.mark.parametrize("task", ["pick: place", "집기 #1, 놓기", "[1, 2]", "yes", '"quoted"', "a\\b"])
def test_rollout_task_text_survives_parser(main_mod, act_ckpt, monkeypatch, task):
    """태스크 설명은 사람이 쓴 글입니다 — lerobot(draccus)은 값을 YAML 로 읽어 'a: b' 는 사전, 'yes' 는 참/거짓,
    '#' 뒤는 주석이 됩니다. main.cli_str 로 감싸 그대로 전달되는지 봅니다."""
    argv = ["x", f"--policy.path={act_ckpt}", "--robot.type=so101_follower", "--robot.port=/dev/null",
            "--robot.cameras={}", "--strategy.type=base", "--duration=3", "--fps=30",
            f"--task={main_mod.cli_str(task)}"]
    monkeypatch.setattr(sys, "argv", argv)
    assert _parse_rollout().task == task
