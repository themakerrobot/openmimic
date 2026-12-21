"""허브 업로드 뒷정리와 ACT2 정책 플러그인."""
import pytest

import openmimic_hub as H


def test_push_drops_files_missing_locally(tmp_path, monkeypatch):
    """같은 이름 저장소에 올릴 때, 이 기기에 없는 예전 데이터 파일은 지웁니다 (README 등 바깥 파일은 둠)."""
    import huggingface_hub as hh
    root = tmp_path / "ds"
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000/file-000.parquet").write_text("x")
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text("{}")
    deleted = []

    class Api:
        def list_repo_files(self, repo, repo_type=None):
            return ["README.md", ".gitattributes", "meta/info.json", "data/chunk-000/file-000.parquet",
                    "data/chunk-000/file-001.parquet", "videos/top/chunk-000/file-001.mp4"]

        def create_commit(self, repo, repo_type=None, operations=(), commit_message=""):
            deleted.extend(o.path_in_repo for o in operations)

    monkeypatch.setattr(hh, "HfApi", Api)
    H._drop_stale(root, "u/ds")
    assert deleted == ["data/chunk-000/file-001.parquet", "videos/top/chunk-000/file-001.mp4"]


def test_act2_dinov2_fallback_matches_hub_weights(monkeypatch):
    """인터넷 없이 만든 DINOv2 백본도 Hub 가중치(518 해상도, 위치 임베딩 1370개)를 그대로 받을 수 있어야 합니다."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    import lerobot_policy_act2.modeling_act2 as A2

    hub = tr.Dinov2Model(tr.Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                         patch_size=14, image_size=518))
    monkeypatch.setattr(A2, "DINOV2_LOCAL_ONLY", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cls = next(v for k, v in vars(A2).items() if isinstance(v, type) and "Dino" in k)

    class Cfg:
        vision_backbone = "dinov2_small"
        dinov2_pretrained_path = "facebook/dinov2-small"
        image_size = 224
        freeze_backbone = True

    bb = cls(Cfg())
    bb.model.load_state_dict(hub.state_dict(), strict=True)
    assert tuple(bb.model.embeddings.position_embeddings.shape)[1] == 1370
    out = bb.model(pixel_values=torch.zeros(1, 3, 224, 224))
    assert tuple(out.last_hidden_state.shape) == (1, 257, 384)

    class NoBackbone(Cfg):
        dinov2_pretrained_path = None

    assert tuple(cls(NoBackbone()).model.embeddings.position_embeddings.shape)[1] == 257
