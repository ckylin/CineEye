"""统一识别的图库相似度门槛测试。

验证「identify.min_similarity」这条硬规则：低于门槛的候选不返回，
且展示的 similarity / confidence 不被分类器融合分覆盖。
用假图库和假分类器隔离模型，纯逻辑测试、秒级完成。
"""

import numpy as np
import pytest

from cineeye.config import load_config
from cineeye.identify import Identifier
from cineeye.openset import DINOv2OpenSet


class FakeGallery:
    """假图库：search_images 直接返回预置命中，不编码真实图片。"""

    def __init__(self, hits):
        self.hits = hits

    def search_images(self, images, **kwargs):
        # 返回深拷贝，避免测试间互相污染（融合会往 hit 里写字段）
        return [dict(h) for h in self.hits]


class FakeClassifier:
    """假分类器：给每个 movie_id 一个固定的高概率，验证它不会覆盖相似度。"""

    idx2label = {0: "movie_01", 1: "movie_02"}

    def _transform(self, img):
        import torch
        return torch.zeros(3, 4, 4)  # 真实 _transform 返回 tensor，供 torch.stack 使用

    def predict_proba(self, batch):
        # movie_01=0.9 / movie_02=0.1：若被融合，movie_02 的分数会被拉高
        return np.array([[0.9, 0.1]] * len(batch))


def make_identifier(cfg, hits, with_classifier=True):
    """绕过 __init__ 的模型加载，手工装配 Identifier 依赖。"""
    ident = Identifier.__new__(Identifier)
    ident.cfg = cfg
    ident.top_k = 5
    ident.min_similarity = float(cfg.get("identify", {}).get("min_similarity", 0.8))
    ident.fusion_rank_threshold = float(cfg.get("identify", {}).get("fusion_rank_threshold", 0.9))
    ident.fusion_sim_weight = float(cfg.get("identify", {}).get("fusion_sim_weight", 0.6))
    ident.min_confidence = float(cfg.get("identify", {}).get("min_confidence", 0.6))
    ident.query_multicrop = bool(cfg.get("identify", {}).get("query_multicrop", True))
    # 单测不带标定文件：prob 为 None，走「不做开集拒识」的分支
    ident.calib = None
    ident.min_calibrated = float(cfg.get("identify", {}).get("min_calibrated", 0.4))
    ident.reject_unknown = bool(cfg.get("identify", {}).get("reject_unknown", False))
    ident.accept_top1 = float(cfg.get("identify", {}).get("accept_top1", 0.0))
    ident.gallery = FakeGallery(hits)
    ident.classifier = FakeClassifier() if with_classifier else None
    ident.actors = None
    # _enrich 需要一个能返回档案的 store
    ident.store = type("FakeStore", (), {"get_movie": lambda self, mid: {}})()
    return ident


@pytest.fixture
def cfg():
    return load_config()


def test_min_similarity_filters_low_hits(cfg):
    """低于 0.8 的候选必须被丢弃，只有够像的留下来。"""
    hits = [
        {"movie_id": "movie_01", "similarity": 0.95, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.55, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
        {"movie_id": "movie_03", "similarity": 0.79, "kind": "frame", "matched_path": "c.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert [m["movie_id"] for m in out["matches"]] == ["movie_01"]


def test_similarity_not_overridden_by_classifier(cfg):
    """图库相似度 1.0 的原图不能被分类器拉低，融合分只作辅助字段。"""
    hits = [
        # movie_02 相似度只有 0.85，但分类器给它 0.1；movie_01 相似度 1.0
        {"movie_id": "movie_02", "similarity": 0.85, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
        {"movie_id": "movie_01", "similarity": 1.0, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    top = out["matches"][0]
    # 排序按图库相似度：1.0 的 movie_01 排第一，不再被分类器挤下去
    assert top["movie_id"] == "movie_01"
    assert top["confidence"] == pytest.approx(1.0)
    assert top["evidence"]["similarity"] == pytest.approx(1.0)
    # 融合分作为辅助证据保留，但绝不覆盖 similarity
    assert top["evidence"]["fused_score"] == pytest.approx(0.6 * 1.0 + 0.4 * 0.9)


def test_all_below_threshold_returns_empty(cfg):
    """全部低于门槛时 matches 为空——宁可不认，也不给低分乱猜。"""
    hits = [
        {"movie_id": "movie_01", "similarity": 0.5, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.6, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] == []


def test_threshold_zero_keeps_all(cfg):
    """门槛设为 0 可关闭过滤（向后兼容旧行为）。"""
    cfg["identify"]["min_similarity"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.5, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert len(out["matches"]) == 1


def test_mid_similarity_ranks_by_fusion(cfg):
    """剧照场景：候选相似度都在中低区间且接近时，按融合分排序而非图库相似度。

    对应真实问题：心灵捕手剧照对训练帧的相似度 0.747，低于爱在黎明破晓前的
    0.772；但分类器明确判给心灵捕手 0.19（其它≈0），融合分 0.525 居首。
    自适应排序应让心灵捕手排第一。
    """
    cfg["identify"]["min_similarity"] = 0.6
    hits = [
        # 图库相似度 movie_01 更高，但分类器给 movie_02 强信号
        {"movie_id": "movie_01", "similarity": 0.77, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.75, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier.predict_proba = lambda batch: np.array([[0.1, 0.9]] * len(batch))
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    #融合分: movie_01=0.6*0.77+0.4*0.1=0.502, movie_02=0.6*0.75+0.4*0.9=0.81
    assert out["matches"][0]["movie_id"] == "movie_02"


def test_high_similarity_still_ranks_by_gallery(cfg):
    """精确命中场景（相似度≥阈值）仍按图库相似度排序，不被分类器挤下去。"""
    cfg["identify"]["min_similarity"] = 0.6
    hits = [
        {"movie_id": "movie_01", "similarity": 1.0, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.85, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier.predict_proba = lambda batch: np.array([[0.1, 0.9]] * len(batch))
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"][0]["movie_id"] == "movie_01"


def test_confidence_is_monotonic_desc(cfg):
    """confidence 必须随列表倒序：它取的是排序分，而不是原始图库相似度。

    历史问题：列表按 fused_score 排，confidence 却恒为 similarity，
    前端看到的"置信度"顺序是乱的（0.82, 0.81, 0.81, 0.80...）。
    """
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.82, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.75, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    # 分类器偏爱 movie_02 → 融合排序把 movie_02 顶到第一
    ident.classifier.predict_proba = lambda batch: np.array([[0.05, 0.9]] * len(batch))
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    confs = [m["confidence"] for m in out["matches"]]
    assert out["matches"][0]["movie_id"] == "movie_02"
    assert confs == sorted(confs, reverse=True), f"confidence 未倒序：{confs}"


def test_min_confidence_drops_low_candidates(cfg):
    """排序分低于 min_confidence 的候选不返回（用户口径：>60% 才给）。"""
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.6
    hits = [
        {"movie_id": "movie_01", "similarity": 0.55, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.40, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier = None  # 无分类器时排序分=相似度，两者都低于 0.6
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] == []


def test_expand_views_covers_crops(cfg):
    """多裁剪视图：整图 + 中心 72%/50% + 左右各 62% 宽，共 5 个。"""
    ident = make_identifier(cfg, [])
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    views = ident._expand_views(img)
    assert len(views) == 5
    assert views[0].shape == img.shape
    assert views[1].shape[:2] == (129, 230)   # 0.72 倍中心裁
    assert views[2].shape[:2] == (90, 160)    # 0.50 倍中心裁
    for v in views[3:]:                       # 左右半幅
        assert v.shape[0] == 154              # 0.86 倍高
        assert v.shape[1] == 198              # 0.62 倍宽


def test_separation_uses_top1_minus_rest(cfg):
    """分离度 = top1 − mean(top2..5)，不含并列的其它候选之外的东西。"""
    ident = make_identifier(cfg, [])
    hits = [
        {"similarity": 0.95}, {"similarity": 0.80}, {"similarity": 0.78},
        {"similarity": 0.76}, {"similarity": 0.74},
    ]
    prob, sep = ident._calibrated(hits)
    assert prob is None                       # 无标定文件
    assert sep == pytest.approx(0.95 - (0.80 + 0.78 + 0.76 + 0.74) / 4, abs=1e-6)


def test_reject_unknown_when_low_separation(cfg):
    """库外图片：候选挤成一团（分离度极低）→ 标定概率低 → 拒识并给出原因。

    标定用一组刻意放大的系数，保证判定只看排序方向，不依赖真实训练值。
    """
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [  # 典型库外分布：0.81/0.80/0.79/0.79/0.78，几乎分不开
        {"movie_id": "movie_01", "similarity": 0.81, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.80, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
        {"movie_id": "movie_03", "similarity": 0.79, "kind": "frame", "matched_path": "c.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier = None
    ident.calib = {"coef": [20.0, 40.0], "intercept": -17.5}   # top1 与分离度都看重
    ident.min_calibrated = 0.5
    ident.reject_unknown = True
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] == []
    assert out["in_library"] is False
    assert out["reason"] == "not_in_library"
    assert out["calibrated_confidence"] < 0.5


def test_accept_in_library_when_well_separated(cfg):
    """库内图片：top1 明显甩开其余 → 标定概率高 → 正常返回。"""
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.96, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.80, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier = None
    ident.calib = {"coef": [20.0, 40.0], "intercept": -17.5}
    ident.min_calibrated = 0.5
    ident.reject_unknown = True
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] and out["matches"][0]["movie_id"] == "movie_01"
    assert out["in_library"] is True
    assert out["calibrated_confidence"] >= 0.5


def test_high_similarity_bypass_rejection(cfg):
    """高相似度直通：top1≥accept_top1 时即使标定概率低也判为库内。

    全帧图库实测 top1≥0.90 时库内 76.7% 达到、库外 0% 达到，
    比 logistic 概率更可靠；不受标定分布右移影响。
    """
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.93, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
        {"movie_id": "movie_02", "similarity": 0.88, "kind": "frame", "matched_path": "b.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits)
    ident.classifier = None
    ident.calib = {"coef": [20.0, 40.0], "intercept": -17.5}
    ident.min_calibrated = 0.9
    ident.reject_unknown = True
    ident.accept_top1 = 0.90
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] and out["matches"][0]["movie_id"] == "movie_01"
    assert out["in_library"] is True


# ---------------------------------------------------------------- DINOv2 开放集

class FakeDINOEncoder:
    """假 DINO 编码器：返回预置向量，不加载模型。"""

    def __init__(self, vec):
        self.vec = np.asarray(vec, dtype=np.float32)

    def encode(self, images, *, is_bgr=True):
        return np.tile(self.vec, (len(images), 1))


def make_dino_op(calib=None, accept_top1=0.0):
    """手工装配 DINOv2OpenSet 的索引状态，绕过模型加载。"""
    op = DINOv2OpenSet.__new__(DINOv2OpenSet)
    op.X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    op.meta = [
        {"movie_id": "movie_01", "kind": "frame", "path": "a.jpg"},
        {"movie_id": "movie_02", "kind": "frame", "path": "b.jpg"},
    ]
    op.encoder = FakeDINOEncoder([1.0, 0.0])
    op.calib = calib
    op.accept_top1 = accept_top1
    op.min_calibrated = 0.5
    op.reject_unknown = True
    return op


def test_dino_judge_reports_top1_and_probability(cfg):
    """DINOv2 判据：top1 / 分离度 / 标定概率与直通逻辑口径正确。"""
    op = make_dino_op(calib={"coef": [10.0, 10.0], "intercept": -8.0})
    j = op.judge([np.zeros((4, 4, 3), dtype=np.uint8)])
    assert j["backend"] == "dinov2"
    assert j["top1_movie_id"] == "movie_01"
    assert j["top1_similarity"] == pytest.approx(1.0)
    assert j["separation"] == pytest.approx(1.0)
    assert j["calibrated_confidence"] > 0.5
    assert j["accepted"] is True


def test_dino_accept_top1_bypasses_low_calibration(cfg):
    """高 DINO top1 直通：即使标定系数给出低概率也判库内。"""
    op = make_dino_op(calib={"coef": [-10.0, -10.0], "intercept": 8.0}, accept_top1=0.9)
    j = op.judge([np.zeros((4, 4, 3), dtype=np.uint8)])
    assert j["calibrated_confidence"] == 1.0
    assert j["accepted"] is True


def test_dino_rejection_clears_matches(cfg):
    """DINOv2 判库外时，即使图库通道给高分也清空 matches。"""
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.95, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits, with_classifier=False)
    ident.openset_enabled = True
    ident.openset_reject = True
    ident._openset = type("FakeOpenSet", (), {
        "judge": lambda self, images: {
            "backend": "dinov2", "accepted": False, "calibrated_confidence": 0.12,
            "separation": 0.01, "top1_similarity": 0.8, "top1_movie_id": "movie_02",
        }
    })()
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] == []
    assert out["in_library"] is False
    assert out["reason"] == "not_in_library"
    assert out["openset"]["accepted"] is False
    assert out["calibrated_confidence"] == pytest.approx(0.12)


def test_dino_rejection_does_not_block_gallery_bypass(cfg):
    """ResNet50 高相似度直通：DINOv2 判库外也不能把铁证命中拒掉。"""
    cfg["identify"]["min_similarity"] = 0.0
    cfg["identify"]["min_confidence"] = 0.0
    hits = [
        {"movie_id": "movie_01", "similarity": 0.95, "kind": "frame", "matched_path": "a.jpg", "n_evidence": 1},
    ]
    ident = make_identifier(cfg, hits, with_classifier=False)
    ident.accept_top1 = 0.9
    ident.openset_enabled = True
    ident.openset_reject = True
    ident._openset = type("FakeOpenSet", (), {
        "judge": lambda self, images: {
            "backend": "dinov2", "accepted": False, "calibrated_confidence": 0.1,
            "separation": 0.01, "top1_similarity": 0.7, "top1_movie_id": "movie_02",
        }
    })()
    out = ident.identify_images([np.zeros((4, 4, 3), dtype=np.uint8)], with_actors=False)
    assert out["matches"] and out["matches"][0]["movie_id"] == "movie_01"
    assert out["in_library"] is True
