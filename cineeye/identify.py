"""统一识别服务：任意视觉线索 → 电影档案（多片名 / 演员 / 置信度）。

用途：面向 serve.py / CLI 的顶层门面——输入图片/视频/base64，输出带
    完整元数据（主片名/原名/别名/演员/年份/导演/海报）的识别结果。
被谁使用：serve.py（HTTP 接口）、CLI 命令。
依赖：gallery（开放集检索）、actors（演员识别）、metadata（档案库）、
    predict.Predictor（封闭集分类器，可选）。
运维要点（改这里之前必须知道的事）：
    1. 编排流程：图片/视频 → 抽帧 → 人脸检测与演员识别（可选）→
       图库向量检索（开放集）→ 封闭集分类器概率融合（帧类输入）→
       元数据库补全 → 统一结果结构。与原有 Predictor（封闭集帧分类）
       互补：Identifier 负责开放集与多类型输入；
    2. 返回门槛（identify.min_gallery_similarity，默认 0.8）：只返回**图库相似度
       ≥ 门槛**的候选，低于门槛的乱猜一律不返回；confidence 与排序都以图库
       相似度为准，做到"所见即所得"。旧版曾把 0.6*图库 + 0.4*分类器的融合分
       写回 similarity，导致训练原图（图库相似度 1.0）被分类器拉低到 0.62、
       甚至被相似度 0.87 的错误候选挤到第二名，表现为"训练图也认不出"。
       现在分类器融合分降级为辅助证据（evidence.fused_score /
       evidence.classifier_confidence），不再覆盖主分数与门槛；
    3. device 统一解析：构造时 resolve_device() 只解析一次，同时传给
       图库编码器与分类器——避免 GPU 机器上出现"图库走 CPU、分类器
       走 GPU"的设备割裂，也保证 serve.py 的 --device 参数全局生效；
    4. 分类器权重缺失只告警不失败（降级为纯图库检索），log 里会出现
       "分类器权重不可用"属正常现象；
    5. openset.enabled=true 时叠加 DINOv2 开放集判断（独立自监督特征 + 独立
       图库索引 + 独立标定）。它是与 ResNet50 图库拒识并列的第二道闸门：
       ResNet50 高相似度直通不受影响，其余模糊候选必须两路都通过才返回。
       依赖/索引缺失时自动降级，不影响原链路。
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .actors import ActorRecognizer
from .config import ROOT, get_value
from .data.extract_frames import sample_frames_from_video
from .device import resolve_device
from .gallery import GalleryIndex, ImageEncoder
from .metadata import MetaStore
from .openset import DINOv2OpenSet
from .predict import Predictor
from .utils import get_logger

log = get_logger("cineeye.identify")

# DINOv2 惰性加载锁：Identifier 本体是进程单例，但 HTTP 多线程会同时进来。
# 不加锁时多个请求各自加载 14 万帧 DINO 索引（约 215MB）+ transformers 模型，
# 显存/内存翻倍；模块级锁对所有实例生效，测试里手工 __new__ 的对象也适用。
_OPENSET_LOCK = threading.RLock()


class Identifier:
    """电影档案识别器：图库检索 + 演员识别 + 元数据丰富。

    编排者角色：自身不做模型推理，负责把图库索引、封闭集分类器、
    演员识别、元数据库四个组件的输出融合成统一结果。

    Args:
        cfg: 全局配置 dict；None 时加载默认配置。
        with_actors: 是否启用演员识别；None 按 cfg 的 actors.enabled。
        with_classifier: 是否加载封闭集分类器（权重缺失时自动降级跳过）。
        device: 显式设备字符串（如 "cuda"/"cpu"）；None 按 train.device
            自动解析一次，全局共用。
    """

    def __init__(self, cfg: dict | None = None, *, with_actors: bool | None = None,
                 with_classifier: bool = True, device: str | None = None):
        from .config import load_config

        self.cfg = cfg or load_config()
        # 统一解析一次设备，传给图库编码器与分类器，避免 GPU 机器上图库走 CPU、
        # 分类器走 GPU 的设备割裂；也保证 serve.py 的 --device 参数生效。
        self.device = resolve_device(
            str(device or get_value(self.cfg, "train.device", "auto")),
            int(get_value(self.cfg, "train.cpu_threads", 8)),
        )
        self.store = MetaStore(cfg=self.cfg)
        self.encoder = ImageEncoder(cfg=self.cfg, device=self.device)
        self.gallery = GalleryIndex(cfg=self.cfg, encoder=self.encoder)
        if with_actors is None:
            with_actors = bool(get_value(self.cfg, "actors.enabled", True))
        self.actors = ActorRecognizer(cfg=self.cfg, encoder=self.encoder, store=self.store) if with_actors else None
        self.top_k = int(get_value(self.cfg, "gallery.top_k", 5))
        # 图库相似度返回门槛：低于此值的候选不返回（默认 0.8，即 80%）。
        # 只作用于图库检索的 similarity，不受分类器融合影响；设 0 可关闭门槛。
        self.min_similarity = float(get_value(self.cfg, "identify.min_similarity", 0.8))
        # 自适应排序阈值：候选最高图库相似度 >= 此值视为「精确命中」（训练原图/同一帧），
        # 此时按图库相似度排序，避免分类器把相似度 1.0 的原图挤下去（历史用例）。
        # 低于此值说明都是中低相似度的近似画面（如剧照 vs 训练帧），区分度低，
        # 改用融合分排序，让在目标类别上训练过的分类器主导（新场景用例）。
        # 默认 0.9；设 1.01 可始终走融合排序，设 0 则始终按图库相似度（旧行为）。
        self.fusion_rank_threshold = float(get_value(self.cfg, "identify.fusion_rank_threshold", 0.9))
        # 融合分权重：fused = w_sim × 图库相似度 + (1-w_sim) × 分类器置信度。
        # 默认 0.6/0.4。图库扩容后检索更可靠，可上调 w_sim（如 0.7）压过分类器的噪声。
        self.fusion_sim_weight = float(get_value(self.cfg, "identify.fusion_sim_weight", 0.6))
        self.fusion_sim_weight = min(max(self.fusion_sim_weight, 0.0), 1.0)
        # 最终返回门槛：按「排序分」过滤，低于此值的候选不返回。
        # 与 min_similarity（图库相似度门槛）分工不同：
        # - min_similarity 在分类器介入前粗筛，只保证"画面有点像"；
        # - min_confidence 是排序分（精确命中=similarity，近似画面=fused_score）
        #   的最终门槛，保证"返回的每一条都够可信"。默认 0.6，设 0 关闭。
        self.min_confidence = float(get_value(self.cfg, "identify.min_confidence", 0.6))
        # 查询侧多裁剪：单图查询时把原图裁出若干局部视图一并检索、取最大相似度。
        # 剧照常是全景/远景而图库帧多为中近景，整图编码会被"户外/绿树/天空"
        # 这类大场景主导，人脸与服饰细节被平均掉。多裁剪等价于"在原图里找到
        # 与图库帧对齐的那块画面"，对取景差异鲁棒。默认开启。
        self.query_multicrop = bool(get_value(self.cfg, "identify.query_multicrop", True))
        # 开集拒识（「这张图可能根本不在片库里」）：
        # 图库检索是封闭集——库里只有 97 部时，任何图片都会被找到"最像的一部"，
        # 于是用户上传一部片库外电影的剧照，也会拿到 3 个看起来很有信心的错误结果。
        # 判别依据是**候选分离度**而不是绝对相似度：真命中时 top1 明显甩开其余候选，
        # 库外图片则是"一堆候选挤在一起"（实测 top1 相似度 0.945 vs 0.843 重叠严重，
        # 而 top1-mean(top2..5) 是 0.094 vs 0.014，几乎不重叠）。
        # calibration_file 里存 logistic 回归系数，把 (top1, 分离度) 映射成
        # 「这条结果正确的概率」，AUC≈0.97。没有标定文件时退化为仅返回分离度。
        self.calib: dict | None = None
        calib_path = get_value(self.cfg, "identify.calibration_file", "")
        if calib_path:
            cp = Path(str(calib_path))
            if not cp.is_absolute():
                cp = ROOT / cp
            if cp.exists():
                try:
                    self.calib = json.loads(cp.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:  # noqa: BLE001
                    log.warning("标定文件读取失败，跳过开集拒识：%s", exc)
        # 拒绝阈值：标定概率低于此值视为「不在片库」。0.40 是实测的操作点——
        # 库内图通过约 96%，库外图（留出 10 部片模拟）误通过约 49%，
        # 但对真正无关的画面（带水印的翻拍屏幕照）概率只有 0.31，能被挡住。
        self.min_calibrated = float(get_value(self.cfg, "identify.min_calibrated", 0.40))
        self.reject_unknown = bool(get_value(self.cfg, "identify.reject_unknown", False))
        # 高相似度直通阈值：top1 相似度 ≥ 此值时直接判为库内，不看标定概率。
        # 动机（全帧图库实测）：top1≥0.90 时库内通过 76.7%、库外误通过 0.0%，
        # 而 logistic 概率受整体分布右移影响会误拒高相似度的真命中。0=关闭。
        self.accept_top1 = float(get_value(self.cfg, "identify.accept_top1", 0.0))
        # DINOv2 开放集第二闸门：与 ResNet50 图库拒识独立，模糊候选需两路都通过。
        # 默认关闭；lazy 加载，未装 transformers / 没建索引都会自动降级。
        self.openset_enabled = bool(get_value(self.cfg, "openset.enabled", False))
        self.openset_reject = bool(get_value(self.cfg, "openset.reject_unknown", True))
        self._openset: DINOv2OpenSet | None = None
        # 封闭集分类器作为帧类图片的辅助证据（与图库检索互补）
        self.classifier = None
        if with_classifier:
            try:
                self.classifier = Predictor(cfg=self.cfg, device=self.device)
            except FileNotFoundError as exc:
                # 权重缺失只降级不失败：开放集图库检索依然可用
                log.warning("分类器权重不可用，仅用图库检索：%s", exc)

    # ---------------------------------------------------------------- 查询侧多裁剪
    def _expand_views(self, img: np.ndarray) -> list[np.ndarray]:
        """把一张查询图裁出若干局部视图，用于抵抗取景/景别差异。

        动机（实测）：同一场景的剧照（两人坐在草地上的全景）与训练帧（同场景
        近景特写）整图相似度只有 0.80，而另一部片的"校园公园"全景却有 0.82——
        因为整图编码被绿色草地/晴天这类大场景占据，人物细节被平均掉。
        裁出局部后各自检索、按电影取最大相似度，等于在查询图里寻找与图库帧
        对齐的那块画面，同场景的近景裁剪会明显胜出。

        Args:
            img: BGR ndarray。

        Returns:
            视图列表（含原图本身）：整图 + 中心 72%/50% + 左右各 62% 宽。
        """
        h, w = img.shape[:2]
        if h < 32 or w < 32:
            return [img]
        views = [img]
        for scale in (0.72, 0.50):
            ch, cw = int(h * scale), int(w * scale)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            views.append(np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw]))
        # 对话镜头常是"一人一半"，左右半幅单独成视图覆盖偏侧构图
        ch, cw = int(h * 0.86), int(w * 0.62)
        y0 = (h - ch) // 2
        views.append(np.ascontiguousarray(img[y0:y0 + ch, 0:cw]))
        views.append(np.ascontiguousarray(img[y0:y0 + ch, w - cw:w]))
        return views

    # ---------------------------------------------------------------- 排序
    def _rank_hits(self, hits: list[dict]) -> list[dict]:
        """自适应排序：精确命中走图库相似度，近似画面走融合分。

        背景（两种场景的最优排序相反，不能二选一）：
        - 训练原图/同一帧：图库相似度≈1.0 已是铁证，分类器受类别混淆影响可能给错
          （历史 bug：movie_01 原图相似度 1.0 却被分类器挤到第二），此时必须按
          similarity 排，否则破坏既有行为。
        - 剧照/截图 vs 训练帧：相似度普遍 0.7 上下且彼此接近（"两人拥抱"这类
          通用场景多部电影都像），图库区分度不够，而分类器在目标类别上训练过，
          判别力更强，此时按 fused_score（0.6×相似度 + 0.4×分类器）排更准。

        判据：取候选最高 similarity 与 fusion_rank_threshold 比较。
        排序所用的分数会写回 ``hit["rank_score"]``，并作为对外 ``confidence``
        （因此 confidence 一定随列表单调递减）；原始图库相似度仍在
        ``evidence.similarity``，融合分在 ``evidence.fused_score``。

        Args:
            hits: 已过门槛、已写入 fused_score（若有分类器）的候选列表，原地排序。

        Returns:
            排序后的 hits（同一个列表对象）。
        """
        if not hits:
            return hits
        top_sim = max(float(h.get("similarity") or 0.0) for h in hits)
        # 有精确命中候选 → 按图库相似度（保护历史用例）；否则按融合分。
        # 无分类器时 fused_score 不存在，回退按相似度。
        use_fusion = (top_sim < self.fusion_rank_threshold
                      and all("fused_score" in h for h in hits))
        if use_fusion:
            hits.sort(key=lambda d: (-float(d["fused_score"]), -float(d["similarity"])))
        else:
            hits.sort(key=lambda d: -float(d["similarity"]))
        # 把「实际用于排序的分数」写进 rank_score，供 confidence 与最终门槛使用。
        # 这样返回的 confidence 一定随列表单调递减（此前 confidence 恒为 similarity，
        # 而列表按 fused_score 排，导致前端看到的"置信度"顺序是乱的）。
        for h in hits:
            h["rank_score"] = round(float(h["fused_score"] if use_fusion else h["similarity"]), 6)
        return hits

    # ---------------------------------------------------------------- 开集判据
    def _calibrated(self, hits: list[dict]) -> tuple[float | None, float | None]:
        """把候选分布映射成「这条结果正确的概率」与候选分离度。

        为什么需要：图库检索是封闭集的，库里只有 N 部片时，任何图片都会被找到
        "最像的一部"。用户上传片库外电影的剧照，也会拿到几个看着很有信心的错误
        结果。要判断"是否在库内"，绝对相似度不可靠（实测库内 0.945 / 库外 0.843，
        重叠严重），**候选分离度**才可靠（0.094 / 0.014，几乎不重叠）。

        Args:
            hits: 已排序的候选（含 similarity）。

        Returns:
            ``(probability, separation)``。separation = top1 − mean(top2..5)；
            probability 由 ``identify.calibration_file`` 的 logistic 系数算出，
            无标定文件时为 None（此时只返回 separation，不做拒识）。
        """
        if not hits:
            return None, None
        sims = sorted((float(h.get("similarity") or 0.0) for h in hits), reverse=True)[:5]
        top1 = sims[0]
        sep = top1 - (sum(sims[1:]) / len(sims[1:])) if len(sims) > 1 else top1
        sep = round(sep, 6)
        # 高相似度直通：图库足够大时，top1≥0.90 的候选几乎必然是真命中
        # （实测库内 76.7% 达到、库外 0% 达到），比 logistic 概率更可靠。
        if self.accept_top1 > 0 and top1 >= self.accept_top1:
            return 1.0, sep
        if not self.calib:
            return None, sep
        try:
            w = self.calib["coef"]
            z = float(w[0]) * top1 + float(w[1]) * sep + float(self.calib["intercept"])
            return 1.0 / (1.0 + math.exp(-z)), sep
        except (KeyError, IndexError, TypeError, ValueError):
            return None, sep

    # ---------------------------------------------------------------- DINOv2 开放集
    def _get_openset(self) -> DINOv2OpenSet:
        """惰性构建 DINOv2 判据（模型 + 索引只在第一次识别时加载，并发安全）。"""
        if self._openset is None:
            with _OPENSET_LOCK:
                if self._openset is None:
                    self._openset = DINOv2OpenSet(cfg=self.cfg, device=self.device)
        return self._openset

    def _openset_judge(self, images: list[np.ndarray]) -> dict[str, Any] | None:
        """调用 DINOv2 开放集判据；任何依赖/索引异常都降级，不影响主识别流程。"""
        if not getattr(self, "openset_enabled", False) or not images:
            return None
        try:
            return self._get_openset().judge(images)
        except Exception as exc:  # noqa: BLE001
            log.warning("DINOv2 开放集判断不可用，已降级为原有拒识：%s", exc)
            self.openset_enabled = False
            return None

    def _finalize(self, hits: list[dict], k: int, prob: float | None, sep: float | None,
                  cls_scores: dict[str, float], openset: dict[str, Any] | None
                  ) -> tuple[list[dict[str, Any]], bool, float | None, float | None, str | None]:
        """统一做截断、双闸门拒识与结果组装（图片/视频共用）。

        组合规则（实测最优）：ResNet50 top1≥accept_top1 直接放行；否则必须
        ResNet50 图库 logistic 与 DINOv2 开放集判断同时通过。这样高置信命中
        不被 DINOv2 的类别无偏特征误拒，而模糊候选由 DINOv2 把关。
        实测（留出 10 部片）：库内通过 76.9%、库外误通过 1.0%；原单一
        ResNet50 规则库外误通过 89.5%。

        对外 calibrated_confidence 取两者较低值（保守口径），separation 优先
        展示 DINOv2 的分离度（开放集判据的原始特征）。
        """
        hits = hits[:k]
        gallery_reject = bool(getattr(self, "reject_unknown", False)
                              and prob is not None
                              and prob < float(getattr(self, "min_calibrated", 0.4)))
        dino_reject = bool(openset and openset.get("accepted") is False
                           and getattr(self, "openset_reject", True))
        # ResNet50 高相似度直通：这是经全帧图库验证的硬证据，不受第二闸门影响。
        top1 = max((float(h.get("similarity") or 0.0) for h in hits), default=0.0)
        accept_top1 = float(getattr(self, "accept_top1", 0.0) or 0.0)
        gallery_bypass = accept_top1 > 0 and top1 >= accept_top1
        if gallery_bypass:
            rejected = False
        elif openset and getattr(self, "openset_reject", True):
            # 模糊候选：两道闸门都必须通过（高相似度已经走 bypass）
            rejected = gallery_reject or dino_reject
        else:
            rejected = gallery_reject
        if rejected:
            hits = []
        matches = [self._enrich(h) for h in hits]
        for m in matches:
            m["evidence"]["classifier_confidence"] = cls_scores.get(m["movie_id"])

        dino_prob = None
        if openset:
            raw = openset.get("calibrated_confidence")
            dino_prob = None if raw is None else float(raw)
        candidates = [p for p in (prob, dino_prob) if p is not None]
        combined_prob = min(candidates) if candidates else None
        combined_sep = sep
        if openset and openset.get("separation") is not None:
            combined_sep = openset["separation"]
        reason = "not_in_library" if rejected else None
        return matches, rejected, combined_prob, combined_sep, reason

    # ---------------------------------------------------------------- 分类器证据
    def _classifier_scores(self, images: list[np.ndarray]) -> dict[str, float]:
        """用封闭集分类器给帧类图片打分，返回 {label: confidence}。

        分类器只在训练类别内有效，因此仅作为加权证据，不覆盖图库的开放集能力。

        Args:
            images: 帧类图片列表（BGR ndarray）。

        Returns:
            {movie_id_label: 平均概率}；分类器未加载或打分异常时返回空 dict
            （异常降级，不阻塞主流程）。
        """
        if self.classifier is None or not images:
            return {}
        try:
            tensors = [self.classifier._transform(img) for img in images]
            import torch
            probs = self.classifier.predict_proba(torch.stack(tensors))
            avg = probs.mean(axis=0)  # 多帧平均：降低单帧噪声对分类概率的影响
            return {self.classifier.idx2label[i]: float(avg[i]) for i in range(len(avg))}
        except Exception as exc:  # noqa: BLE001
            log.warning("分类器打分失败，跳过：%s", exc)
            return {}

    # ---------------------------------------------------------------- 丰富档案
    def _enrich(self, hit: dict[str, Any]) -> dict[str, Any]:
        """把图库检索的 movie_id 命中补全成完整电影档案。

        Args:
            hit: GalleryIndex 返回的单条命中。

        Returns:
            统一结果结构：含 title/original_title/aliases/year/director/
            cast/poster 及 evidence 证据块。
        """
        movie = self.store.get_movie(hit["movie_id"]) or {}
        aliases = movie.get("aliases") or []
        # confidence 用「排序分」而不是原始相似度：这样前端展示的置信度一定
        # 随列表倒序（旧版恒为 similarity，而列表按 fused_score 排，顺序看起来是乱的）。
        conf = hit.get("rank_score")
        if conf is None:
            conf = hit.get("fused_score")
        if conf is None:
            conf = hit.get("similarity", 0.0)
        # 找不到档案时 title 回退为 movie_id，保证结果结构始终可用
        return {
            "movie_id": hit["movie_id"],
            "confidence": conf,
            "title": movie.get("primary_title") or hit["movie_id"],
            "original_title": movie.get("original_title"),
            "aliases": [
                {"alias": a["alias"], "lang": a.get("lang"), "region": a.get("region"), "source": a.get("source")}
                for a in aliases
            ],
            "year": movie.get("year"),
            "director": movie.get("director"),
            "cast": movie.get("cast") or [],
            "poster": movie.get("poster_path"),
            "evidence": {
                "kind": hit.get("kind"),
                # similarity 恒为图库相似度（与返回门槛、前端展示同口径）
                "similarity": hit.get("similarity"),
                "matched_path": hit.get("matched_path"),
                "n_evidence": hit.get("n_evidence", 1),
                # 分类器融合分仅作辅助证据，不再覆盖上面的图库相似度
                "fused_score": hit.get("fused_score"),
            },
        }

    # ---------------------------------------------------------------- 主入口
    def identify_images(self, images: list[np.ndarray], *, kind: str | None = None,
                        top_k: int | None = None,                         aggregation: str | None = None,
                        with_actors: bool | None = True) -> dict[str, Any]:
        """图片列表识别主入口（编排流程见模块 docstring）。

        Args:
            images: BGR ndarray 列表（多图会聚合检索）。
            kind: 按 kind 过滤图库（None/poster/frame/...）。
            top_k: 返回候选电影数；None 用配置默认。
            aggregation: 多图聚合方式（mean/max/log_sum）；None 用配置。
            with_actors: 是否附带演员识别。

        Returns:
            {input_type, num_images, matches, actor, elapsed_ms}。
            matches 内每项为 _enrich 结构：``confidence`` 为排序分（随列表倒序，
            且 ≥ min_confidence）；``evidence.similarity`` 为原始图库相似度，
            ``evidence.fused_score`` / ``classifier_confidence`` 为辅助证据。
            全部候选低于门槛时 matches 为空数组。
        """
        t0 = time.time()
        k = top_k or self.top_k
        # 单图查询启用多裁剪：把原图裁出若干局部视图一起检索，按电影取最大相似度。
        # 剧照/截图的取景常与图库帧不同（全景 vs 近景），整图编码会被大场景主导。
        views = None
        if len(images) == 1 and getattr(self, "query_multicrop", True):
            views = self._expand_views(images[0])
        query = views if views else images
        # 多取 3 倍候选，融合分类器重排后再截断到 top_k，
        # 否则真候选可能排在融合前的 top_k 之外、没机会被捞回来
        hits = self.gallery.search_images(query, top_k=k * 3, kind=kind,
                                          aggregation="max" if views else aggregation)

        # 第一步：图库相似度硬门槛。低于 min_similarity 的候选直接丢弃，
        # 这一步在分类器介入之前完成，保证"返回的一定是画面够像的"。
        # 用 k*3 的召回面先筛，避免真候选恰好落在 top_k 边界外被误杀。
        hits = [h for h in hits if h["similarity"] >= self.min_similarity]

        # 第二步：分类器仅作为辅助证据记录，不再覆盖图库相似度、也不重排。
        # 旧版把融合分写回 similarity，会让相似度 1.0 的训练原图被分类器
        # 拉低到 0.62，出现"训练图也认不出"；现在相似度/排序/展示三者统一。
        cls_scores: dict[str, float] = {}
        if (kind in (None, "frame")) and self.classifier:
            # 分类器同样吃多裁剪视图做 TTA：取景差异被平均掉，置信度更稳
            cls_scores = self._classifier_scores(query)
            for hit in hits:
                c = cls_scores.get(hit["movie_id"])
                if c is not None:
                    hit["classifier_confidence"] = round(c, 6)
                    hit["fused_score"] = round(self.fusion_sim_weight * hit["similarity"] + (1 - self.fusion_sim_weight) * c, 6)

        # 第三步：自适应排序后截断（精确命中按图库相似度，近似画面按融合分）
        self._rank_hits(hits)
        # 第四步：最终置信度门槛。排序分低于 min_confidence 的一律不返回，
        # 保证"返回的每一条都够可信"，宁可不认也不给低分乱猜。
        min_conf = float(getattr(self, "min_confidence", 0.0) or 0.0)
        if min_conf > 0:
            hits = [h for h in hits if float(h.get("rank_score") or 0.0) >= min_conf]
        # 第五步：开集判据。ResNet50 候选分离度 + DINOv2 自监督特征双闸门；
        # 库外图片要么候选挤成一团，要么在 DINOv2 特征空间里找不到近邻，均拒识。
        prob, sep = self._calibrated(hits)
        openset = self._openset_judge(query)
        matches, rejected, combined_prob, combined_sep, reason = self._finalize(
            hits, k, prob, sep, cls_scores, openset
        )

        # 演员识别只看第一张图（海报/剧照通常主角在首图）
        actor_info = None
        if with_actors and self.actors and images:
            actor_info = self.actors.recognize_with_movies(images[0])

        return {
            "input_type": "images",
            "num_images": len(images),
            "matches": matches,
            # 开集判据（供前端区分「真命中」与「库里没有、只是挑了个最像的」）：
            # in_library 为 False 时 matches 一定为空，reason 说明原因。
            "in_library": None if combined_prob is None else (not rejected),
            "calibrated_confidence": None if combined_prob is None else round(combined_prob, 4),
            "separation": combined_sep,
            "reason": reason,
            "openset": openset,
            "actor": actor_info,
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    def identify_image(self, image: np.ndarray | str | Path, **kwargs) -> dict[str, Any]:
        """单张图片识别，支持直接传图片路径。

        Args:
            image: BGR ndarray 或图片路径（相对路径回退项目根解析）。
            **kwargs: 透传给 identify_images。

        Returns:
            与 identify_images 相同的结果结构。
        """
        if isinstance(image, (str, Path)):
            image = self.encoder.load_image(image)
        return self.identify_images([image], **kwargs)

    def identify_video(self, video_path: str | Path, *, num_frames: int = 16,
                       kind: str | None = "frame", top_k: int | None = None,
                       with_actors: bool = False) -> dict[str, Any]:
        """视频识别：均匀抽帧 → 多帧聚合检索 → 分类器融合 → 元数据补全。

        与 identify_images 的差异：kind 默认 "frame"（只比帧库）、
        演员识别默认关闭（抽帧多为远景，人脸太小不可靠）。

        Args:
            video_path: 视频文件路径（相对路径回退项目根解析）。
            num_frames: 抽帧数量。
            kind: 图库过滤类型，默认 "frame"。
            top_k: 返回候选电影数。
            with_actors: 是否对首帧做演员识别。

        Returns:
            {input_type, source, num_frames, matches, actor, elapsed_ms}。

        Raises:
            cv2 相关异常由 sample_frames_from_video 在文件不可读时抛出。
        """
        t0 = time.time()
        p = Path(video_path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        frames = sample_frames_from_video(p, num_frames)
        k = top_k or self.top_k
        # 与 identify_images 完全一致的策略：先按图库相似度过硬门槛，
        # 分类器记录辅助证据，最后自适应排序（精确命中按相似度，近似画面按融合分）截断。
        hits = self.gallery.search_images(frames, top_k=k * 3, kind=kind)
        hits = [h for h in hits if h["similarity"] >= self.min_similarity]
        cls_scores: dict[str, float] = {}
        if kind in (None, "frame") and self.classifier:
            cls_scores = self._classifier_scores(frames)
            for hit in hits:
                c = cls_scores.get(hit["movie_id"])
                if c is not None:
                    hit["classifier_confidence"] = round(c, 6)
                    hit["fused_score"] = round(self.fusion_sim_weight * hit["similarity"] + (1 - self.fusion_sim_weight) * c, 6)
        self._rank_hits(hits)
        # 与 identify_images 同一套最终门槛：排序分低于 min_confidence 的不返回
        min_conf = float(getattr(self, "min_confidence", 0.0) or 0.0)
        if min_conf > 0:
            hits = [h for h in hits if float(h.get("rank_score") or 0.0) >= min_conf]
        prob, sep = self._calibrated(hits)
        openset = self._openset_judge(frames)
        matches, rejected, combined_prob, combined_sep, reason = self._finalize(
            hits, k, prob, sep, cls_scores, openset
        )
        actor_info = None
        if with_actors and self.actors and frames:
            actor_info = self.actors.recognize_with_movies(frames[0])
        return {
            "input_type": "video",
            "source": str(p),
            "num_frames": len(frames),
            "matches": matches,
            "in_library": None if combined_prob is None else (not rejected),
            "calibrated_confidence": None if combined_prob is None else round(combined_prob, 4),
            "separation": combined_sep,
            "reason": reason,
            "openset": openset,
            "actor": actor_info,
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    # ---------------------------------------------------------------- 元数据检索
    def search_movies(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """按片名/别名（含多语言）搜索电影。

        Args:
            query: 查询片名（归一化 + 模糊匹配在 MetaStore.search 内完成）。
            top_k: 最多返回数。

        Returns:
            携带完整档案摘要的候选列表（含 matched_alias 命中依据）。
        """
        hits = self.store.search(query, top_k=top_k)
        out = []
        for h in hits:
            movie = self.store.get_movie(h["movie_id"]) or {}
            out.append({
                "movie_id": h["movie_id"],
                "score": h["score"],
                "matched_alias": h["matched_alias"],
                "title": movie.get("primary_title"),
                "original_title": movie.get("original_title"),
                "aliases": movie.get("aliases") or [],
                "year": movie.get("year"),
                "cast": movie.get("cast") or [],
            })
        return out

    def get_movie(self, movie_id: str) -> dict[str, Any] | None:
        """按 id 取完整电影档案（透传 MetaStore）。"""
        return self.store.get_movie(movie_id)

    def list_movies(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """分页列出电影档案（透传 MetaStore）。"""
        return self.store.list_movies(limit=limit, offset=offset)

    def get_actor(self, person_id: str) -> dict[str, Any] | None:
        """按 person_id 取演员档案及参演电影（透传 MetaStore）。"""
        return self.store.get_actor(person_id)

    def warmup(self) -> dict[str, Any]:
        """启动阶段预热惰性组件，避免首个识别请求超时。

        目前主要补 DINOv2 开放集：--with-identifier 以前只预热了图库/元数据/
        演员，DINOv2 的 transformers 模型 + 14 万帧索引仍要等第一次 /identify
        才加载，实测首请求耗时约 16 秒，客户端很容易判定为超时。
        预热失败只告警，不中断启动；首次请求会按 _openset_judge 的降级逻辑重试。

        Returns:
            预热状态摘要（不依赖 store/gallery，便于单测直接装配）。
        """
        enabled = bool(getattr(self, "openset_enabled", False))
        if enabled:
            try:
                self._get_openset()
                log.info("DINOv2 开放集已预热")
            except Exception as exc:  # noqa: BLE001
                log.warning("DINOv2 开放集预热失败，首次识别时重试：%s", exc)
        # 再做一次「空图」推理：CUDA 上下文、cuDNN/cuBLAS kernel 与 transformer
        # 首次 forward 的初始化都发生在第一次调用里，放到启动阶段可让首请求
        # 从约 3.9 秒降到几百毫秒。失败只告警，不影响服务可用性。
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            vec = self.encoder.encode([dummy])
            self.gallery.search(vec[0], top_k=1)
            if self.classifier is not None:
                import torch
                self.classifier.predict_proba(torch.stack([self.classifier._transform(dummy)]))
            if self._openset is not None:
                self._openset.judge([dummy])
        except Exception as exc:  # noqa: BLE001
            log.warning("推理链路预热失败（不影响服务启动）：%s", exc)
        return {"openset_enabled": enabled, "openset_preloaded": self._openset is not None}

    def status(self) -> dict[str, Any]:
        """健康检查/巡检信息：元数据、图库、开放集、演员、编码器与设备状态。

        Returns:
            供 serve.py /health 接口与运维脚本使用的状态 dict。
        """
        openset: dict[str, Any] = {"enabled": bool(getattr(self, "openset_enabled", False))}
        if self._openset is not None:
            openset.update(self._openset.stats())
        return {
            "meta": self.store.stats(),
            "gallery": self.gallery.stats(),
            "openset": openset,
            "actors_enabled": self.actors is not None,
            "encoder": f"{self.encoder.backbone_name}/{self.encoder.feature_dim}d",
            "device": str(self.device),
        }
