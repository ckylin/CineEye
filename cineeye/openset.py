"""DINOv2 开放集判断：用自监督特征做「这张图是否在片库里」的独立判据。

为什么不能只靠现有图库相似度
--------------------------
现有 /identify 的图库编码器是从 97 部电影微调出来的 ResNet50，天然偏向训练分布：
库内帧相似度很高，但库外剧照也会拿到"看起来不错"的 top1。此前用候选分离度
（top1 − mean(top2..5)）+ logistic 校准缓解了一部分，但特征本身仍带类别偏置。

DINOv2 是冻结的自监督视觉主干，没有在片库类别上训练，擅长判断"画面内容是否
出现过"：用同一批库内帧建立 DINOv2 向量索引，查询时取 top1 相似度与候选分离度，
再单独标定阈值。它与 ResNet50 图库通道互补，作为第二道开放集闸门。

设计约束
--------
1. 可选依赖：只有启用 openset 时才 import transformers，未安装/权重缺失时
   Identifier 自动降级为原有 ResNet50 拒识，不影响服务启动；
2. 模型本地化：默认从 openset.dino.model_dir 加载（HuggingFace 目录结构：
   config.json / preprocessor_config.json / model.safetensors），避免运行时联网；
3. 索引与图库解耦：向量、元数据、指纹放在 openset.dino.index_dir，不改写现有
   outputs/gallery_v3，旧索引/模型完全兼容；
4. 判断口径与现有 _calibrated 一致：top1 相似度 + separation，可用 logistic
   系数校准；DINOv2 top1 极高时也可直通，避免校准分布漂移误拒真命中。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import ROOT, get_value, path as cfg_path
from .utils import ensure_dir, get_logger, imread_unicode

log = get_logger("cineeye.openset")


def _resolve_path(value: str | Path | None, default: str | Path = "") -> Path:
    """把配置路径解析为绝对路径：相对路径以项目根目录为基准。"""
    p = Path(value or default)
    if not p.is_absolute():
        p = ROOT / p
    return p


class DINOv2Encoder:
    """冻结的 DINOv2 图片编码器，输出 L2 归一化的 CLS 向量。

    依赖 transformers 的 Dinov2Model；模型目录可以是本地路径，也可以是
    HuggingFace repo id（后者需要联网，不推荐在生产环境使用）。
    """

    def __init__(self, cfg: dict | None = None, *, device: Any = None):
        cfg = cfg or {}
        model_ref = str(get_value(cfg, "openset.dino.model_dir", "") or "facebook/dinov2-small")
        self.model_ref = model_ref
        self.batch_size = max(1, int(get_value(cfg, "openset.dino.batch_size", 64)))
        self.feature = str(get_value(cfg, "openset.dino.feature", "cls")).lower()
        if self.feature not in ("cls", "mean"):
            raise ValueError(f"openset.dino.feature 只能是 cls/mean，收到 {self.feature!r}")
        self.device = str(device or get_value(cfg, "train.device", "auto"))

        try:
            from transformers import AutoImageProcessor, Dinov2Model
            import torch
        except ImportError as exc:  # pragma: no cover - 取决于部署环境
            raise RuntimeError("DINOv2 需要 transformers；pip install transformers") from exc

        self._torch = torch
        # 本地目录优先；不存在时交给 transformers/hf hub 解析（config 里应填绝对路径）
        local = _resolve_path(model_ref)
        source = str(local) if local.exists() else model_ref
        self.processor = AutoImageProcessor.from_pretrained(source)
        self.model = Dinov2Model.from_pretrained(source)
        self.model.eval()
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.feature_dim = int(self.model.config.hidden_size)
        self.model_name = Path(model_ref).name if local.exists() else model_ref
        # bf16 在 Ampere+ 稳定且快；老卡/CPU 回退 fp32，避免数值溢出
        self.amp_dtype = None
        if str(self.device).startswith("cuda"):
            major = torch.cuda.get_device_capability()[0]
            self.amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        log.info("DINOv2 编码器就绪：%s / %s / %d 维 / %s",
                 self.model_name, self.feature, self.feature_dim, self.device)

    def encode(self, images: list[np.ndarray], *, is_bgr: bool = True) -> np.ndarray:
        """把 BGR 图片列表编码成 (N, D) L2 归一化向量。"""
        torch = self._torch
        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        if not images:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        outs: list[np.ndarray] = []
        for start in range(0, len(images), self.batch_size):
            batch = []
            for img in images[start:start + self.batch_size]:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if is_bgr else img
                batch.append(rgb)
            inputs = self.processor(images=batch, return_tensors="pt")
            pv = inputs["pixel_values"].to(self.device)
            with torch.no_grad():
                if self.amp_dtype is not None:
                    with torch.autocast("cuda", dtype=self.amp_dtype):
                        hidden = self.model(pixel_values=pv).last_hidden_state
                else:
                    hidden = self.model(pixel_values=pv).last_hidden_state
                # cls = 分类 token（全局摘要）；mean = patch token 均值，
                # DINOv2 近邻检索常用后者，对取景差异更稳，稍后实测对比。
                feat = hidden[:, 0] if self.feature == "cls" else hidden[:, 1:].mean(dim=1)
            arr = feat.float().cpu().numpy().astype(np.float32)
            outs.append(arr)
        X = np.concatenate(outs, axis=0)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X / norms

    def encode_paths(self, paths: list[str | Path]) -> tuple[np.ndarray, list[int]]:
        """流式按路径编码，返回 (features, valid_indices)。

        读不出的图片跳过并返回其原始下标，便于上层同步过滤元数据，避免
        向量行号与 meta.json 错位（与 gallery/encoder.py 的流式策略一致）。
        """
        out: list[np.ndarray] = []
        valid: list[int] = []
        buf: list[np.ndarray] = []
        idx: list[int] = []
        for i, raw in enumerate(paths):
            p = Path(raw)
            if not p.is_absolute() and not p.exists():
                p = ROOT / p
            img = imread_unicode(p)
            if img is None:
                log.warning("DINOv2 跳过无法读取的图片：%s", p)
                continue
            buf.append(img)
            idx.append(i)
            if len(buf) >= self.batch_size:
                out.append(self.encode(buf))
                valid.extend(idx)
                buf, idx = [], []
        if buf:
            out.append(self.encode(buf))
            valid.extend(idx)
        if not out:
            return np.zeros((0, self.feature_dim), dtype=np.float32), []
        return np.concatenate(out, axis=0), valid

    def fingerprint(self) -> str:
        """模型/分辨率/维度指纹；变化时索引必须重建。"""
        size = getattr(self.processor, "size", {}) or {}
        h = size.get("height") or size.get("shortest_edge") or 0
        raw = f"{self.model_ref}:{self.feature}:{self.feature_dim}:{h}".encode()
        return hashlib.md5(raw).hexdigest()[:12]


class DINOv2OpenSet:
    """DINOv2 图库索引 + 开放集判据。

    索引文件（位于 openset.dino.index_dir）：
        dino_embeddings.npy   (N, D) float32，行已 L2 归一化
        dino_meta.json        与图库 meta.json 同结构的 [{movie_id, kind, path}]
        dino_index.meta.json  指纹/尺寸/更新时间
    """

    def __init__(self, cfg: dict | None = None, *, device: Any = None,
                 encoder: DINOv2Encoder | None = None):
        cfg = cfg or {}
        self.cfg = cfg
        self.device = device
        self.enabled = bool(get_value(cfg, "openset.enabled", False))
        self.reject_unknown = bool(get_value(cfg, "openset.reject_unknown", True))
        self.min_calibrated = float(get_value(cfg, "openset.min_calibrated", 0.5))
        self.accept_top1 = float(get_value(cfg, "openset.accept_top1", 0.0))
        self.dir = _resolve_path(get_value(cfg, "openset.dino.index_dir", "outputs/dino_openset"))
        ensure_dir(self.dir)
        self.emb_path = self.dir / "dino_embeddings.npy"
        self.meta_path = self.dir / "dino_meta.json"
        self.info_path = self.dir / "dino_index.meta.json"
        self.encoder = encoder
        self.X: np.ndarray | None = None
        self.meta: list[dict[str, Any]] = []
        self._path_norm: np.ndarray | None = None
        self._fp_checked = False  # 指纹只校验一次，避免每次取编码器都告警一遍
        self.calib: dict | None = None
        calib_path = get_value(cfg, "openset.calibration_file", "")
        if calib_path:
            cp = _resolve_path(calib_path)
            if cp.exists():
                try:
                    self.calib = json.loads(cp.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:  # noqa: BLE001
                    log.warning("DINOv2 标定文件读取失败，跳过：%s", exc)
        self._load()

    # ---------------------------------------------------------------- 索引
    def _load(self) -> None:
        """加载 DINOv2 索引，并校验「向量行数 = 元数据条数」。

        与 ResNet 图库索引同一口径：两个文件必须成对且逐行对应。旧实现只要
        文件存在就 load，一旦重建被中断或手工替换了其中一个文件，检索时
        self.meta[j] 会指向另一张图，表现为「判定能过但报出的片子不对」，
        且全程无报错。这里直接 fail fast，让运维重建，而不是静默错位。
        """
        has_emb, has_meta = self.emb_path.exists(), self.meta_path.exists()
        if has_emb and has_meta:
            X = np.load(self.emb_path).astype(np.float32)
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if X.ndim != 2:
                raise ValueError(f"DINOv2 索引损坏：dino_embeddings.npy 应为二维矩阵，实际 shape={X.shape}")
            if X.shape[0] != len(meta):
                raise ValueError(
                    f"DINOv2 索引损坏：dino_embeddings.npy 有 {X.shape[0]} 行，"
                    f"dino_meta.json 有 {len(meta)} 条；两者必须一一对应。"
                    "请重建索引（scripts/12_build_gallery.py --rebuild --with-dino）"
                )
            self.X, self.meta = X, meta
            self._path_norm = None
            self._check_fingerprint()
            log.info("DINOv2 索引已加载：%d 张 / %d 维", len(self.meta), self.X.shape[1])
        else:
            if has_emb != has_meta:
                log.warning("DINOv2 索引文件缺一半（dino_embeddings.npy / dino_meta.json），"
                            "按空索引处理，请重建")
            log.info("DINOv2 索引为空，等待构建")

    def _fingerprint_matches(self, enc: DINOv2Encoder) -> bool:
        """索引自述文件的指纹是否与给定编码器一致；读不到一律按「不一致」处理。"""
        info_path = getattr(self, "info_path", None)
        fp = getattr(enc, "fingerprint", None)
        if info_path is None or not callable(fp) or not info_path.exists():
            return False
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        saved = info.get("fingerprint")
        return bool(saved) and saved != "unknown" and saved == fp()

    def _check_fingerprint(self) -> None:
        """比对索引指纹与当前编码器，提示两套索引是否同源。

        换了 DINOv2 模型目录、或把 openset.dino.feature 从 cls 改成 mean，
        向量空间就变了，旧索引与新查询向量不可比——表现为开放集判定整体
        偏保守或偏宽松，但不会有任何异常。默认只告警（重建 14 万张要时间，
        且服务还能用）；设 CINEYE_STRICT_INDEX=1 时直接抛错。
        """
        info_path = getattr(self, "info_path", None)
        if self.encoder is None or info_path is None or not info_path.exists():
            return
        self._fp_checked = True
        if self._fingerprint_matches(self.encoder):
            return
        fp = getattr(self.encoder, "fingerprint", None)
        if not callable(fp):  # 手工装配的编码器（测试/第三方）不参与指纹校验
            return
        try:
            saved = json.loads(info_path.read_text(encoding="utf-8")).get("fingerprint")
        except (OSError, ValueError):
            saved = None
        msg = (f"DINOv2 索引指纹 {saved or '缺失'} 与当前编码器 {fp()} 不一致，"
               "请重建索引（scripts/12_build_gallery.py --rebuild --with-dino）")
        if os.environ.get("CINEYE_STRICT_INDEX", "").lower() in {"1", "true", "yes"}:
            raise ValueError(msg)
        log.warning(msg)

    def _ensure_encoder(self, *, strict: bool = True) -> DINOv2Encoder:
        """取编码器；首次取到时补做指纹校验。

        服务里的 DINOv2OpenSet 是惰性构造的（encoder=None），_load 阶段没有
        编码器可比指纹，只能推迟到这里。strict=False 供重建路径使用——重建
        本来就要换掉旧向量，此时因指纹不一致抛错会让索引无法自愈。
        """
        if self.encoder is None:
            self.encoder = DINOv2Encoder(cfg=self.cfg, device=self.device if hasattr(self, "device") else None)
        if strict and not getattr(self, "_fp_checked", False):
            self._check_fingerprint()
        return self.encoder

    @staticmethod
    def _records_key(records: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
        """把记录列表归一成 (movie_id, kind, path) 集合，用于判断索引是否过期。"""
        return {
            (str(r["movie_id"]), str(r.get("kind") or "frame"), str(r["path"]))
            for r in records
        }

    def build(self, records: list[dict[str, Any]], *, force: bool = False) -> int:
        """构建/同步 DINOv2 索引；返回写入图片数。

        这个方法被设计成**幂等同步**而不是一次性写入：DINO 侧没有增量能力
        （向量空间与 ResNet 无关，无法只追加新增行），所以只要图库的记录集合
        或编码器指纹与现有索引不一致，就整体重编码；两者都一致时直接跳过，
        让 `12_build_gallery.py --with-dino` 可以无脑重复执行。

        Args:
            records: 与 ResNet 图库索引同源的 [{movie_id, kind, path}, ...]。
            force: 无条件全量重编码（--rebuild 显式要求时用）。

        Returns:
            最终索引中的图片数（0 表示记录为空或全部图片都读不出）。
        """
        if not records:
            log.warning("DINOv2 索引构建：记录为空，跳过")
            return 0

        if not force and self.X is not None and len(self.meta) > 0:
            if self._records_key(records) != self._records_key(self.meta):
                log.info("DINOv2 索引与图库记录不一致（索引 %d / 目标 %d），触发全量重建",
                         len(self.meta), len(records))
            else:
                enc = self._ensure_encoder(strict=False)
                if self._fingerprint_matches(enc):
                    log.info("DINOv2 索引已是最新（%d 张），跳过重建", len(self.meta))
                    return int(len(self.meta))
                log.info("DINOv2 索引指纹与当前编码器不一致，触发全量重建")

        enc = self._ensure_encoder(strict=False)
        paths = [r["path"] for r in records]
        X, valid = enc.encode_paths(paths)
        if not valid:
            log.warning("DINOv2 索引构建：%d 张图片全部读取失败，保留原索引", len(paths))
            return 0
        if len(valid) != len(records):
            # 读不出的图会让 DINO 与 ResNet 的行集合分叉，必须显式告知
            log.warning("DINOv2 编码跳过 %d 张无法读取的图片，索引将与图库记录不完全一致",
                        len(records) - len(valid))
        rows = [{
            "movie_id": str(records[i]["movie_id"]),
            "kind": str(records[i].get("kind", "frame")),
            "path": str(records[i]["path"]),
            "image_id": records[i].get("image_id"),
        } for i in valid]

        # 与 GalleryIndex._save 同款原子写：重建 14 万张要几分钟，中途被打断时
        # 不能留下「新向量 + 旧 meta」这种行号错位的组合
        tmp_emb = self.emb_path.with_name(self.emb_path.name + ".tmp")
        with tmp_emb.open("wb") as f:
            np.save(f, X.astype(np.float32))  # 传文件对象，避免 numpy 自动补 .npy 后缀
        os.replace(tmp_emb, self.emb_path)
        tmp_meta = self.meta_path.with_name(self.meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)
        tmp_info = self.info_path.with_name(self.info_path.name + ".tmp")
        tmp_info.write_text(json.dumps({
            "dim": int(X.shape[1]), "n": int(X.shape[0]),
            "fingerprint": enc.fingerprint(),
            "model": getattr(enc, "model_name", "unknown"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_info, self.info_path)  # 最后写自述文件，作为重建完成的标记

        self.X, self.meta = X, rows
        self._path_norm = None
        self._fp_checked = True  # 刚写的指纹就是当前的，无需再校验
        log.info("DINOv2 索引已构建：%d 张 / %d 维", len(rows), X.shape[1])
        return len(rows)

    def stats(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        if self.info_path.exists():
            try:
                info = json.loads(self.info_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {
            "enabled": self.enabled,
            "images": int(self.X.shape[0]) if self.X is not None else 0,
            "dim": int(self.X.shape[1]) if self.X is not None and self.X.ndim == 2 else 0,
            "movies": len({m["movie_id"] for m in self.meta}),
            "model": info.get("model"),
            "fingerprint": info.get("fingerprint"),
            "updated_at": info.get("updated_at"),
            "calibrated": self.calib is not None,
            "min_calibrated": self.min_calibrated,
            "accept_top1": self.accept_top1,
        }

    # ---------------------------------------------------------------- 判断
    def search(self, images: list[np.ndarray], *, top_k: int = 5,
               exclude_paths: set[str] | None = None,
               movie_mask: np.ndarray | None = None) -> list[tuple[str, float]]:
        """按电影聚合的 top-k [(movie_id, cosine_sim)]。

        exclude_paths / movie_mask 用于离线标定：分别排除查询帧自身与整部留出电影，
        避免自匹配让库内指标虚高。
        """
        if self.X is None or self.X.shape[0] == 0 or not images:
            return []
        enc = self._ensure_encoder()
        V = enc.encode(images)
        best = (V @ self.X.T).max(axis=0)  # 多视图取最大：与 ResNet 多裁剪口径一致
        if movie_mask is not None:
            if len(movie_mask) != len(best):
                raise ValueError(f"movie_mask 长度 {len(movie_mask)} 与索引 {len(best)} 不一致")
            best = np.where(movie_mask, best, -1.0)
        if exclude_paths:
            if self._path_norm is None:
                self._path_norm = np.array([
                    str(Path(m["path"]).resolve()).replace("\\", "/").lower() for m in self.meta
                ], dtype=object)
            hit = np.flatnonzero(np.isin(self._path_norm, list(exclude_paths)))
            if hit.size:
                best[hit] = -1.0
        # 不做全量排序（14 万行 argsort 本身就要 ~10ms）。只取高分小窗口，
        # 按 (分数降序, 行号升序) 排好再聚合；窗口内凑不够 top_k 部电影时
        # 成倍扩窗，最坏退化到全量——与全量稳定排序的结果一致。
        n = len(best)
        window = min(n, max(256, top_k * 20))
        while True:
            if window >= n:
                cand = np.arange(n, dtype=np.intp)
            else:
                cand = np.argpartition(-best, window - 1)[:window].astype(np.intp)
                boundary = float(best[cand].min())
                needed = int(np.count_nonzero(best >= boundary))
                if needed > window:  # 边界并列行被切在窗口外，整批纳入
                    window = min(n, max(needed, window * 2))
                    continue
            cand = cand[np.lexsort((cand, -best[cand]))]
            by_movie: dict[str, float] = {}
            need_more = True
            for j in cand:
                sim = float(best[j])
                if sim < 0:  # movie_mask / exclude_paths 屏蔽的行，降序后面只会更低
                    need_more = False
                    break
                mid = str(self.meta[int(j)]["movie_id"])
                if sim > by_movie.get(mid, -1.0):
                    by_movie[mid] = sim
                if len(by_movie) >= top_k:
                    kth = sorted(by_movie.values(), reverse=True)[top_k - 1]
                    if sim < kth:
                        need_more = False
                        break  # 后面的分数只会更低，无法挤进 top_k
            if need_more and window < n:
                window = min(n, window * 4)
                continue
            return sorted(by_movie.items(), key=lambda kv: -kv[1])[:top_k]

    def probability(self, top1: float, separation: float) -> float | None:
        """把 (top1, separation) 映射成库内概率；无标定文件时返回 None。"""
        if self.accept_top1 > 0 and top1 >= self.accept_top1:
            return 1.0
        if not self.calib:
            return None
        try:
            w = self.calib["coef"]
            z = float(w[0]) * top1 + float(w[1]) * separation + float(self.calib["intercept"])
            return 1.0 / (1.0 + math.exp(-z))
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    def judge(self, images: list[np.ndarray], *, exclude_paths: set[str] | None = None,
              movie_mask: np.ndarray | None = None) -> dict[str, Any]:
        """开放集判断结果：top1 / separation / calibrated_confidence / accepted。"""
        hits = self.search(images, exclude_paths=exclude_paths, movie_mask=movie_mask)
        if not hits:
            return {
                "backend": "dinov2", "available": self.X is not None,
                "top1_similarity": None, "top1_movie_id": None, "separation": None,
                "calibrated_confidence": None, "accepted": True,
            }
        sims = [s for _, s in hits[:5]]
        top1 = sims[0]
        sep = top1 - (sum(sims[1:]) / len(sims[1:])) if len(sims) > 1 else top1
        prob = self.probability(top1, sep)
        accepted = (prob is None) or (prob >= self.min_calibrated)
        return {
            "backend": "dinov2",
            "available": True,
            "model": getattr(self.encoder, "model_name", getattr(self, "dir", Path(".")).name)
                     if self.encoder else getattr(self, "dir", Path(".")).name,
            "top1_similarity": round(top1, 6),
            "top1_movie_id": hits[0][0],
            "separation": round(sep, 6),
            "calibrated_confidence": None if prob is None else round(prob, 4),
            "accepted": bool(accepted),
        }
