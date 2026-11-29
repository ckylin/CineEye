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
        if self.emb_path.exists() and self.meta_path.exists():
            self.X = np.load(self.emb_path).astype(np.float32)
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._path_norm = None
            log.info("DINOv2 索引已加载：%d 张 / %d 维", len(self.meta),
                     self.X.shape[1] if self.X.ndim == 2 else 0)
        else:
            log.info("DINOv2 索引为空，等待构建")

    def _ensure_encoder(self) -> DINOv2Encoder:
        if self.encoder is None:
            self.encoder = DINOv2Encoder(cfg=self.cfg, device=self.device if hasattr(self, "device") else None)
        return self.encoder

    def build(self, records: list[dict[str, Any]], *, force: bool = False) -> int:
        """从图库元数据构建 DINOv2 索引；返回写入图片数。"""
        if not force and self.X is not None and len(self.meta) > 0:
            return int(len(self.meta))
        enc = self._ensure_encoder()
        paths = [r["path"] for r in records]
        X, valid = enc.encode_paths(paths)
        if not valid:
            return 0
        rows = [{
            "movie_id": str(records[i]["movie_id"]),
            "kind": str(records[i].get("kind", "frame")),
            "path": str(records[i]["path"]),
            "image_id": records[i].get("image_id"),
        } for i in valid]
        np.save(self.emb_path, X.astype(np.float32))
        self.meta_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        self.info_path.write_text(json.dumps({
            "dim": int(X.shape[1]), "n": int(X.shape[0]),
            "fingerprint": enc.fingerprint(),
            "model": enc.model_name,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        self.X, self.meta = X, rows
        self._path_norm = None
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
        by_movie: dict[str, float] = {}
        for j in np.argsort(-best):
            sim = float(best[j])
            if sim < 0:
                break
            mid = str(self.meta[j]["movie_id"])
            if sim > by_movie.get(mid, -1.0):
                by_movie[mid] = sim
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
