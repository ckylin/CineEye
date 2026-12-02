"""安全加固 / 并发 / 检索等价性的回归测试（2026-12 优化）。

覆盖：
- 训练任务命令不再经过 shell，用户参数无法注入；task_id 唯一；
- 管理接口可选 token 鉴权、静态资源目录穿越、分页参数钳制；
- 惰性单例与 DINOv2 惰性加载在并发下只构造一次；
- 图库/DINO 索引加载一致性校验；
- 向量化检索与「逐行遍历」旧实现的结果完全一致（含并列分数、kind 过滤）。
"""
from __future__ import annotations

import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import cineeye.identify as identify
import cineeye.serve as serve
from cineeye.gallery.index import GalleryIndex
from cineeye.jobs import JobManager
from cineeye.openset import DINOv2OpenSet


class FakeHandler(serve.Handler):
    """不需要 socket 的 Handler：把响应写进内存，便于直接测路由分支。"""

    def __init__(self, path: str = "/", headers: dict | None = None):
        self.path = path
        self.headers = headers or {}
        self.wfile = io.BytesIO()
        self.sent_headers: dict[str, str] = {}
        self.code: int | None = None

    def send_response(self, code):
        self.code = code

    def send_header(self, key, value):
        self.sent_headers[key] = value

    def end_headers(self):
        pass


# ---------------------------------------------------------------- 命令执行安全
def test_build_cmd_returns_argv_lists_not_shell_string():
    """任务步骤始终是 argv list，_chain 不再拼 "&&" 命令串。"""
    jm = JobManager.__new__(JobManager)
    steps = jm._build_cmd("train_movie", {
        "epochs": 3, "sets": ["model.mode=finetune"], "config": "configs/default.yaml"})
    assert isinstance(steps, list) and len(steps) == 3
    assert all(isinstance(step, list) for step in steps)
    assert all(isinstance(arg, str) for step in steps for arg in step)
    assert steps[0][0] == sys.executable
    assert JobManager._chain(steps) is steps  # 不再返回字符串
    assert isinstance(jm._build_cmd("build_gallery", {}), list)


def test_train_payload_cannot_inject_shell():
    """恶意 --set 值只是 argv 里的一个普通元素，不会被 cmd/bash 解析。"""
    jm = JobManager.__new__(JobManager)
    evil = 'model.mode=finetune" && echo PWNED && "'
    steps = jm._build_cmd("build_gallery", {"sets": [evil]})
    assert isinstance(steps, list)
    assert evil in steps[0]                      # 值原样保留为单个参数
    assert not any(isinstance(s, str) and "&&" in s for s in steps[0] if s != evil)


def test_job_inherits_server_config_when_payload_omits_it():
    """后台任务未指定 config 时沿用服务端 --config，避免跑到另一份数据上。"""
    jm = JobManager.__new__(JobManager)
    jm.default_config = "C:/data/configs/train_v3.yaml"
    step = jm._build_cmd("build_gallery", {})[0]
    assert step[step.index("--config") + 1] == "C:/data/configs/train_v3.yaml"

    step = jm._build_cmd("build_gallery", {"config": "configs/gpu_finetune.yaml"})[0]
    assert step[step.index("--config") + 1] == "configs/gpu_finetune.yaml"


def test_train_movie_passes_config_to_every_step():
    """抽帧/清单两步也必须带 --config，否则会去默认 data/ 目录找视频。"""
    jm = JobManager.__new__(JobManager)
    jm.default_config = "C:/data/configs/train_v3.yaml"
    steps = jm._build_cmd("train_movie", {"epochs": 2})
    assert len(steps) == 3
    for step in steps:
        assert step[step.index("--config") + 1] == "C:/data/configs/train_v3.yaml"


def test_canceled_job_keeps_canceled_status(tmp_path):
    """取消后 _run 不得把状态覆盖成 failed（退出码非 0 不再代表失败）。"""
    jm = JobManager(db_path=tmp_path / "jobs.db")
    with jm._conn() as c:
        c.execute("INSERT INTO jobs (id,kind,status,payload,progress) "
                  "VALUES ('j1','refresh_derived','queued','{}',0)")
    jm._canceled.add("j1")          # 模拟排队期间已点取消
    jm._run("j1", "refresh_derived", {})
    with jm._conn() as c:
        row = c.execute("SELECT status FROM jobs WHERE id='j1'").fetchone()
    assert row["status"] == "canceled"


def test_validate_payload_rejects_bad_types():
    jm = JobManager.__new__(JobManager)
    jm._validate_payload({"sets": ["a.b=1"], "config": "c.yaml", "epochs": 10})
    with pytest.raises(ValueError, match="sets"):
        jm._validate_payload({"sets": ["ok", 123]})
    with pytest.raises(ValueError, match="config"):
        jm._validate_payload({"config": ["c.yaml"]})
    with pytest.raises(ValueError, match="epochs"):
        jm._validate_payload({"epochs": "abc"})
    with pytest.raises(ValueError, match="sets"):
        jm._validate_payload({"sets": ["a\x00b"]})
    with pytest.raises(ValueError, match="不支持"):
        jm.submit("rm -rf /", {})


def test_submit_ids_unique_within_same_second(tmp_path, monkeypatch):
    monkeypatch.setattr(JobManager, "_run", lambda self, *a, **kw: None)
    jm = JobManager(db_path=tmp_path / "jobs.db")
    ids = [jm.submit("refresh_derived", {}) for _ in range(5)]
    assert len(set(ids)) == 5
    jm.executor.shutdown(wait=False)


# ---------------------------------------------------------------- 鉴权 / 路径
def test_admin_token_guard(monkeypatch):
    monkeypatch.setattr(serve, "_ADMIN_TOKEN", "s3cret")

    class FakeStore:
        def list(self, **kwargs):
            return []

    monkeypatch.setattr(serve, "get_asset_store", lambda: FakeStore())

    blocked = FakeHandler("/admin/assets?limit=5")
    blocked.do_GET()
    assert blocked.code == 401

    allowed = FakeHandler("/admin/assets", {"X-CineEye-Token": "s3cret"})
    allowed.do_GET()
    assert allowed.code == 200

    bearer = FakeHandler("/admin/status", {"Authorization": "Bearer s3cret"})
    assert serve._admin_authorized(bearer.headers) is True
    assert serve._admin_authorized({"X-CineEye-Token": "wrong"}) is False
    assert serve._admin_authorized({}) is False

    monkeypatch.setattr(serve, "_ADMIN_TOKEN", "")
    assert serve._admin_authorized({}) is True  # 未配置时保持零配置兼容


def test_static_path_traversal_blocked(tmp_path, monkeypatch):
    """同前缀兄弟目录（static-evil）不能靠 startswith 蒙混过关。"""
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("FRONT_PAGE", encoding="utf-8")
    evil = tmp_path / "static-evil"
    evil.mkdir()
    (evil / "secret.txt").write_text("SECRET", encoding="utf-8")
    monkeypatch.setattr(serve, "_STATIC_DIR", static)

    h = FakeHandler()
    assert h._serve_static("/assets/../../static-evil/secret.txt") is True
    assert h.code == 403
    assert b"SECRET" not in h.wfile.getvalue()

    ok = FakeHandler()
    assert ok._serve_static("/") is True
    assert ok.code == 200 and b"FRONT_PAGE" in ok.wfile.getvalue()


def test_int_param_clamps_values():
    assert serve._int_param({"limit": ["-5"]}, "limit", 100, minimum=1, maximum=500) == 1
    assert serve._int_param({"limit": ["99999"]}, "limit", 100, minimum=1, maximum=500) == 500
    assert serve._int_param({}, "limit", 100, minimum=1, maximum=500) == 100
    with pytest.raises(ValueError, match="必须是整数"):
        serve._int_param({"limit": ["abc"]}, "limit", 100)


def test_identify_rejects_undecodable_image(tmp_path, monkeypatch):
    """文件存在但解码失败要 400，不能把 None 送进编码器变成含糊的 500。"""
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a real image")
    monkeypatch.setattr(serve, "_ALLOWED_ROOTS", [tmp_path.resolve()])
    monkeypatch.setattr(serve, "get_identifier", lambda: object())
    monkeypatch.setattr(serve, "imread_unicode", lambda path: None)
    with pytest.raises(ValueError, match="无法解码"):
        FakeHandler()._handle_identify({"image": str(broken)})


# ---------------------------------------------------------------- 并发单例
def test_identifier_singleton_under_concurrency(monkeypatch):
    created: list[int] = []

    class FakeIdentifier:
        def __init__(self, **kwargs):
            created.append(1)
            time.sleep(0.05)  # 放大竞态窗口

    monkeypatch.setattr(serve, "_IDENTIFIER", None)
    monkeypatch.setattr("cineeye.identify.Identifier", FakeIdentifier)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = [f.result() for f in [ex.submit(serve.get_identifier) for _ in range(8)]]
    assert len(created) == 1
    assert all(r is results[0] for r in results)


def test_asset_store_singleton_under_concurrency(monkeypatch):
    created: list[int] = []

    class FakeStore:
        def __init__(self, **kwargs):
            created.append(1)
            time.sleep(0.05)

    monkeypatch.setattr(serve, "_ASSET_STORE", None)
    monkeypatch.setattr(serve, "AssetStore", FakeStore)
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = [f.result() for f in [ex.submit(serve.get_asset_store) for _ in range(6)]]
    assert len(created) == 1
    assert all(r is results[0] for r in results)


def test_openset_lazy_load_is_thread_safe(monkeypatch):
    created: list[int] = []

    class FakeOpenSet:
        def __init__(self, **kwargs):
            created.append(1)
            time.sleep(0.05)

    monkeypatch.setattr(identify, "DINOv2OpenSet", FakeOpenSet)
    ident = identify.Identifier.__new__(identify.Identifier)
    ident.cfg, ident.device, ident._openset = {}, "cpu", None
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = [f.result() for f in [ex.submit(ident._get_openset) for _ in range(8)]]
    assert len(created) == 1
    assert all(r is results[0] for r in results)


def test_warmup_preloads_openset(monkeypatch):
    """--with-identifier 应把 DINOv2 也预热，避免首请求等十几秒。"""
    class FakeOpenSet:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(identify, "DINOv2OpenSet", FakeOpenSet)
    ident = identify.Identifier.__new__(identify.Identifier)
    ident.cfg, ident.device, ident._openset, ident.openset_enabled = {}, "cpu", None, True
    assert ident.warmup() == {"openset_enabled": True, "openset_preloaded": True}
    assert isinstance(ident._openset, FakeOpenSet)

    off = identify.Identifier.__new__(identify.Identifier)
    off.cfg, off.device, off._openset, off.openset_enabled = {}, "cpu", None, False
    assert off.warmup() == {"openset_enabled": False, "openset_preloaded": False}
    assert off._openset is None


# ---------------------------------------------------------------- 索引一致性
def test_gallery_index_rejects_row_mismatch(tmp_path):
    np.save(tmp_path / "embeddings.npy", np.ones((3, 4), dtype=np.float32))
    (tmp_path / "meta.json").write_text(
        json.dumps([{"movie_id": "m1"}, {"movie_id": "m2"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="一一对应"):
        GalleryIndex(cfg={}, gallery_dir=tmp_path)


def test_gallery_atomic_save_leaves_no_tmp(tmp_path):
    idx = GalleryIndex(cfg={}, gallery_dir=tmp_path)
    idx.X = np.ones((2, 4), dtype=np.float32)
    idx.meta = [{"movie_id": "m1", "kind": "frame", "path": "a.jpg"},
                {"movie_id": "m2", "kind": "frame", "path": "b.jpg"}]
    idx._save()
    assert (tmp_path / "embeddings.npy").exists()
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == idx.meta
    assert not list(tmp_path.glob("*.tmp"))
    again = GalleryIndex(cfg={}, gallery_dir=tmp_path)
    assert again.X.shape[0] == len(again.meta) == 2


# ---------------------------------------------------------------- 检索等价性
def _legacy_collect(meta, sims, k, kind, thr):
    """改动前的逐行遍历实现（oracle）。"""
    best = {}
    for i, sim in enumerate(sims):
        if float(sim) < thr:
            continue
        m = meta[i]
        if kind and m.get("kind") != kind:
            continue
        mid = m["movie_id"]
        cur = best.get(mid)
        if cur is None or sim > cur["similarity"]:
            best[mid] = {"movie_id": mid, "similarity": round(float(sim), 6),
                         "kind": m.get("kind"), "matched_path": m.get("path")}
    return sorted(best.values(), key=lambda d: -d["similarity"])[:k]


def _make_gallery(n: int = 4000, d: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    meta = [{"movie_id": f"m{int(rng.integers(0, 25))}",
             "kind": str(rng.choice(["frame", "poster"])),
             "path": f"p{i}.jpg"} for i in range(n)]
    idx = GalleryIndex.__new__(GalleryIndex)
    idx.X, idx.meta, idx.top_k, idx.min_sim = X, meta, 5, 0.0
    return idx, rng


def test_vectorized_search_matches_legacy():
    idx, rng = _make_gallery()
    q = rng.normal(size=idx.X.shape[1]).astype(np.float32)
    sims = idx.X @ (q / np.linalg.norm(q))
    sims[:150] = sims[150]  # 大量并列分数，专测 tie 口径
    for k, thr, kind in [(1, 0.0, None), (3, 0.0, None), (5, 0.2, None),
                         (15, 0.0, "frame"), (15, 0.1, "poster"), (50, -0.2, None)]:
        assert idx._collect(sims, top_k=k, kind=kind, thr=thr) == \
            _legacy_collect(idx.meta, sims, k, kind, thr)


def test_vectorized_search_fewer_movies_than_k():
    idx, rng = _make_gallery(n=200, d=16, seed=7)
    for m in idx.meta:
        m["movie_id"] = "only_one"
    q = rng.normal(size=16).astype(np.float32)
    sims = idx.X @ (q / np.linalg.norm(q))
    for thr in (0.0, 0.2, 0.9):
        assert idx._collect(sims, top_k=5, thr=thr) == \
            _legacy_collect(idx.meta, sims, 5, None, thr)


def test_dino_search_matches_full_sort():
    rng = np.random.default_rng(11)
    n, d = 2000, 16
    X = rng.normal(size=(n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    meta = [{"movie_id": f"m{i % 7}", "kind": "frame", "path": f"p{i}.jpg"}
            for i in range(n)]
    V = rng.normal(size=(3, d)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)

    op = DINOv2OpenSet.__new__(DINOv2OpenSet)
    op.X, op.meta, op._path_norm, op.dir = X, meta, None, Path(".")
    op.encoder = type("E", (), {"encode": lambda self, imgs: V[:len(imgs)],
                                "model_name": "fake"})()
    images = [np.zeros((2, 2, 3), np.uint8)] * 3
    hits = op.search(images, top_k=5)

    best = (V @ X.T).max(axis=0)
    expected: dict[str, float] = {}
    for j in np.argsort(-best, kind="stable"):
        sim = float(best[j])
        if sim < 0:
            break
        mid = str(meta[j]["movie_id"])
        if sim > expected.get(mid, -1.0):
            expected[mid] = sim
        if len(expected) >= 5:
            kth = sorted(expected.values(), reverse=True)[4]
            if sim < kth:
                break
    assert hits == sorted(expected.items(), key=lambda kv: -kv[1])[:5]


# ---------------------------------------------------------------- 路径 / CORS / 严格指纹
def test_resolve_path_blocks_outside_roots(tmp_path, monkeypatch):
    """path 入参不能借服务权限读取任意本机文件。"""
    inside = tmp_path / "ok.jpg"
    inside.write_bytes(b"x")
    monkeypatch.setattr(serve, "_ALLOWED_ROOTS", [tmp_path.resolve()])
    assert serve._resolve_path(str(inside)) == inside.resolve()
    with pytest.raises(PermissionError, match="允许目录"):
        serve._resolve_path(str(tmp_path.parent / "outside.jpg"))


def test_cors_whitelist_only_echoes_allowed_origin(monkeypatch):
    monkeypatch.setattr(serve, "_CORS_ORIGIN", "https://a.example, https://b.example")
    headers = serve._cors_headers("https://a.example")
    assert headers["Access-Control-Allow-Origin"] == "https://a.example"
    assert headers["Vary"] == "Origin"
    assert serve._cors_headers("https://evil.example") == {}
    monkeypatch.setattr(serve, "_CORS_ORIGIN", "*")
    assert serve._cors_headers("https://evil.example") == {"Access-Control-Allow-Origin": "*"}


def test_gallery_fingerprint_strict_mode(tmp_path, monkeypatch):
    """换权重未重建索引时，默认告警、CINEYE_STRICT_INDEX=1 时直接失败。"""
    np.save(tmp_path / "embeddings.npy", np.ones((2, 4), dtype=np.float32))
    (tmp_path / "meta.json").write_text(
        json.dumps([{"movie_id": "m1"}, {"movie_id": "m2"}]), encoding="utf-8")
    (tmp_path / "index.meta.json").write_text(
        json.dumps({"dim": 4, "n": 2, "fingerprint": "old"}), encoding="utf-8")

    class FakeEncoder:
        def fingerprint(self):
            return "new"

    monkeypatch.delenv("CINEYE_STRICT_INDEX", raising=False)
    GalleryIndex(cfg={}, gallery_dir=tmp_path, encoder=FakeEncoder())  # 仅告警，不抛

    monkeypatch.setenv("CINEYE_STRICT_INDEX", "1")
    with pytest.raises(ValueError, match="不一致"):
        GalleryIndex(cfg={}, gallery_dir=tmp_path, encoder=FakeEncoder())



# ---------------------------------------------------------------- DINO 索引校验与同步
def _dino_cfg(tmp_path):
    """把 DINO 索引目录指向临时目录，避免测试碰到项目里的真实索引。"""
    return {"openset": {"dino": {"index_dir": str(tmp_path)}}}


class FakeDinoEncoder:
    """不加载模型的 DINO 编码器：按路径序号造可区分向量，便于断言行对齐。"""

    def __init__(self, dim=8, fp="fp-a", unreadable=()):
        self.dim = dim
        self._fp = fp
        self.unreadable = set(unreadable)
        self.calls = 0

    def fingerprint(self):
        return self._fp

    def encode_paths(self, paths):
        self.calls += 1
        rows, valid = [], []
        for i, p in enumerate(paths):
            if str(p) in self.unreadable:
                continue  # 模拟损坏图片：跳过并让上层同步过滤元数据
            v = np.zeros(self.dim, dtype=np.float32)
            v[i % self.dim] = 1.0
            rows.append(v)
            valid.append(i)
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32), []
        return np.stack(rows), valid


def test_dino_load_rejects_row_meta_mismatch(tmp_path):
    """向量行数与 meta 条数不一致时必须 fail fast，而不是错位检索。"""
    np.save(tmp_path / "dino_embeddings.npy", np.zeros((3, 8), dtype=np.float32))
    (tmp_path / "dino_meta.json").write_text(
        json.dumps([{"movie_id": "m1", "kind": "frame", "path": "p1"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="一一对应"):
        DINOv2OpenSet(cfg=_dino_cfg(tmp_path))


def test_dino_fingerprint_strict_mode(tmp_path, monkeypatch):
    """换 DINO 模型未重建索引时：默认告警放行，CINEYE_STRICT_INDEX=1 直接失败。"""
    np.save(tmp_path / "dino_embeddings.npy", np.ones((2, 4), dtype=np.float32))
    (tmp_path / "dino_meta.json").write_text(
        json.dumps([{"movie_id": "m1", "path": "p1"}, {"movie_id": "m2", "path": "p2"}]),
        encoding="utf-8")
    (tmp_path / "dino_index.meta.json").write_text(
        json.dumps({"dim": 4, "n": 2, "fingerprint": "old"}), encoding="utf-8")

    monkeypatch.delenv("CINEYE_STRICT_INDEX", raising=False)
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(dim=4, fp="new"))
    assert op.X.shape[0] == 2  # 只告警，索引仍可加载

    monkeypatch.setenv("CINEYE_STRICT_INDEX", "1")
    with pytest.raises(ValueError, match="不一致"):
        DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(dim=4, fp="new"))


def test_dino_build_is_idempotent_and_detects_drift(tmp_path):
    """记录集合与指纹都一致时跳过重建；集合一变则整体重编码（DINO 无增量）。"""
    enc = FakeDinoEncoder()
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=enc)
    recs = [{"movie_id": "m1", "kind": "frame", "path": str(tmp_path / f"a{i}.jpg")}
            for i in range(3)]

    assert op.build(recs) == 3
    assert enc.calls == 1
    assert op.build(recs) == 3  # 幂等：不重新编码
    assert enc.calls == 1

    recs2 = recs + [{"movie_id": "m2", "kind": "frame", "path": str(tmp_path / "b.jpg")}]
    assert op.build(recs2) == 4
    assert enc.calls == 2
    info = json.loads((tmp_path / "dino_index.meta.json").read_text(encoding="utf-8"))
    assert info["n"] == 4 and info["fingerprint"] == "fp-a"
    assert not list(tmp_path.glob("*.tmp"))  # 原子写不留临时文件


def test_dino_build_rebuilds_when_encoder_changes(tmp_path):
    """换了编码器（指纹变化）即使图片没变也必须重建，否则两套索引不同源。"""
    recs = [{"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")}]
    DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(fp="fp-a")).build(recs)

    enc2 = FakeDinoEncoder(fp="fp-b")
    op2 = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=enc2)  # 加载旧索引
    assert op2.build(recs) == 1
    assert enc2.calls == 1
    info = json.loads((tmp_path / "dino_index.meta.json").read_text(encoding="utf-8"))
    assert info["fingerprint"] == "fp-b"


def test_dino_build_skips_unreadable_and_keeps_rows_aligned(tmp_path):
    """读不出的图片跳过时，向量行与 meta 必须同步收缩，不能整体错位。"""
    bad = str(tmp_path / "bad.jpg")
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(unreadable={bad}))
    recs = [
        {"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")},
        {"movie_id": "m2", "kind": "frame", "path": bad},
        {"movie_id": "m3", "kind": "frame", "path": str(tmp_path / "c.jpg")},
    ]
    assert op.build(recs) == 2
    assert [m["movie_id"] for m in op.meta] == ["m1", "m3"]
    assert op.X.shape[0] == len(op.meta)


# ---------------------------------------------------------------- DINO 索引校验与同步
def _dino_cfg(tmp_path):
    """把 DINO 索引目录指向临时目录，避免测试碰到项目里的真实索引。"""
    return {"openset": {"dino": {"index_dir": str(tmp_path)}}}


class FakeDinoEncoder:
    """不加载模型的 DINO 编码器：按路径序号造可区分向量，便于断言行对齐。"""

    def __init__(self, dim=8, fp="fp-a", unreadable=()):
        self.dim = dim
        self._fp = fp
        self.unreadable = set(unreadable)
        self.calls = 0

    def fingerprint(self):
        return self._fp

    def encode_paths(self, paths):
        self.calls += 1
        rows, valid = [], []
        for i, p in enumerate(paths):
            if str(p) in self.unreadable:
                continue  # 模拟损坏图片：跳过并让上层同步过滤元数据
            v = np.zeros(self.dim, dtype=np.float32)
            v[i % self.dim] = 1.0
            rows.append(v)
            valid.append(i)
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32), []
        return np.stack(rows), valid


def test_dino_load_rejects_row_meta_mismatch(tmp_path):
    """向量行数与 meta 条数不一致时必须 fail fast，而不是错位检索。"""
    np.save(tmp_path / "dino_embeddings.npy", np.zeros((3, 8), dtype=np.float32))
    (tmp_path / "dino_meta.json").write_text(
        json.dumps([{"movie_id": "m1", "kind": "frame", "path": "p1"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="一一对应"):
        DINOv2OpenSet(cfg=_dino_cfg(tmp_path))


def test_dino_fingerprint_strict_mode(tmp_path, monkeypatch):
    """换 DINO 模型未重建索引时：默认告警放行，CINEYE_STRICT_INDEX=1 直接失败。"""
    np.save(tmp_path / "dino_embeddings.npy", np.ones((2, 4), dtype=np.float32))
    (tmp_path / "dino_meta.json").write_text(
        json.dumps([{"movie_id": "m1", "path": "p1"}, {"movie_id": "m2", "path": "p2"}]),
        encoding="utf-8")
    (tmp_path / "dino_index.meta.json").write_text(
        json.dumps({"dim": 4, "n": 2, "fingerprint": "old"}), encoding="utf-8")

    monkeypatch.delenv("CINEYE_STRICT_INDEX", raising=False)
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(dim=4, fp="new"))
    assert op.X.shape[0] == 2  # 只告警，索引仍可加载

    monkeypatch.setenv("CINEYE_STRICT_INDEX", "1")
    with pytest.raises(ValueError, match="不一致"):
        DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(dim=4, fp="new"))


def test_dino_build_is_idempotent_and_detects_drift(tmp_path):
    """记录集合与指纹都一致时跳过重建；集合一变则整体重编码（DINO 无增量）。"""
    enc = FakeDinoEncoder()
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=enc)
    recs = [{"movie_id": "m1", "kind": "frame", "path": str(tmp_path / f"a{i}.jpg")}
            for i in range(3)]

    assert op.build(recs) == 3
    assert enc.calls == 1
    assert op.build(recs) == 3  # 幂等：不重新编码
    assert enc.calls == 1

    recs2 = recs + [{"movie_id": "m2", "kind": "frame", "path": str(tmp_path / "b.jpg")}]
    assert op.build(recs2) == 4
    assert enc.calls == 2
    info = json.loads((tmp_path / "dino_index.meta.json").read_text(encoding="utf-8"))
    assert info["n"] == 4 and info["fingerprint"] == "fp-a"
    assert not list(tmp_path.glob("*.tmp"))  # 原子写不留临时文件


def test_dino_build_rebuilds_when_encoder_changes(tmp_path):
    """换了编码器（指纹变化）即使图片没变也必须重建，否则两套索引不同源。"""
    recs = [{"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")}]
    DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(fp="fp-a")).build(recs)

    enc2 = FakeDinoEncoder(fp="fp-b")
    op2 = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=enc2)  # 加载旧索引
    assert op2.build(recs) == 1
    assert enc2.calls == 1
    info = json.loads((tmp_path / "dino_index.meta.json").read_text(encoding="utf-8"))
    assert info["fingerprint"] == "fp-b"


def test_dino_build_skips_unreadable_and_keeps_rows_aligned(tmp_path):
    """读不出的图片跳过时，向量行与 meta 必须同步收缩，不能整体错位。"""
    bad = str(tmp_path / "bad.jpg")
    op = DINOv2OpenSet(cfg=_dino_cfg(tmp_path), encoder=FakeDinoEncoder(unreadable={bad}))
    recs = [
        {"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")},
        {"movie_id": "m2", "kind": "frame", "path": bad},
        {"movie_id": "m3", "kind": "frame", "path": str(tmp_path / "c.jpg")},
    ]
    assert op.build(recs) == 2
    assert [m["movie_id"] for m in op.meta] == ["m1", "m3"]
    assert op.X.shape[0] == len(op.meta)


# ---------------------------------------------------------------- 图库编码：坏图容错
class FakeGalleryEncoder:
    """按路径吞掉 bad 图片，模拟元数据库里残留已删除/损坏的记录。"""

    def __init__(self, dim=4, fp="gal-fp"):
        self.dim, self._fp, self.calls = dim, fp, 0

    def fingerprint(self):
        return self._fp

    def encode_paths(self, paths):
        self.calls += 1
        rows, valid = [], []
        for i, p in enumerate(paths):
            if "bad" in Path(p).name:
                continue  # 读不出：跳过并让上层用 valid 同步过滤 meta
            v = np.zeros(self.dim, dtype=np.float32)
            v[i % self.dim] = 1.0
            rows.append(v)
            valid.append(i)
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32), []
        return np.stack(rows), valid


def test_gallery_rebuild_skips_bad_images_without_row_drift(tmp_path):
    """图库含读不出的图片时不能越界，且特征行与 meta 必须严格对齐。

    真实触发场景：生产元数据库残留两条已删除的 stills 记录，全量重建
    139954 张时 add() 用入参个数索引已收缩的矩阵 → IndexError。
    """
    enc = FakeGalleryEncoder()
    idx = GalleryIndex(cfg={}, gallery_dir=tmp_path, encoder=enc)
    recs = [
        {"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")},
        {"movie_id": "m2", "kind": "frame", "path": str(tmp_path / "bad_1.jpg")},
        {"movie_id": "m3", "kind": "frame", "path": str(tmp_path / "c.jpg")},
        {"movie_id": "m4", "kind": "frame", "path": str(tmp_path / "bad_2.jpg")},
    ]
    assert idx.rebuild(recs) == 2
    assert [m["movie_id"] for m in idx.meta] == ["m1", "m3"]
    assert idx.X.shape[0] == len(idx.meta)


def test_gallery_rebuild_rolls_back_when_all_images_unreadable(tmp_path):
    """一张都编不出来时保留原索引，不能把内存状态清空而磁盘仍是旧文件。"""
    idx = GalleryIndex(cfg={}, gallery_dir=tmp_path, encoder=FakeGalleryEncoder())
    idx.rebuild([{"movie_id": "m1", "kind": "frame", "path": str(tmp_path / "a.jpg")}])
    assert len(idx.meta) == 1

    n = idx.rebuild([{"movie_id": "m9", "kind": "frame", "path": str(tmp_path / "bad_x.jpg")}])
    assert n == 0
    assert len(idx.meta) == 1 and idx.X.shape[0] == 1  # 回滚，未丢索引
