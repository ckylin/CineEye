# 影瞳 CineEye · HTTP 接口文档

> 当前生产版本：**97 部豆瓣 TOP100 电影**，ResNet50 图库检索/分类 + DINOv2 开放集双闸门拒识。
> 服务基于 Python 标准库 `http.server`，无需 Web 框架；默认端口 **8091**。
> 训练数据、模型、图库、实际生效配置都在 `C:/Users/kylin/Documents/CineEye_data/`，代码仓只放代码。
> 界面操作见 [用户手册 / 部署手册](../../CineEye_data/docs/部署手册.md)。

---

## 目录

- [1. 启动服务](#1-启动服务)
- [2. 接口总览](#2-接口总览)
- [3. 通用约定](#3-通用约定)
- [4. 基础接口：封闭集分类](#4-基础接口封闭集分类)
- [5. POST /identify：统一识别](#5-post-identify统一识别)
- [6. 电影档案接口](#6-电影档案接口)
- [7. 管理后台接口](#7-管理后台接口)
- [8. 安全与部署](#8-安全与部署)
- [9. 常见问题](#9-常见问题)

---

## 1. 启动服务

```bash
cd C:/Users/kylin/Documents/GitHub/CineEye

TMPDIR="C:/Users/kylin/Documents/CineEye_data/.tmp" \
"c:/Program Files/Python314/python.exe" scripts/06_serve.py \
  --port 8091 --host 0.0.0.0 \
  --config "C:/Users/kylin/Documents/CineEye_data/configs/train_v3.yaml" \
  --checkpoint "C:/Users/kylin/Documents/CineEye_data/outputs/checkpoints_v3/best.pt" \
  --device cuda --with-identifier

curl http://localhost:8091/health
```

| 参数 | 说明 |
|---|---|
| `--host` / `--port` | 监听地址与端口，默认 `0.0.0.0:8080`；生产用 8091 |
| `--config` | 生效配置（**必须指向 CineEye_data/configs/train_v3.yaml**，否则会读仓库里的默认模板，数据路径全部不对） |
| `--checkpoint` | 分类/图库编码权重 |
| `--device` | `auto` / `cpu` / `cuda`，全局作用于分类器、图库编码器与演员识别 |
| `--with-identifier` | 启动即预热图库/元数据库/演员库/**DINOv2 开放集**，避免首个 `/identify` 请求等待十几秒（实测不预热约 16 秒） |

模型与索引都是进程内单例，只在启动时（或首次访问扩展接口时）加载一次。

相关环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CINEYE_MAX_BODY_MB` | 256 | JSON 请求体上限；base64 会放大约 33%，大素材需留足余量 |
| `CINEYE_MAX_UPLOAD_MB` | 2048 | `/admin/upload` 单文件上限 |
| `CINEYE_ADMIN_TOKEN` | 空（不鉴权） | 设置后所有 `/admin/*` API 需要 token，见第 8 节 |
| `CINEYE_CORS_ORIGIN` | `*` | 跨域来源。设成逗号分隔白名单后只回显命中来源，如 `https://cineeye.example.com` |
| `CINEYE_ALLOWED_ROOTS` | 项目根 + 配置数据目录 | `path` 入参允许访问的目录，`os.pathsep` 分隔（Windows `;`，Linux `:`） |
| `CINEYE_STRICT_INDEX` | 空 | 设为 `1` 时，ResNet/DINOv2 索引指纹与编码器不一致会直接失败（ResNet 在加载索引时，DINO 在首次取编码器时），而不是只告警 |

---

## 2. 接口总览

**基础接口（封闭集分类）**

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 用户前台页面（未构建前端时返回 JSON 指引） |
| GET | `/api` | JSON 版服务发现（机器自检用） |
| GET | `/health` | 健康检查 + 模型/图库/开放集状态 |
| GET | `/labels` | 类别编号与名称映射 |
| POST | `/predict`、`/predict/image` | 图片识别（路径 / 批量 / base64） |
| POST | `/predict/video` | 视频多帧聚合分类 |

**电影档案接口（开放集检索）**

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/identify` | 统一识别：图片/视频/base64 → 完整电影档案 |
| GET | `/search?q=...` | 片名/别名搜索（多语言、模糊） |
| GET | `/movies`、`/movies/{id}` | 电影列表 / 单部档案 |
| GET | `/actors`、`/actors/{id}` | 演员名册 / 演员档案 |
| POST | `/actors/recognize` | 纯演员识别（多脸检测） |
| POST | `/actors/photos` | 上传演员照片并打标签入库 |
| GET | `/gallery/stats` | 图库规模、维度、编码器指纹 |
| GET | `/tag-schema` | 五层标签契约（管理后台表单据此生成） |

**管理后台接口**（页面 `/admin`；设置 token 后 API 需鉴权）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/admin/upload` | 上传素材（base64 或服务端路径，按 sha256 去重） |
| GET | `/admin/assets` | 素材列表（`kind`/`purpose`/`q`/`status`/`limit`/`offset`） |
| GET | `/admin/assets/{id}` | 单个素材完整标签 |
| PATCH | `/admin/assets/{id}` | 补标/改标（也支持 POST 兼容写法） |
| POST | `/admin/assets/{id}/archive` | 归档（软删） |
| POST | `/admin/train` | 触发训练，立即返回 `task_id` |
| GET | `/admin/tasks`、`/admin/tasks/{id}` | 任务列表 / 状态与日志尾部 |
| POST | `/admin/tasks/{id}/cancel` | 取消任务 |
| GET | `/admin/status` | 状态中心汇总 |

---

## 3. 通用约定

- 请求/响应均为 `application/json; charset=utf-8`，统一包络：
  ```json
  {"ok": true,  "data": { ... }}
  {"ok": false, "error": "错误信息"}
  ```
- 已开启 CORS：`Access-Control-Allow-Origin: *`，方法 `GET, POST, PATCH, OPTIONS`，
  允许头 `Content-Type, X-CineEye-Token, Authorization`；`OPTIONS` 直接返回 200。
- 状态码：`200` 成功 / `400` 参数或 JSON 错误 / `401` 管理接口缺 token /
  `403` 静态资源越界 / `404` 文件或接口不存在 / `500` 服务端内部错误。
- 分页参数受控：`limit` 钳制在 1–500，`offset` 上限 1,000,000，`top_k` 上限 100；
  非数字返回 400。负的 `limit` 不会被当作「不限量」放行。
- `image` / `video` 参数是**服务端本机路径**（相对路径基于项目根，也接受绝对路径）；
  服务不做 URL 抓取，也没有路径沙箱。不可信网络请启用 token 并限制进程权限。

---

## 4. 基础接口：封闭集分类

### GET `/health`

```json
{"ok": true, "data": {
  "status": "ok", "model_loaded": true, "num_classes": 97,
  "backbone": "finetune", "device": "cuda",
  "identifier": {
    "meta": {"movies": 97, "aliases": 0, "actors": 0, "cast_links": 0, "images": 0},
    "gallery": {"images": 139954, "dim": 2048, "movies": 97},
    "openset": {"enabled": true, "images": 139954, "dim": 384, "calibrated": true},
    "actors_enabled": true, "encoder": "resnet50/2048d", "device": "cuda"
  }
}}
```

`identifier` 为 `null` 表示扩展服务未启用或未建索引（健康检查本身不受影响）。

### POST `/predict`

请求体三选一或组合：`{"image": "a.jpg"}`、`{"images": ["a.jpg", "b.jpg"]}`、
`{"image_base64": "<base64 或 data URL>"}`。

```json
{"ok": true, "data": {"count": 1, "results": [{
  "label": "movie_04", "label_idx": 3, "confidence": 0.913,
  "unknown": false, "top_k": [{"label": "movie_04", "confidence": 0.913}],
  "source": "a.jpg"
}]}}
```

`unknown` 由 `inference.unknown_threshold` 控制（默认 0，即不拒识）。

### POST `/predict/video`

```json
{"video": "clip.mp4", "num_frames": 16, "aggregation": "mean_prob"}
```

`aggregation` 支持 `mean_prob` / `log_prob` / `majority`；响应含 `frame_agreement`、
`frame_votes`，用于判断整段画面是否稳定。视频多帧聚合的准确率显著高于单帧。

> 这两个接口只在训练过的 97 个类别里做封闭集分类。要拿多片名/演员/年份等档案，用 `/identify`。

---

## 5. POST `/identify`：统一识别

请求字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `image` / `images` | string / string[] | 服务端图片路径，单张或多图聚合 |
| `image_base64` | string | base64 图片，可带 `data:image/...;base64,` 前缀 |
| `video` | string | 视频路径（均匀抽帧后多帧聚合） |
| `num_frames` | int | 视频采样帧数，默认 16 |
| `kind` | string | 图库类型过滤：`frame` / `poster` / `still` / ... |
| `top_k` | int | 返回候选电影数 |
| `with_actors` | bool | 是否附带演员识别，默认 true |

响应（结构示意）：

```json
{"ok": true, "data": {
  "input_type": "images", "num_images": 1, "sources": ["base64"],
  "matches": [{
    "movie_id": "movie_04", "confidence": 0.935,
    "title": "...", "original_title": null, "aliases": [], "year": null,
    "director": null, "cast": [], "poster": null,
    "evidence": {"kind": "frame", "similarity": 0.935,
                 "matched_path": "...", "n_evidence": 1,
                 "fused_score": 0.89, "classifier_confidence": 0.71}
  }],
  "in_library": true, "calibrated_confidence": 0.78, "separation": 0.12,
  "reason": null,
  "openset": {"backend": "dinov2", "available": true, "model": "dinov2-small",
              "top1_similarity": 0.91, "top1_movie_id": "movie_04",
              "separation": 0.08, "calibrated_confidence": 0.83, "accepted": true},
  "actor": null, "elapsed_ms": 127
}}
```

关键口径（**实际阈值以 `CineEye_data/configs/train_v3.yaml` 为准**）：

1. **返回门槛**：`confidence` 与排序统一用「排序分」，且必须 ≥ `identify.min_similarity`（画面够像）
   与 `identify.min_confidence`（结果够可信）；达不到就返回 `matches: []`，不乱猜。
   `evidence.similarity` 恒为原始图库余弦相似度，分类器融合分只作辅助证据，不覆盖主分数。
2. **双闸门开集拒识**：ResNet50 `top1 ≥ 0.90` 直接放行；其余候选必须 ResNet50 图库校准概率
   ≥ 0.4 **且** DINOv2 校准概率 ≥ 0.7 才返回。被拒时 `matches=[]`、
   `in_library=false`、`reason="not_in_library"`。留出 10 部片实测库外误通过从 89.5% 降到 1.5%。
3. **自动降级**：DINOv2 依赖或索引缺失时 `openset` 为 `null`，服务退回 ResNet50 单闸门，不中断识别。
4. **查询侧多裁剪**：单图会自动生成整图 + 中心/左右局部视图一起检索，抵抗「剧照全景 vs 正片近景」的取景差异。

---

## 6. 电影档案接口

- `GET /search?q=霸王别姬&top_k=10`：返回 `results[]`，含 `movie_id`、`score`、
  `matched_alias`、`title`、`year`、`cast`；支持繁简/大小写/标点归一。
- `GET /movies?limit=100&offset=0`：返回 `total` + `movies[]`；
  `GET /movies/{id}` 返回完整档案（别名、演员、图片）。
- `GET /actors`：演员名册 + 识别器状态；`GET /actors/{id}`：演员及参演电影。
- `POST /actors/recognize`：请求字段与 `/predict` 图片部分一致，返回每张脸的
  `bbox` / `actor` / `confidence` / `candidates` / `person_id` / `movies`。
- `POST /actors/photos`：`{"actor": "刘德华", "image_base64": "...", "name_en": "Andy Lau"}`，
  按内容去重；新演员需重跑 `15_import_actors.py` + `16_train_actors.py` 才会被识别。
- `GET /gallery/stats`：`images` / `dim` / `movies` / `by_kind` / `encoder_fingerprint` / `updated_at`。
  索引加载时会校验向量行数与元数据条数一致，并比对编码器指纹；不一致会在日志里告警或拒绝加载，
  避免「认得出画面却报错片名」。

---

## 7. 管理后台接口

### 上传与补标

```bash
curl -X POST http://127.0.0.1:8091/admin/upload \
  -H 'Content-Type: application/json' \
  -d '{"image_base64":"data:image/jpeg;base64,<...>","file_name":"poster.jpg","tags":{"media_kind":"poster"}}'

curl -X PATCH http://127.0.0.1:8091/admin/assets/asset_xxxx \
  -H 'Content-Type: application/json' \
  -d '{"media_kind":"still","purpose":"gallery","movie_ids":["movie_01"],"free_tags":["场景:雨夜"]}'
```

上传按内容 sha256 幂等去重；`tags` 按 `/tag-schema` 的枚举校验，非法值返回 400；
`movie_ids` / `person_ids` 可多值，保存后自动派生写回 `movie_images` 表与演员清单。
大视频建议先放到 `data/uploads/`，再用 `{"path": "data/uploads/clip.mp4"}` 登记。

### 异步训练

```bash
curl -X POST http://127.0.0.1:8091/admin/train \
  -H 'Content-Type: application/json' \
  -d '{"kind":"train_movie","epochs":40}'
# => {"ok":true,"data":{"task_id":"job_20261202...","status":"queued"}}

curl http://127.0.0.1:8091/admin/tasks/job_20261202...
```

`kind` 白名单：`train_movie`（抽帧→清单→训练）、`train_actor`（导入→训练）、
`build_gallery`（重建图库）、`refresh_derived`（仅同步标签，秒级）。
状态流转 `queued → running → done / failed / canceled`，线程池并发上限 2。
每个步骤以 `subprocess.Popen(argv, shell=False)` 执行，用户参数只经 `--set` / `--config` /
`--epochs` 进入且做类型校验，不经过 shell 解析。
未显式传 `config` 时，任务沿用**服务启动时的 `--config`**（抽帧、清单、训练三步都会带），
因此生产数据目录下的后台训练不会误跑到默认 `configs/default.yaml` 的数据上。
任务库与元数据库共用同一个 SQLite（即 `metadata.db`），`/admin/upload` 的素材落在
配置 `data.root/uploads` 下，不会散落到代码仓库。

---

## 8. 安全与部署

1. **管理接口鉴权（推荐）**：启动前设置 `CINEYE_ADMIN_TOKEN`，所有 `/admin/*` API
   必须带 `X-CineEye-Token: <token>` 或 `Authorization: Bearer <token>`。
   前端在浏览器控制台执行一次
   `localStorage.setItem('cineeye_admin_token', '<token>')` 即可；缺 token 返回 401。
   未设置该变量时保持原来的零配置行为（向后兼容）。
2. **绑定地址**：默认 `0.0.0.0` 可被局域网访问。只在内网用就绑定内网 IP 或加防火墙规则，
   不要在公网无保护地暴露。CORS 默认 `*`，任意站点都能调用**非管理**接口；
   对外部署时把 `CINEYE_CORS_ORIGIN` 设为你的前端域名。
3. **本机路径参数**：`/predict`、`/identify`、`/admin/upload` 接受服务端文件路径，
   默认只允许项目根与配置里声明的数据目录（`data.root` / `frames_dir` / `videos_dir` 等），
   越界返回 403；需要额外目录时用 `CINEYE_ALLOWED_ROOTS` 显式放开。
   不可信环境仍应启用 token，或改用 base64 上传。
4. **进程保活**：前台运行会在关闭终端时停止；生产用 `systemd` / `supervisor` / `nohup` 保活。
   容器环境（PID 1 非 systemd）需自行托管进程。
5. **并发**：`ThreadingHTTPServer` 每请求一线程，模型与索引是进程内单例且惰性初始化加了锁，
   冷启动并发不会重复加载 1.1GB 图库；CPU 推理仍建议控制并发 ≤ 2–4。
6. **HTTPS / TLS**：标准库服务不提供 TLS，公网部署请在前面挂 Nginx 反代。
7. **换模型**：重新训练后 `best.pt` 会更新，重启服务加载新权重；若换了主干或分辨率，
   必须重建图库索引与 DINOv2 索引（指纹不一致会在日志里告警）。

---

## 9. 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| 启动报「地址已占用」 | 端口冲突 | 换 `--port`，或查占用进程 |
| `/health` 里 `identifier: null` | 扩展服务没预热 / 索引缺失 | 加 `--with-identifier`，检查索引目录与配置路径 |
| 全部候选 `matches: []` | 触发返回门槛或双闸门拒识 | 看 `in_library`、`reason`、`openset.accepted` 与 `evidence.similarity` |
| 识别结果片名是 `movie_04` 这类编号 | 元数据库未导入片名 | 走 `/identify` 而非 `/predict`，并补全元数据 |
| 管理后台提示需要 token | 服务端设置了 `CINEYE_ADMIN_TOKEN` | 见第 8 节，在浏览器控制台写入 token 后刷新 |
| `/admin/train` 任务一直 `queued` | 线程池已满（并发 2） | 等前面的任务结束，或 `/admin/tasks/{id}/cancel` |
| 图库索引日志报「指纹不一致」 | 换了权重/分辨率但没重建索引 | `scripts/12_build_gallery.py --rebuild --with-dino`，两套索引一起重建 |
| DINOv2 日志报「索引与图库记录不一致」 | 只重建了 ResNet 索引 | 同上命令；DINO 侧无增量能力，会整体重编码 |
| 启动报「DINOv2 索引损坏：…必须一一对应」 | 重建中途被中断，向量与 meta 行数不符 | 同上命令重建；该错误是 fail fast，不做错位检索 |
| base64 请求返回 400 | 请求体超限或格式错 | 调大 `CINEYE_MAX_BODY_MB`，或改走 `path` 登记 |

---

*更新于 2026-12-02；对应 97 部片 / ResNet50 v3 / DINOv2 双闸门版本。*
