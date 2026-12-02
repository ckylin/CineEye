# 影瞳 CineEye

> 用画面认出电影 —— 基于深度学习的「视频帧 → 电影」识别框架。

当前生产版本：**97 部豆瓣 TOP100 电影**（ResNet50 检索/分类 + DINOv2 开放集双闸门拒识）。

---

## 快速入口

| 我想…… | 看这里 |
|--------|--------|
| 上传图片/视频识别、看懂结果、补剧照 | **[用户手册](../../CineEye_data/docs/用户手册.md)** |
| 环境搭建、重建流水线、配置、部署、回退 | **[部署手册](../../CineEye_data/docs/部署手册.md)** |
| HTTP 接口参数与调用示例 | **[API 接口文档](docs/API_GUIDE.md)** |

> 所有训练数据、模型、图库、配置、手册都集中在
> `C:/Users/kylin/Documents/CineEye_data/`；本目录只放代码。

---

## 当前架构速览

```
片源 MKV（97 部）→ 抽帧(每5s/掐头去尾) → 139,952 帧
  → ResNet50@256 微调(bf16, select_by=val_top1) → best.pt (91MB)
  → 图库 139,954 张 2048维（全帧+剧照，评估排除自匹配） + 元数据库(97部/481演员)
  → DINOv2-small 冻结特征 139,954 张 384维 + 独立标定 → 开放集第二闸门
  → serve.py :8091（Web 前台 / + 后台 /admin + REST API）
```

**实测指标**：test 帧级 top1 **0.807**、视频级 top1 **0.995**；
服务端 `/identify` top1 **0.935**、top3 **0.973**（排除自匹配的真实泛化）；
  库外拒识（留出 10 部）：ResNet50 单闸门误通过 89.5%；
  ResNet50 + DINOv2 双闸门降到 **1.5%**（库内通过 78.1%）。

---

## 常用命令

```bash
# 启动服务（GPU + 图库预热）
cd C:/Users/kylin/Documents/GitHub/CineEye
TMPDIR="C:/Users/kylin/Documents/CineEye_data/.tmp" \
"c:/Program Files/Python314/python.exe" scripts/06_serve.py \
  --port 8091 --host 0.0.0.0 \
  --config "C:/Users/kylin/Documents/CineEye_data/configs/train_v3.yaml" \
  --checkpoint "C:/Users/kylin/Documents/CineEye_data/outputs/checkpoints_v3/best.pt" \
  --device cuda --with-identifier

# 健康检查
curl http://localhost:8091/health

# 重建两套索引（换权重/换分辨率/换 DINO 模型后必做）
"c:/Program Files/Python314/python.exe" scripts/12_build_gallery.py \
  --config "C:/Users/kylin/Documents/CineEye_data/configs/train_v3.yaml" \
  --device cuda --rebuild --with-dino

# 确认两套索引同源（只读，不加载模型）
"c:/Program Files/Python314/python.exe" scripts/12_build_gallery.py \
  --config "C:/Users/kylin/Documents/CineEye_data/configs/train_v3.yaml" \
  --stats --with-dino
```

> **索引为什么要一起重建**：ResNet 图库（主检索）与 DINOv2 索引（开放集判据）是两个
> 互不相干的向量空间，但必须基于同一批图片。只重建一套，另一套就会拿新模型的查询向量
> 去比旧模型的库向量——相似度整体失真却不报错。`--with-dino` 以 ResNet 重建后的实际
> 行集合为准编码 DINO，且是幂等的（已最新则跳过），可以放心重复执行。
> 设 `CINEYE_STRICT_INDEX=1` 可让指纹不一致从「日志告警」升级为「启动失败」。

> **安全提示**：管理接口默认无鉴权，仅适合内网/本机。若服务能被局域网其他机器访问，
> 启动前设置 `CINEYE_ADMIN_TOKEN`，所有 `/admin/*` API 需带 `X-CineEye-Token`；
> 前端在浏览器控制台执行一次
> `localStorage.setItem('cineeye_admin_token', '<token>')` 即可。
> 对外部署再配 `CINEYE_CORS_ORIGIN`（来源白名单）与 `CINEYE_ALLOWED_ROOTS`（path 入参目录），
> 详见 [API 文档](docs/API_GUIDE.md#8-安全与部署)。

更多（训练、图库重建、验收、回退）见 **[部署手册](../../CineEye_data/docs/部署手册.md)**。

---

## 目录说明

- `cineeye/` —— 核心库（data / models / train / gallery / openset / identify / metadata / actors / serve）
- `scripts/` —— CLI 入口（01~12：建库、划分、训练、评估、建图库、服务）
- `configs/default.yaml` —— 默认配置模板（**实际生效配置在 CineEye_data/configs/**）
- `tests/` —— 68 项测试（含安全加固、并发单例、检索等价性、索引同步回归）
- `docs/API_GUIDE.md` —— HTTP 接口完整文档
- `docs/_archived_20261124/` —— 早期架构文档（6 部片/CPU 时代），仅供参考

---

## 设计要点（当前版本）

1. **密采样抽帧**：跳过片头 120s / 片尾 300s，每 5s 一帧，覆盖全片有效时长（早期版本仅 9%）。
2. **按 val_top1 选点**：label_smoothing 下 val_loss 与准确率不同步，按 loss 选点会选到早期低点。
3. **检索 + 分类融合**：图库相似度权重 0.8、分类器 0.2；查询侧多裁剪抵抗取景差异。
4. **双闸门开集拒识**：ResNet50 `top1≥0.90` 直通；其余候选必须 ResNet50 图库校准
   与 DINOv2 自监督校准同时通过。留出 10 部片实测库外误通过从 89.5% 降到 1.5%。
5. **剧照补图**：宣传照/海报与正片帧风格差异大时，作为 `still` 加入图库即可，无需重训。
6. **14 万帧检索**：多裁剪/多帧查询合并成一次矩阵乘，按高分小窗口聚合，
   避免每个视图都扫全库做十几万次 Python 循环；聚合结果与旧实现逐行一致（含并列分数口径）。
7. **完整预热**：`--with-identifier` 现在连 DINOv2 模型与索引一起加载，
   首个 `/identify` 不再等十几秒；管理接口可设 `CINEYE_ADMIN_TOKEN` 开启鉴权。
8. **后台任务继承服务配置**：`/admin/train` 未指定配置时沿用启动时的 `--config`，
   抽帧/清单/训练三步都带；任务库、上传目录也跟随配置的数据根，不会跑偏到仓库默认目录。
9. **两套索引同步重建**：`12_build_gallery.py --with-dino` 一次重建 ResNet 与 DINOv2
   索引，以 ResNet 重建后的实际行集合为准；DINO 侧补齐行数/指纹校验与原子写，
   记录集合或编码器一变就整体重编码，避免「换了 DINO 模型却还在用旧库向量」这种静默劣化。

---

*更新于 2026-12-02。*
