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
```

更多（训练、图库重建、验收、回退）见 **[部署手册](../../CineEye_data/docs/部署手册.md)**。

---

## 目录说明

- `cineeye/` —— 核心库（data / models / train / gallery / openset / identify / metadata / actors / serve）
- `scripts/` —— CLI 入口（01~12：建库、划分、训练、评估、建图库、服务）
- `configs/default.yaml` —— 默认配置模板（**实际生效配置在 CineEye_data/configs/**）
- `tests/` —— 40 项测试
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

---

*更新于 2026-11-29。*
