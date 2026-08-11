# V21 AMP Predictor LITE

Evidence-driven AMP candidate prioritization web application.
在线 AMP 候选排序预测（**V21D-LITE**：physics-only 9 维 Ridge）。

## ⚠️ 重要：为什么用 LITE 版

原版 `app.py` 在线加载 ESM-2 模型（`EsmModel.from_pretrained`，约 200MB+），
在 Render 512MB 免费实例必然触发 **OOM（Ran out of memory）**。

本仓库改用了 **V21D-LITE**：
- 只用冻结 physics descriptors（9 维）+ StandardScaler + Ridge
- **无 torch / transformers / ESM 依赖**
- 单序列预测 <10ms，进程内存 <150MB

`amp_model.pkl` 已确认是 **489 维**（480 ESM + 9 physics），所以线上（LITE）必须用
`amp_model_lite.pkl`（9 维）。完整 hybrid（Spearman 0.67）需要 ESM embedding，
仅适合离线/GPU 推理，不适合 Render 512MB 免费层。

## 一、本地运行

```bash
# 首次先构建 LITE 模型（需本机有 sklearn；运行一次即可）
python build_lite_model.py
#   → 生成 model/amp_model_lite.pkl + scaler_lite.pkl
#      + 复制 physics_baseline.py 到本目录

pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:5001
```

> `build_lite_model.py` 会从 `../data/gold_amp.csv`（58 unique）训练 physics-only Ridge。

## 二、部署到 Render（512MB 免费层可用）

1. 确认本目录有：
   ```
   V21_AMP_Predictor/
   ├── app.py
   ├── requirements.txt
   ├── Procfile
   ├── templates/index.html
   ├── model/amp_model_lite.pkl, scaler_lite.pkl, model_metadata.json
   ├── physics_baseline.py
   └── README.md
   ```
2. 推送到 GitHub（仓库根 = 本目录）
3. Render → New Web Service：
   - Build: `pip install -r requirements.txt`
   - Start: `gunicorn app:app`
   - Memory: 512MB 免费层即可

> 不再需要下载 ESM-2 权重；无 GPU、无 torch，启动秒级。

## 三、API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | / | 首页（在线预测表单） |
| POST | /api/predict | 单条 JSON `{"sequence":"..."}` → AMP_score |
| POST | /api/batch | 上传 CSV（sequence 列）→ 批量结果 |
| GET | /api/health | 健康检查 |

## 四、LITE vs Hybrid 差异

| 项 | V21D-LITE（线上） | V21_AMP_Hybrid_Ridge_v1（完整） |
| --- | --- | --- |
| 特征 | physics 9 维 | ESM-2 480 + physics 9 = 489 维 |
| 依赖 | numpy/sklearn（无 torch） | torch + transformers + ESM 权重 |
| 5-fold CV Spearman | ~0.25（低于 hybrid） | 0.6661 ± 0.1960 |
| 内存 | <150MB | ESM 权重约 170MB+（512MB 会 OOM） |
| 适用 | Render 免费层 / demo | 离线 / GPU 推理 |

## 五、免责

AMP_score 为 0-1 排序分数，非概率；physics-only 是轻量近似，用于线上 demo /
candidate ranking 展示。正式实验候选请使用完整 hybrid 模型（离线 GPU 跑）。