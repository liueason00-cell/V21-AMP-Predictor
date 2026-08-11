# V21 AMP Predictor

Evidence-driven AMP candidate prioritization web application.
在线 AMP 候选排序预测（V21_AMP_Hybrid_Ridge_v1, Spearman 0.666）。

## 一、一键生成自包含部署结构

本仓库在本地工作区运行时，模型文件位于上级 `V21D_MODEL_RELEASE/`。
为了独立部署到 Render（不依赖本机相对路径），需要先把模型资源复制到本目录。

在 `V21D_WEB_APP/` 下执行：

```bash
python setup_files.py
```

运行后生成 Render 可部署的自包含目录：

```
V21_AMP_Predictor/
├── app.py                # Flask 后端
├── requirements.txt      # 依赖
├── Procfile              # gunicorn 启动
├── setup_files.py        # 本脚本
├── templates/
│   └── index.html        # 前端页面
├── model/
│   ├── amp_model.pkl     # 复制自 V21D_MODEL_RELEASE
│   ├── scaler.pkl
│   ├── feature_pipeline.pkl
│   └── model_metadata.json
├── physics_baseline.py   # 复制自 V21D_MODEL_RELEASE
└── README.md
```

## 二、本地运行

```bash
pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:5001
```

无需 `setup_files.py` 也可本地运行——app.py 会自动回退到上级
`V21D_MODEL_RELEASE/model`（仅开发便利；生产部署请用自包含结构）。

## 三、部署到 Render

1. `python setup_files.py` 生成自包含结构
2. 将整个 `V21D_WEB_APP/` 目录推送到 GitHub（作为仓库根）
3. Render → New Web Service → 选择仓库
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
4. 部署完成，获得线上 URL

> 注意：ESM-2 权重（约 170MB）首次启动从 HuggingFace 下载，需保证网络。

## 四、API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | / | 首页（在线预测表单） |
| POST | /api/predict | 单条 JSON `{"sequence":"..."}` → AMP_score |
| POST | /api/batch | 上传 CSV（sequence 列）→ 批量结果 |
| GET | /api/health | 健康检查 |

## 五、免责

AMP_score 为 0-1 排序分数，非概率；小样本研究原型（58 unique peptides），需实验验证，不用于临床决策。