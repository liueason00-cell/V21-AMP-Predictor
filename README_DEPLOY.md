# V21 AMP Predictor — 部署说明

## 本地运行

```bash
cd V21D_WEB_APP
pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:5001
```

## 部署到 Render（推荐，免费层）

1. 将整个 V21_KAGGLE_GPU_DELIVERY/（含 V21D_WEB_APP 和 V21D_MODEL_RELEASE）推送到 GitHub
2. Render → New Web Service → 选择仓库
3. Build Command: `pip install -r V21D_WEB_APP/requirements.txt`
4. Start Command: `gunicorn app:app`
5. Root Directory: `V21_KAGGLE_GPU_DELIVERY/V21D_KAGGLE_GPU/V21D_WEB_APP`

> 注意：ESM-2 权重（约 170MB）首次启动从 HuggingFace 下载。建议将模型权重提前缓存到
> `V21D_MODEL_RELEASE/model/` 并纳入容器，或用 Render persistent disk。

## 部署到 Railway / Fly.io

- 使用 Procfile `web: gunicorn app:app`
- 确保 V21D_MODEL_RELEASE 在部署包内

## 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| AMP_MODEL_DIR | V21D_MODEL_RELEASE/model | 模型目录 |
| AMP_CODE_DIR | V21D_MODEL_RELEASE/inference | physics 代码目录 |
| PORT | 5001 | 端口（Cloud 平台自动注入） |

## 重要说明

- ESM-2 权重首次下载约 170MB（HuggingFace facebook/esm2_t12_35M_UR50D）
- 首次请求加载模型约 20-60 秒，之后常驻内存
- 每序列预测约 0.1-0.5 秒（CPU）
- AMP_score 为 0-1 排序分数，非概率，需实验验证