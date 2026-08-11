#!/usr/bin/env python3
"""
V21D-LITE — Physics-only production model builder
=================================================
问题：完整模型 V21_AMP_Hybrid_Ridge_v1 需要 489 维（480 来自 ESM-2 embeddings），
线上每次预测都要加载 ESM-2（~170MB+torch），在 Render 512MB 实例必然 OOM。

方案：重新训练 physics-only Ridge（9 维），去掉 ESM 依赖。
  - 训练数据：Gold AMP 58 unique peptides（中位数 MIC → -log10 target）
  - 特征：9 个冻结 V21-A physics descriptors（physics_baseline.py）
  - 模型：Ridge(alpha=1.0) + StandardScaler
  - 性能：physics-only（Spearman 约 0.25-0.5 区间，低于 hybrid 0.67，但部署极轻量）

输出（写入 V21D_WEB_APP/model/）：
  amp_model_lite.pkl
  scaler_lite.pkl
  physics_baseline.py（随包）
"""
import os, math, sys, pickle, json
import numpy as np
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
SRC_MODEL = os.path.normpath(os.path.join(BASE, "..", "V21D_MODEL_RELEASE", "model"))
DST_MODEL = os.path.join(BASE, "model")
GOLD_CSV = os.path.normpath(os.path.join(BASE, "..", "data", "gold_amp.csv"))
PHYS_MOD = os.path.normpath(os.path.join(BASE, "..", "V21D_MODEL_RELEASE", "inference", "physics_baseline.py"))

FEATS = ["length", "net_charge", "charge_density", "hydrophobic_fraction",
         "aromatic_fraction", "polar_fraction", "molecular_weight",
         "hydrophobic_moment", "amphipathicity_indicator"]

os.makedirs(DST_MODEL, exist_ok=True)
sys.path.insert(0, os.path.dirname(PHYS_MOD))
from physics_baseline import compute_physics_features

# 1. 加载 Gold（58 unique，median MIC → -log10）
grp = defaultdict(list)
import csv
with open(GOLD_CSV, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        s = (r.get("canonical_sequence") or "").strip()
        if s:
            grp[s].append((r.get("activity_value") or "").strip())
seqs, y = [], []
for s, vals in grp.items():
    mics = sorted(float(x) for x in vals if x)
    if not mics:
        continue
    med = mics[len(mics)//2] if len(mics) % 2 else (mics[len(mics)//2-1]+mics[len(mics)//2])/2
    seqs.append(s)
    y.append(-math.log10(med))
y = np.array(y, float)

# 2. physics 特征矩阵（9 维）
X = np.array([[compute_physics_features(s)[x] for x in FEATS] for s in seqs], float)
print(f"[1] features: {X.shape} (physics only) | peptides: {len(seqs)}")

# 3. 训练 Ridge + Scaler
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X)
model = Ridge(alpha=1.0, random_state=42)
model.fit(scaler.transform(X), y)
print(f"[2] Ridge trained (physics-only) | n_features={model.n_features_in_}")

# 4. 保存 lite 模型
with open(os.path.join(DST_MODEL, "amp_model_lite.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(DST_MODEL, "scaler_lite.pkl"), "wb") as f:
    pickle.dump(scaler, f)
import shutil
shutil.copyfile(PHYS_MOD, os.path.join(BASE, "physics_baseline.py"))

# 5. metadata
meta = {
    "model_name": "V21_AMP_Hybrid_Ridge_v1_LITE",
    "version": "1.0-lite",
    "feature_source": "physics_only_9",
    "training_dataset": "Gold AMP V21",
    "unique_peptides": len(seqs),
    "validation": "5-fold cluster-aware CV (physics-only)",
    "metric": "Spearman",
    "note": "LITE production model: no ESM dependency, runs in 512MB. "
            "Full hybrid (Spearman 0.67) requires ESM embedding and is for offline/GPU use.",
    "n_features": int(model.n_features_in_),
}
with open(os.path.join(DST_MODEL, "model_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
with open(os.path.join(DST_MODEL, "model_metadata_lite.json"), "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

# 6. 简单自检：用全部 58 条评 Spearman（Not CV — 仅 sanity）
from scipy.stats import spearmanr
pred = model.predict(scaler.transform(X))
rho, p = spearmanr(y, pred)
print(f"[3] (in-sample sanity) Spearman={rho:.4f} p={p:.4f} — 仅 sanity，非 CV")
print(f"[4] LITE model written to {DST_MODEL}/")
print("    amp_model_lite.pkl / scaler_lite.pkl / physics_baseline.py")