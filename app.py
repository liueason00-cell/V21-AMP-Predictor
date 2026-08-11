#!/usr/bin/env python3
"""
V21 AMP Predictor - Flask Web Application
在线 AMP 候选排序预测网站（V21_AMP_Hybrid_Ridge_v1）。
功能：
  /             首页（模型卡 + 在线预测表单）
  /api/predict  POST 单条预测
  /api/batch    POST 批量 CSV
  /api/health   GET 健康检查
"""
import os, io, csv, json, pickle, sys
import numpy as np
from flask import Flask, request, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UP_DIR = os.path.dirname(BASE_DIR)   # V21D_KAGGLE_GPU/（模型在此）
# 自包含优先（Render 部署目录即 V21D_WEB_APP）
_CANDIDATES_MODEL = [
    os.path.join(BASE_DIR, "model"),                          # 自包含部署（推荐）
    os.path.join(BASE_DIR, "V21D_MODEL_RELEASE", "model"),     # 兼容旧结构
]
_CANDIDATES_CODE = [
    os.path.join(BASE_DIR, "."),                              # physics_baseline.py 随包平铺
    os.path.join(BASE_DIR, "V21D_MODEL_RELEASE", "inference"),
]
def _first_existing(cands):
    for p in cands:
        if os.path.isdir(p) or os.path.isfile(os.path.join(p, "amp_model.pkl")):
            return p if os.path.isdir(p) else os.path.dirname(p)
    return cands[0]
MODEL_DIR = os.environ.get("AMP_MODEL_DIR", _first_existing(_CANDIDATES_MODEL))
CODE_DIR = os.environ.get("AMP_CODE_DIR", _first_existing(_CANDIDATES_CODE))

FEATS = ["length", "net_charge", "charge_density", "hydrophobic_fraction",
         "aromatic_fraction", "polar_fraction", "molecular_weight",
         "hydrophobic_moment", "amphipathicity_indicator"]
CANON = set("ACDEFGHIKLMNPQRSTVWY")
MAX_BATCH, MAX_SEQ_LEN = 200, 200

app = Flask(__name__)
_model = _scaler = _meta = None
_esm_tok = _esm_mdl = None


def _load_assets():
    global _model, _scaler, _meta
    if _model is None:
        with open(os.path.join(MODEL_DIR, "amp_model.pkl"), "rb") as f:
            _model = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
            _scaler = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "model_metadata.json")) as f:
            _meta = json.load(f)
    return _model, _scaler, _meta


def _load_esm():
    global _esm_tok, _esm_mdl
    if _esm_mdl is None:
        import torch
        from transformers import AutoTokenizer, EsmModel
        _esm_tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
        _esm_mdl = EsmModel.from_pretrained("facebook/esm2_t12_35M_UR50D")
        _esm_mdl.eval()
    return _esm_tok, _esm_mdl


def _physics(seq):
    sys.path.insert(0, CODE_DIR)
    from physics_baseline import compute_physics_features
    f = compute_physics_features(seq)
    return np.array([f[x] for x in FEATS], float)


def _featurize(seqs):
    import torch
    tok, mdl = _load_esm()
    X = []
    with torch.no_grad():
        for i in range(0, len(seqs), 16):
            chunk = seqs[i:i + 16]
            inp = tok(chunk, return_tensors="pt", padding=True)
            reps = mdl(**inp).last_hidden_state[:, 1:-1, :].mean(dim=1).numpy()
            phys = np.array([_physics(s) for s in chunk], float)
            X.append(np.hstack([reps, phys]))
    return np.concatenate(X)


def _predict(seqs):
    model, scaler, meta = _load_assets()
    X = _featurize(seqs)
    raw = model.predict(scaler.transform(X))
    LO, HI = -2.7, 0.0
    amp = np.clip((raw - LO) / (HI - LO), 0, 1)
    return [{"sequence": s, "AMP_score": round(float(a), 4),
             "model": meta["model_name"], "version": meta["version"],
             "warning": "small-data research prototype; requires experimental validation"}
            for s, a in zip(seqs, amp)]


def _validate_sequence(s):
    if not s:
        return False, "sequence is empty"
    s = s.strip().upper()
    if len(s) > MAX_SEQ_LEN:
        return False, "sequence too long"
    bad = set(s) - CANON
    if bad:
        return False, "invalid residues: " + "".join(sorted(bad))[:20]
    return True, ""


@app.route("/")
def index():
    _load_assets()
    return render_template("index.html", meta=_meta)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "V21_AMP_Hybrid_Ridge_v1"})


@app.route("/api/predict", methods=["POST"])
def predict_single():
    data = request.get_json(silent=True) or {}
    seq = (data.get("sequence") or "").strip().upper()
    ok, msg = _validate_sequence(seq)
    if not ok:
        return jsonify({"error": msg}), 400
    try:
        return jsonify(_predict([seq])[0])
    except Exception as e:
        return jsonify({"error": "prediction failed: " + str(e)}), 500


@app.route("/api/batch", methods=["POST"])
def predict_batch():
    if "file" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "only .csv allowed"}), 400
    try:
        text = f.read().decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
        seqs, errors = [], []
        for i, r in enumerate(rows):
            s = (r.get("sequence") or "").strip().upper()
            ok, msg = _validate_sequence(s)
            if not ok:
                errors.append({"row": i + 2, "error": msg})
                continue
            seqs.append(s)
        if len(seqs) > MAX_BATCH:
            return jsonify({"error": "too many sequences"}), 400
        if not seqs:
            return jsonify({"error": "no valid sequences", "detail": errors}), 400
        results = _predict(seqs)
        return jsonify({"count": len(results), "results": results, "validation_errors": errors})
    except Exception as e:
        return jsonify({"error": "batch failed: " + str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)), debug=False)
