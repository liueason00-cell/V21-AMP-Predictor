#!/usr/bin/env python3
"""
V21 AMP Predictor LITE — Flask Web Application
=============================================
在线 AMP 候选排序预测（V21D-LITE，physics-only 9 维 Ridge）。

修复：原版 app.py 在线加载 ESM-2（torch+transformers ~200MB+），
     导致 Render 512MB 免费实例 OOM（"Ran out of memory"）。

本 LITE 版：
  - 只用 frozen physics descriptors（9 维）+ StandardScaler + Ridge
  - 无 torch / transformers / ESM 依赖
  - 单序列预测 <10ms，内存 <150MB

文件：
  / 首页（单条预测 + 批量 CSV）
  /api/predict  POST {"sequence":"..."} → AMP_score
  /api/batch    POST CSV（sequence 列）
  /api/health
"""
import os, io, csv, json, pickle, sys
import numpy as np
from flask import Flask, request, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 模型文件（自包含部署；兼容模型在 model/ 下）
_MODEL_PKL = os.path.join(BASE_DIR, "model", "amp_model_lite.pkl")
_SCALER_PKL = os.path.join(BASE_DIR, "model", "scaler_lite.pkl")
_META_JSON = os.path.join(BASE_DIR, "model", "model_metadata.json")
CODE_DIR = BASE_DIR   # physics_baseline.py 与本文件同目录

FEATS = ["length", "net_charge", "charge_density", "hydrophobic_fraction",
         "aromatic_fraction", "polar_fraction", "molecular_weight",
         "hydrophobic_moment", "amphipathicity_indicator"]
CANON = set("ACDEFGHIKLMNPQRSTVWY")
MAX_BATCH, MAX_SEQ_LEN = 200, 200

app = Flask(__name__)
_model = _scaler = _meta = None


# 全局错误处理：确保任何异常/404/500 都返回 JSON（而非 Flask 默认 HTML）
# 前端 fetch 只解析 JSON；HTML 错误页会导致 SyntaxError。
@app.errorhandler(Exception)
def _handle_exception(e):
    import traceback
    traceback.print_exc()
    return jsonify({"error": "internal server error", "detail": str(e)}), 500


@app.errorhandler(404)
def _handle_404(e):
    return jsonify({"error": "not found"}), 404


@app.errorhandler(400)
def _handle_400(e):
    return jsonify({"error": "bad request"}), 400


def _load():
    """延迟加载 lite 模型（首次请求时）。"""
    global _model, _scaler, _meta
    if _model is None:
        with open(_MODEL_PKL, "rb") as f:
            _model = pickle.load(f)
        with open(_SCALER_PKL, "rb") as f:
            _scaler = pickle.load(f)
        if os.path.exists(_META_JSON):
            with open(_META_JSON) as f:
                _meta = json.load(f)
        else:
            _meta = {"model_name": "V21_AMP_Hybrid_Ridge_v1_LITE", "version": "1.0-lite"}
    return _model, _scaler, _meta


def _physics(seq):
    """9 维 frozen physics features（无外部依赖）。"""
    sys.path.insert(0, CODE_DIR)
    from physics_baseline import compute_physics_features
    f = compute_physics_features(seq)
    return np.array([f[x] for x in FEATS], float)


def _predict(seqs):
    """physics-only 推理：X(9)→scaler→Ridge→AMP_score。"""
    model, scaler, meta = _load()
    X = np.array([_physics(s) for s in seqs], float)
    if model.n_features_in_ == 489:
        # 若误用完整 hybrid 模型（489 维），报出明确错误
        raise RuntimeError("amp_model 为 hybrid(489)。请运行 build_lite_model.py 生成 LITE 模型")
    raw = model.predict(scaler.transform(X))   # -log10(MIC)
    LO, HI = -2.7, 0.0
    amp = np.clip((raw - LO) / (HI - LO), 0, 1)
    return [{"sequence": s, "AMP_score": round(float(a), 4),
             "model": meta.get("model_name", "V21D-LITE"),
             "version": meta.get("version", "1.0-lite"),
             "warning": "small-data research prototype (physics-only); requires experimental validation"}
            for s, a in zip(seqs, amp)]


def _validate(s):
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
    _load()
    return render_template("index.html", meta=_meta)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "V21D-LITE", "mode": "physics-only"})


@app.route("/api/predict", methods=["POST"])
def predict_single():
    data = request.get_json(silent=True) or {}
    seq = (data.get("sequence") or "").strip().upper()
    ok, msg = _validate(seq)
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
            ok, msg = _validate(s)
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