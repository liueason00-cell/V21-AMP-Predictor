#!/usr/bin/env python3
"""
V21-A Physics Baseline
=======================
Computes the frozen V19-A physics feature vector for any peptide sequence.

Feature set (26 features, FROZEN from PHYSICS_PRIOR_GOVERNANCE_V19A.json):
  - length
  - net_charge
  - charge_density
  - hydrophobic_fraction
  - aromatic_fraction
  - polar_fraction
  - composition_{A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y}

Extended features (V21-A additions for baseline scoring):
  - molecular_weight
  - hydrophobic_moment
  - amphipathicity_indicator

Direction policy (FROZEN):
  No universal monotonic direction asserted. The prior is a RELATIVE RANKING
  score, not an absolute activity predictor.

Usage:
    from physics_baseline import compute_physics_features, compute_physics_score
"""

import math, json, os
from collections import Counter

# ── Amino acid parameters ───────────────────────────────────────────────────
AA_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}

# Eisenberg consensus hydrophobicity scale
HYDROPHOBICITY = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "E": -0.74, "Q": -0.85, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

HYDROPHOBIC = set("AVILMFWY")
AROMATIC = set("FWY")
POLAR = set("STNQ")

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

# V19-A net charge formula: free termini (N +1, C -1) cancel in the baseline
# K + R + 0.1*H - D - E. Amidation must be handled upstream if C-term modified.
CHARGE_N_TERM = 1.0
CHARGE_C_TERM = -1.0


def canonical_seq(seq):
    if not seq:
        return None
    s = seq.strip().upper()
    if not s or not all(ch in CANONICAL for ch in s):
        return None
    return s


def compute_physics_features(seq):
    """Compute the V21-A physics feature vector.

    Returns dict with all 26 frozen features + 3 extended features.
    Raises ValueError if sequence contains non-canonical residues.
    """
    s = canonical_seq(seq)
    if s is None:
        raise ValueError(f"Non-canonical sequence: {seq!r}")

    n = len(s)
    counts = Counter(s)
    n_hydrophobic = sum(counts.get(aa, 0) for aa in HYDROPHOBIC)
    n_aromatic = sum(counts.get(aa, 0) for aa in AROMATIC)
    n_polar = sum(counts.get(aa, 0) for aa in POLAR)

    # Frozen net charge formula (V19A)
    net_charge = CHARGE_N_TERM + CHARGE_C_TERM
    net_charge += counts.get("K", 0) + counts.get("R", 0)
    net_charge += 0.1 * counts.get("H", 0)
    net_charge -= counts.get("D", 0) + counts.get("E", 0)

    features = {
        "length": n,
        "net_charge": net_charge,
        "charge_density": net_charge / n if n > 0 else 0.0,
        "hydrophobic_fraction": n_hydrophobic / n if n > 0 else 0.0,
        "aromatic_fraction": n_aromatic / n if n > 0 else 0.0,
        "polar_fraction": n_polar / n if n > 0 else 0.0,
    }

    for aa in "ACDEFGHIKLMNPQRSTVWY":
        features[f"composition_{aa}"] = counts.get(aa, 0) / n if n > 0 else 0.0

    # Extended features
    features["molecular_weight"] = sum(AA_MASS.get(aa, 0) for aa in s)
    hm = _hydrophobic_moment(s)
    features["hydrophobic_moment"] = hm
    features["amphipathicity_indicator"] = 1.0 if hm > 0.25 else 0.0

    return features


def _hydrophobic_moment(s, angle=100.0):
    """Eisenberg hydrophobic moment. Higher = more amphipathic."""
    if len(s) < 3:
        return 0.0
    rad = math.radians(angle)
    mx = my = 0.0
    for i, aa in enumerate(s):
        h = HYDROPHOBICITY.get(aa, 0.0)
        mx += h * math.cos(i * rad)
        my += h * math.sin(i * rad)
    return math.sqrt(mx * mx + my * my) / len(s)


def load_physics_prior(path):
    """Load the frozen V19-A physics prior governance."""
    with open(path, "r") as f:
        return json.load(f)


def compute_physics_score(seq, prior_path):
    """Apply the frozen ridge prior (standardized weights) to compute a relative
    ranking score.

    NOTE: This reproduces the frozen formula. It is NOT re-fit.
    """
    feat = compute_physics_features(seq)
    prior = load_physics_prior(prior_path)
    model = prior["candidate_ranking_all_evidence_fit"]["model"]

    mean = model["standardization_mean"]
    scale = model["standardization_scale"]
    weights = model["standardized_weights"]
    inter = model["intercept_in_standardized_space"]

    names = model["feature_names"]
    z = 0.0
    for i, name in enumerate(names):
        x = feat.get(name, 0.0)
        if scale[i] != 0:
            z += ((x - mean[i]) / scale[i]) * weights[i]

    return inter + z


if __name__ == "__main__":
    import sys
    test = sys.argv[1] if len(sys.argv) > 1 else "VRRFAWWWAFLRR"
    try:
        feat = compute_physics_features(test)
        print(json.dumps(feat, indent=2))
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)