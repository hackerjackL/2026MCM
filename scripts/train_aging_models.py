import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def fit_alpha_from_series(n, q):
    n = np.asarray(n, dtype=float)
    q = np.asarray(q, dtype=float)
    ok = np.isfinite(n) & np.isfinite(q) & (n >= 0)
    n = n[ok]
    q = q[ok]
    if n.size < 3:
        return None
    q0 = float(q[0])
    if q0 <= 0:
        return None
    x = np.sqrt(np.maximum(n, 0.0))
    y = np.clip(1.0 - (q / q0), 0.0, 0.9)
    denom = float(np.dot(x, x))
    if denom <= 0:
        return None
    alpha = float(np.dot(x, y) / denom)
    return {"alpha": alpha, "q0": q0}


def fit_beta_from_series(n, r):
    n = np.asarray(n, dtype=float)
    r = np.asarray(r, dtype=float)
    ok = np.isfinite(n) & np.isfinite(r) & (n >= 0)
    n = n[ok]
    r = r[ok]
    if n.size < 3:
        return None
    r0 = float(r[0])
    if r0 <= 0:
        return None
    x = np.maximum(n, 0.0)
    y = np.clip((r / r0) - 1.0, 0.0, 10.0)
    denom = float(np.dot(x, x))
    if denom <= 0:
        return None
    beta = float(np.dot(x, y) / denom)
    return {"beta": beta, "r0": r0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", default="data/processed/aging_features.csv")
    parser.add_argument("--out_json", default="data/processed/aging_model.json")
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    if "tp" not in df.columns:
        raise RuntimeError("aging_features.csv missing tp column")

    df = df[df["meas_type"].isin(["CU", "exCU", "AT"])].copy()
    df["meas_index"] = pd.to_numeric(df["meas_index"], errors="coerce")
    df["Q_mean_ah"] = pd.to_numeric(df.get("Q_mean_ah", np.nan), errors="coerce")
    df["rdc_ohm_10s"] = pd.to_numeric(df.get("rdc_ohm_10s", np.nan), errors="coerce")

    per_tp = {}
    alphas = []
    betas = []
    for tp, g in df.groupby("tp"):
        g = g.sort_values("meas_index")
        n0 = float(g["meas_index"].min())
        n = (g["meas_index"].values.astype(float) - n0).astype(float)

        q = g["Q_mean_ah"].values.astype(float)
        res_a = fit_alpha_from_series(n, q)

        r = g["rdc_ohm_10s"].values.astype(float)
        res_b = fit_beta_from_series(n, r)

        entry = {"tp": tp, "n0": n0}
        if res_a is not None and np.isfinite(res_a["alpha"]) and res_a["alpha"] >= 0:
            entry.update({"alpha_fade": res_a["alpha"], "q0_ah": res_a["q0"]})
            alphas.append(res_a["alpha"])
        if res_b is not None and np.isfinite(res_b["beta"]) and res_b["beta"] >= 0:
            entry.update({"beta_growth": res_b["beta"], "r0_ohm": res_b["r0"]})
            betas.append(res_b["beta"])

        per_tp[tp] = entry

    alpha_global = float(np.median(alphas)) if len(alphas) else None
    beta_global = float(np.median(betas)) if len(betas) else None

    model = {
        "definition": {
            "q_scale": "1 - alpha * sqrt(n)",
            "r_scale": "1 + beta * n",
            "n": "measurement_index - min_measurement_index_per_tp",
            "source": "Multi-Stage_Aging_Study CU/exCU files",
        },
        "alpha_fade_global": alpha_global,
        "beta_growth_global": beta_global,
        "per_tp": per_tp,
        "n_tp": int(len(per_tp)),
        "n_alpha": int(len(alphas)),
        "n_beta": int(len(betas)),
    }

    os.makedirs(Path(args.out_json).parent, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)

    print(f"Saved: {args.out_json}")
    print(f"alpha_fade_global={alpha_global} (n={len(alphas)})")
    print(f"beta_growth_global={beta_global} (n={len(betas)})")


if __name__ == "__main__":
    main()
