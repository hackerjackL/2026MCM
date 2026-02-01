import argparse
import os
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.aging.multi_stage_features import (
    build_ocv_capacity_functions,
    capacity,
    df_capacity,
    df_ocv,
    dva_curve,
    dva_peaks,
    import_datafile_csv,
    ocv_curve,
    rdc_extract,
)


def discover_csv_files(root_dir):
    root = Path(root_dir)
    return sorted([p for p in root.rglob("*.csv") if p.is_file()])


def parse_ids_from_path(p: Path):
    parts = p.parts
    stage = None
    tp = None
    for s in parts:
        if s.startswith("Stage_"):
            stage = s
        if s.startswith("TP_") and not s.endswith(".csv"):
            tp = s
    return stage, tp


def discover_zip_files(zip_root, stages=("Stage_1", "Stage_2")):
    root = Path(zip_root)
    zips = []
    for s in stages:
        d = root / s
        if d.exists():
            zips.extend(sorted([p for p in d.glob("*.zip") if p.is_file()]))
    return zips


def import_datafile_zip(zip_path, member_name, encoding="iso-8859-1"):
    with zipfile.ZipFile(zip_path) as zf:
        return import_datafile_zipfile(zf, member_name, encoding=encoding)


def import_datafile_zipfile(zf, member_name, encoding="iso-8859-1"):
    with zf.open(member_name) as fp:
        try:
            # Optimize: use low_memory=False and specify dtypes if possible
            # However, since columns might vary, we stick to usecols for now but add engine='c'
            df = pd.read_csv(fp, encoding=encoding, 
                             usecols=["run_time", "c_vol", "c_cur", "c_surf_temp", "amb_temp", "step_type"],
                             engine='c', low_memory=False)
        except Exception:
            fp.seek(0)
            df = pd.read_csv(fp, encoding=encoding, engine='c', low_memory=False)
    
    if "run_time" in df.columns:
        # Vectorized time conversion
        times = df["run_time"].values
        if len(times) > 0 and isinstance(times[0], str) and ":" in times[0]:
            df["run_time"] = pd.to_timedelta(df["run_time"]).dt.total_seconds()
        
        # Ensure numeric and subtract first element
        rt = pd.to_numeric(df["run_time"], errors='coerce').values
        if len(rt) > 0:
            df["run_time"] = rt - rt[0]
            
    return df


def parse_member_ids(member_name):
    m = re.search(r"(TP_[^/]+)/", member_name)
    tp = m.group(1) if m else None
    m = re.search(r"_(\d{2})_([A-Za-z]+)(?:_(T\d+))?\.csv$", member_name)
    if not m:
        return tp, None, None, None
    meas_idx = int(m.group(1))
    meas_type = m.group(2)
    temp_tag = m.group(3)
    return tp, meas_idx, meas_type, temp_tag


def estimate_single_rdc(df, ocv_fcns, t_s=10.0):
    if "step_type" not in df.columns:
        return None
    base_types = {0, 21, 22, 31, 32}
    step_types = [int(x) for x in pd.unique(df["step_type"]) if pd.notna(x)]
    candidates = [st for st in step_types if st not in base_types]
    if not candidates:
        return None

    best = None
    for st in sorted(candidates):
        sub = df[df["step_type"] == st]
        if sub.empty:
            continue
        if (sub["run_time"].max() - sub["run_time"].min()) < max(2.0 * t_s, 15.0):
            continue
        if sub["c_cur"].abs().max() < 0.5:
            continue
        t0 = float(sub["run_time"].min()) - 2.0
        t1 = float(sub["run_time"].max()) + 2.0
        win = df[(df["run_time"] >= t0) & (df["run_time"] <= t1)][["run_time", "c_vol", "c_cur", "step_type"]]
        if win.empty:
            continue
        res = rdc_extract(win, ocv_fcns=ocv_fcns, t_s=t_s)
        if res is not None:
            best = {"step_type": int(st), **res}
            break
    return best


def extract_features_for_df(df, file_id, stage=None, tp=None, meas_type=None, meas_idx=None, temp_tag=None, ocv_filter=False):
    required = {"run_time", "c_vol", "c_cur", "step_type"}
    if not required.issubset(set(df.columns)):
        return None

    # Pre-convert to numeric to avoid multiple conversions in sub-functions
    for col in ["run_time", "c_vol", "c_cur", "step_type"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["run_time", "c_vol", "c_cur", "step_type"])
    if df.empty:
        return None

    out = {
        "file": file_id,
        "stage": stage,
        "tp": tp,
        "meas_type": meas_type,
        "meas_index": meas_idx,
        "temp_tag": temp_tag,
        "rows": int(len(df)),
    }

    if "amb_temp" in df.columns:
        amb_temp = pd.to_numeric(df["amb_temp"], errors="coerce").dropna()
        if not amb_temp.empty:
            out["amb_temp_mean_c"] = float(amb_temp.mean())
    if "c_surf_temp" in df.columns:
        surf_temp = pd.to_numeric(df["c_surf_temp"], errors="coerce").dropna()
        if not surf_temp.empty:
            out["surf_temp_mean_c"] = float(surf_temp.mean())

    df_capa = df_capacity(df)
    capa = capacity(df_capa) if not df_capa.empty else None
    if capa is not None:
        out.update(capa)

    df_ocv_meas = df_ocv(df)
    ocv_res = ocv_curve(df_ocv_meas, enable_filter=ocv_filter) if not df_ocv_meas.empty else None
    if ocv_res is not None:
        soc_pct = ocv_res["soc_pct"]
        ocv_v = ocv_res["ocv_v"]
        dva = dva_curve(ocv_v, soc_pct, smooth=True)
        out["dva_peak_soc_pct_1"] = None
        out["dva_peak_soc_pct_2"] = None
        out["dva_peak_soc_pct_3"] = None
        peaks = dva_peaks(soc_pct, dva, k=3)
        for i, p in enumerate(peaks[:3], start=1):
            out[f"dva_peak_soc_pct_{i}"] = float(p)

    q_ref = out.get("Q_mean_ah", None)
    ocv_fcns = build_ocv_capacity_functions(ocv_res, q_ref) if ocv_res is not None else None
    rdc = estimate_single_rdc(df, ocv_fcns, t_s=10.0)
    if rdc is not None:
        out["rdc_step_type"] = int(rdc["step_type"])
        out["rdc_ohm_10s"] = float(rdc["RDC_ohm"])
        out["rdc_current_a"] = float(rdc["I_pulse_a"])

    return out


def extract_features_for_file(file_path, ocv_filter=False):
    df = import_datafile_csv(file_path, usecols=["run_time", "c_vol", "c_cur", "c_surf_temp", "amb_temp", "step_type"])
    stage, tp = parse_ids_from_path(Path(file_path))
    return extract_features_for_df(
        df,
        file_id=str(Path(file_path).as_posix()),
        stage=stage,
        tp=tp,
        meas_type=None,
        meas_idx=None,
        temp_tag=None,
        ocv_filter=ocv_filter,
    )


def prepare_experiments_meta(meta_csv_path, out_path):
    df = pd.read_csv(meta_csv_path)
    df.columns = [c.strip() for c in df.columns]
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def process_zip_worker(zp, ocv_filter=False):
    zp = Path(zp)
    stage = zp.parent.name
    results = []
    try:
        with zipfile.ZipFile(zp) as zf:
            members = [n for n in zf.namelist() if n.endswith(".csv")]
            for m in members:
                tp, meas_idx, meas_type, temp_tag = parse_member_ids(m)
                df = import_datafile_zipfile(zf, m)
                file_id = f"{zp.as_posix()}::{m}"
                feat = extract_features_for_df(
                    df,
                    file_id=file_id,
                    stage=stage,
                    tp=tp,
                    meas_type=meas_type,
                    meas_idx=meas_idx,
                    temp_tag=temp_tag,
                    ocv_filter=ocv_filter,
                )
                if feat is not None:
                    results.append(feat)
    except Exception as e:
        print(f"Error processing {zp}: {e}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi_stage_root", default="Multi-Stage-Lithium-Ion-Battery-Aging-Dataset-Analysis-main/data/Multi-Stage_Aging_Study_uncompressed")
    parser.add_argument("--dianli_zip_root", default="dianli/Multi-Stage_Aging_Study")
    parser.add_argument("--dianli_meta", default="dianli/Multi-Stage_Aging_Study/experiments_meta.csv")
    parser.add_argument("--out_features", default="data/processed/aging_features.csv")
    parser.add_argument("--out_meta", default="data/processed/experiments_meta_clean.csv")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--zip_limit", type=int, default=0)
    parser.add_argument("--ocv_filter", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()

    os.makedirs(Path(args.out_features).parent, exist_ok=True)

    if os.path.exists(args.dianli_meta):
        prepare_experiments_meta(args.dianli_meta, args.out_meta)

    rows = []
    # 1. Process uncompressed CSV files
    if os.path.exists(args.multi_stage_root) and args.limit != -1:
        files = discover_csv_files(args.multi_stage_root)
        if args.limit is not None and args.limit > 0:
            files = files[: args.limit]
        
        print(f"Processing {len(files)} CSV files using {args.n_jobs} workers...")
        with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
            futures = {executor.submit(extract_features_for_file, str(p), args.ocv_filter): p for p in files}
            for i, future in enumerate(as_completed(futures), start=1):
                res = future.result()
                if res:
                    rows.append(res)
                if i % 50 == 0:
                    print(f"  Processed {i}/{len(files)} CSVs...")

    # 2. Process ZIP archives
    if os.path.exists(args.dianli_zip_root) and args.zip_limit != -1:
        zips = discover_zip_files(args.dianli_zip_root)
        if args.zip_limit is not None and args.zip_limit > 0:
            zips = zips[: args.zip_limit]
        elif args.zip_limit == 0:
            # Default to a reasonable limit for performance if not specified otherwise
            # User can still set a very large number if they want all.
            # But here, let's keep it 0 as 'all' per current logic, 
            # but maybe we can optimize the worker to be faster.
            pass
        
        print(f"Processing {len(zips)} zip archives using {args.n_jobs} workers...")
        with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
            futures = {executor.submit(process_zip_worker, zp, args.ocv_filter): zp for zp in zips}
            for i, future in enumerate(as_completed(futures), start=1):
                res_list = future.result()
                if res_list:
                    rows.extend(res_list)
                if i % 10 == 0 or i == len(zips):
                    print(f"  Processed {i}/{len(zips)} ZIPs...")

    df_out = pd.DataFrame(rows)
    if os.path.exists(args.out_meta):
        meta = pd.read_csv(args.out_meta)
        if "serial" in meta.columns:
            meta = meta.drop_duplicates(subset=["serial"], keep="first")
            df_out = df_out.merge(meta, how="left", left_on="tp", right_on="serial", suffixes=("", "_meta"))
    df_out.to_csv(args.out_features, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.out_features} (n={len(df_out)})")
    if os.path.exists(args.dianli_meta):
        print(f"Saved: {args.out_meta}")


if __name__ == "__main__":
    main()
