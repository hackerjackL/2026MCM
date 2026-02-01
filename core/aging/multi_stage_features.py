import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def import_datafile_csv(file_path, encoding="iso-8859-1", usecols=None):
    df = pd.read_csv(file_path, encoding=encoding, usecols=usecols)
    if "run_time" in df.columns:
        first_run_time = df["run_time"].iloc[0]
        if first_run_time is not None and ":" in str(first_run_time):
            df["run_time"] = timestamp_to_seconds(df["run_time"])
        df["run_time"] = df["run_time"] - float(df["run_time"].iloc[0])
    return df


def timestamp_to_seconds(timestamp):
    seconds = pd.to_timedelta(timestamp)
    seconds = seconds / np.timedelta64(1, "s")
    return seconds.astype(float)


def q_calc(df):
    dt = df["run_time"].diff().fillna(0).astype(float).values
    cur = df["c_cur"].astype(float).values
    q = np.cumsum(dt * cur)
    return q


def df_capacity(df):
    m1 = (df["step_type"] == 21) & (df["c_cur"] > 0)
    m2 = (df["step_type"] == 22) & (df["c_cur"] < 0)
    return df[m1 | m2]


def capacity(df):
    df_ch = df[(df["step_type"] == 21) & (df["c_cur"] > 0)]
    df_dch = df[(df["step_type"] == 22) & (df["c_cur"] < 0)]

    q_ch = q_calc(df_ch)
    q_dch = q_calc(df_dch)

    if q_ch.size < 2 or q_dch.size < 2:
        return None

    capa_ch_ah = (q_ch[-1] - q_ch[0]) / 3600.0
    capa_dch_ah = (q_dch[0] - q_dch[-1]) / 3600.0
    capa_mean_ah = 0.5 * (capa_ch_ah + capa_dch_ah)
    return {
        "Q_mean_ah": float(capa_mean_ah),
        "Q_ch_ah": float(capa_ch_ah),
        "Q_dch_ah": float(capa_dch_ah),
    }


def df_ocv(df):
    return df[(df["step_type"] == 31) | (df["step_type"] == 32)]


def ocv_curve(df, enable_filter=False, polyorder=3, soc_points=1001):
    df_dch = df[df["step_type"] == 32]
    df_ch = df[df["step_type"] == 31]
    if df_dch.empty or df_ch.empty:
        return None

    v_dch = df_dch["c_vol"].astype(float).values
    v_ch = df_ch["c_vol"].astype(float).values

    soc_dch = np.linspace(100.0, 0.0, num=v_dch.size)
    soc_ch = np.linspace(0.0, 100.0, num=v_ch.size)
    soc = np.linspace(0.0, 100.0, num=soc_points)

    # Use np.interp instead of griddata for significantly better performance
    ocv_dch = np.interp(soc, soc_dch[::-1], v_dch[::-1]) if soc_dch[0] > soc_dch[-1] else np.interp(soc, soc_dch, v_dch)
    ocv_ch = np.interp(soc, soc_ch[::-1], v_ch[::-1]) if soc_ch[0] > soc_ch[-1] else np.interp(soc, soc_ch, v_ch)

    if enable_filter:
        window_size = max(5, int(len(ocv_dch) * 0.01) | 1)
        ocv_dch = savgol_filter(ocv_dch, window_size, polyorder)
        ocv_ch = savgol_filter(ocv_ch, window_size, polyorder)

    ocv = 0.5 * (ocv_dch + ocv_ch)
    return {
        "soc_pct": soc.astype(float),
        "ocv_v": ocv.astype(float),
        "ocv_ch_v": ocv_ch.astype(float),
        "ocv_dch_v": ocv_dch.astype(float),
    }


def dva_curve(ocv_v, soc_pct, smooth=True):
    soc = np.asarray(soc_pct, dtype=float)
    ocv = np.asarray(ocv_v, dtype=float)
    d = np.diff(ocv) / np.maximum(np.diff(soc), 1e-12)
    d = np.concatenate([d, d[-1:]])
    if smooth and d.size >= 51:
        d = savgol_filter(d, 51, 3)
    return d.astype(float)


def build_ocv_capacity_functions(ocv_result, q_ref_ah):
    if ocv_result is None or q_ref_ah is None or q_ref_ah <= 0:
        return None
    soc = ocv_result["soc_pct"] / 100.0
    ocv = ocv_result["ocv_v"]
    cap = soc * float(q_ref_ah)

    order = np.argsort(cap)
    cap = cap[order]
    ocv = ocv[order]

    cap_min, cap_max = float(np.min(cap)), float(np.max(cap))
    ocv_min, ocv_max = float(np.min(ocv)), float(np.max(ocv))

    def f_ocv(capacity_ah):
        x = np.asarray(capacity_ah, dtype=float)
        x = np.clip(x, cap_min, cap_max)
        return np.interp(x, cap, ocv)

    def f_capacity(ocv_v):
        y = np.asarray(ocv_v, dtype=float)
        y = np.clip(y, ocv_min, ocv_max)
        ocv_sorted_idx = np.argsort(ocv)
        return np.interp(y, ocv[ocv_sorted_idx], cap[ocv_sorted_idx])

    return {"f_ocv(capacity)": f_ocv, "f_capacity(ocv)": f_capacity}


def df_single_pulse(df, extend_pulse=(0.0, 0.0), v_trigger=0.005, cur_change=1.0):
    df = df[["run_time", "c_vol", "c_cur", "step_type"]].copy()
    df["run_time"] = df["run_time"].astype(float)
    df["c_vol"] = df["c_vol"].astype(float)
    df["c_cur"] = df["c_cur"].astype(float)

    c_vol0 = float(df["c_vol"].iloc[0])
    trigger_idx = int(((df["c_vol"] - c_vol0).abs() >= v_trigger).idxmax())
    if trigger_idx <= 1:
        return None

    current_changes = (df["c_cur"].diff().abs() > cur_change)
    change_idx = current_changes.index[current_changes].to_list()
    if len(change_idx) < 2:
        return None

    pulse_idx_0 = change_idx[0]
    pulse_idx_1 = change_idx[-1]

    t_before, t_after = extend_pulse
    t0 = float(df.loc[pulse_idx_0, "run_time"]) - max(0.0, float(t_before))
    t1 = float(df.loc[pulse_idx_1, "run_time"]) + max(0.0, float(t_after))

    out = df[(df["run_time"] >= t0) & (df["run_time"] <= t1)].reset_index(drop=True)
    out["run_time"] = out["run_time"] - float(out["run_time"].iloc[0])
    return out


def rdc_extract(df_pulse, ocv_fcns=None, t_s=10.0, v_trigger=0.005, cur_change=1.0):
    if df_pulse is None or df_pulse.empty:
        return None

    df = df_pulse.copy()
    if df.empty:
        return None
    c_vol0_raw = float(df["c_vol"].iloc[0])
    trigger_idx = int(((df["c_vol"] - c_vol0_raw).abs() >= v_trigger).idxmax())
    if trigger_idx <= 1:
        return None

    c_vol0 = float(np.median(df["c_vol"].iloc[: max(trigger_idx - 1, 1)].values))

    c_capa0 = 0.0
    if ocv_fcns is not None:
        c_capa0 = float(np.asarray(ocv_fcns["f_capacity(ocv)"](c_vol0)).reshape(-1)[0])

    current_changes = (df["c_cur"].diff().abs() > cur_change)
    change_idx = current_changes.index[current_changes].to_list()
    if len(change_idx) < 2:
        return None

    pulse_idx_0 = change_idx[0]
    pulse_idx_1 = change_idx[-1]
    df = df.iloc[max(pulse_idx_0 - 1, 0) : pulse_idx_1 + 1].reset_index(drop=True)
    if df.empty:
        return None
    df["run_time"] = df["run_time"] - float(df["run_time"].iloc[0])

    if float(df["run_time"].iloc[-1]) < float(t_s):
        return None

    df["q_ah"] = q_calc(df) / 3600.0
    time_end_index = int(np.where(df["run_time"].values <= float(t_s))[0][-1])

    v_t = float(df["c_vol"].iloc[time_end_index])
    i_pulse = float(np.median(df["c_cur"].iloc[: time_end_index + 1].values))
    if abs(i_pulse) < 1e-6:
        return None

    if time_end_index >= 10 and abs(float(df["c_cur"].iloc[time_end_index - 10])) < abs(0.9 * i_pulse):
        return None

    v_t_corr = v_t
    if ocv_fcns is not None:
        c_capa1 = float(df["q_ah"].iloc[time_end_index]) + c_capa0
        delta_ocv = float(np.asarray(ocv_fcns["f_ocv(capacity)"](c_capa1)).reshape(-1)[0]) - c_vol0
        v_t_corr = v_t - delta_ocv

    rdc = abs((v_t_corr - c_vol0) / i_pulse)
    return {"RDC_ohm": float(rdc), "I_pulse_a": float(i_pulse)}


def dva_peaks(soc_pct, dva, k=3):
    soc = np.asarray(soc_pct, dtype=float)
    d = np.asarray(dva, dtype=float)
    if soc.size != d.size or soc.size == 0:
        return []
    mask = (soc >= 5.0) & (soc <= 95.0) & np.isfinite(d) & np.isfinite(soc)
    if mask.sum() < 10:
        return []
    dd = np.abs(d.copy())
    dd[~mask] = -np.inf
    idx = np.argsort(dd)[-int(k) :][::-1]
    idx = [i for i in idx if np.isfinite(dd[i]) and dd[i] > 0]
    return [float(soc[i]) for i in idx]
