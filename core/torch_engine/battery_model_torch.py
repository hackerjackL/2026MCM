import torch
import torch.nn as nn
import numpy as np

class BatteryModelTorch(nn.Module):
    def __init__(self, params_data, config):
        super().__init__()
        self.config = config
        ocv_soc = params_data["ocv_soc"]
        params_2d = params_data["params_2d"]

        self.register_buffer("temp_axis", torch.tensor(params_2d["temp_axis"], dtype=torch.float32))
        self.register_buffer("soc_axis", torch.tensor(params_2d["soc_axis"], dtype=torch.float32))
        self.register_buffer("ocv_soc_axis", torch.tensor(ocv_soc["soc"], dtype=torch.float32))

        self.register_buffer("r0_map", torch.tensor(np.array(params_2d["r0"]), dtype=torch.float32))

        if "rp1" in params_2d and "cp1" in params_2d and "rp2" in params_2d and "cp2" in params_2d:
            self.register_buffer("rp1_map", torch.tensor(np.array(params_2d["rp1"]), dtype=torch.float32))
            self.register_buffer("cp1_map", torch.tensor(np.array(params_2d["cp1"]), dtype=torch.float32))
            self.register_buffer("rp2_map", torch.tensor(np.array(params_2d["rp2"]), dtype=torch.float32))
            self.register_buffer("cp2_map", torch.tensor(np.array(params_2d["cp2"]), dtype=torch.float32))
        else:
            rp = torch.tensor(np.array(params_2d["rp"]), dtype=torch.float32)
            cp = torch.tensor(np.array(params_2d["cp"]), dtype=torch.float32)
            self.register_buffer("rp1_map", rp)
            self.register_buffer("cp1_map", cp)
            self.register_buffer("rp2_map", rp * 0.5)
            self.register_buffer("cp2_map", cp * 2.0)

        self.register_buffer("ocv_map", torch.tensor(np.array(ocv_soc["ocv"]), dtype=torch.float32))

        self.capacity_coulomb = (config["battery"]["nominal_capacity_mah"] / 1000.0) * 3600.0
        self.i_ref = 1.0
        self.peukert_k = float(params_data.get("peukert_k", 1.0))
        self.r_extrap_beta = 0.025

    def get_params(self, soc, temp):
        soc = torch.clamp(soc, 0.0, 1.0)

        t_min = self.temp_axis[0]
        t_max = self.temp_axis[-1]
        t_clip = torch.clamp(temp, t_min.item(), t_max.item())
        t_delta = temp - t_clip
        r_scale = torch.exp(-self.r_extrap_beta * t_delta)

        def bracket(axis, x):
            idx = torch.searchsorted(axis, x, right=True) - 1
            idx = torch.clamp(idx, 0, axis.numel() - 2)
            x0 = axis[idx]
            x1 = axis[idx + 1]
            w = (x - x0) / (x1 - x0)
            w = torch.clamp(w, 0.0, 1.0)
            return idx, idx + 1, w

        t0, t1, wt = bracket(self.temp_axis, t_clip)
        soc_bins = self.soc_axis.numel()
        soc_scaled = soc * (soc_bins - 1)
        s0 = torch.floor(soc_scaled).long()
        s0 = torch.clamp(s0, 0, soc_bins - 2)
        s1 = s0 + 1
        ws = soc_scaled - s0.to(soc_scaled.dtype)
        ws = torch.clamp(ws, 0.0, 1.0)

        def interp_2d(map_tensor):
            v00 = map_tensor[t0, s0]
            v01 = map_tensor[t0, s1]
            v10 = map_tensor[t1, s0]
            v11 = map_tensor[t1, s1]
            v0 = v00 * (1.0 - ws) + v01 * ws
            v1 = v10 * (1.0 - ws) + v11 * ws
            return v0 * (1.0 - wt) + v1 * wt

        r0 = interp_2d(self.r0_map) * r_scale
        rp1 = interp_2d(self.rp1_map) * r_scale
        cp1 = interp_2d(self.cp1_map)
        rp2 = interp_2d(self.rp2_map) * r_scale
        cp2 = interp_2d(self.cp2_map)

        ocv_bins = self.ocv_map.numel()
        ocv_scaled = soc * (ocv_bins - 1)
        ocv_s0 = torch.floor(ocv_scaled).long()
        ocv_s0 = torch.clamp(ocv_s0, 0, ocv_bins - 2)
        ocv_s1 = ocv_s0 + 1
        ocv_w = ocv_scaled - ocv_s0.to(ocv_scaled.dtype)
        ocv_w = torch.clamp(ocv_w, 0.0, 1.0)
        ocv0 = self.ocv_map[ocv_s0]
        ocv1 = self.ocv_map[ocv_s1]
        ocv = ocv0 * (1.0 - ocv_w) + ocv1 * ocv_w

        return r0, rp1, cp1, rp2, cp2, ocv

    def forward(self, t, state, current, temp_amb):
        """
        Calculates state derivatives.
        state: [Batch, 4] -> [SOC, Vp1, Vp2, T_cell]
        current: [Batch] -> Total Current (A)
        temp_amb: [Batch] -> Ambient Temperature (C)
        """
        soc = state[:, 0]
        vp1 = state[:, 1]
        vp2 = state[:, 2]
        t_cell = state[:, 3]

        soc = torch.clamp(soc, 0.0, 1.0)

        r0, rp1, cp1, rp2, cp2, ocv = self.get_params(soc, t_cell)

        i_abs = torch.clamp(torch.abs(current), 1e-12, 1e12)
        i_term = torch.pow(i_abs, self.peukert_k) / torch.pow(torch.tensor(self.i_ref, device=current.device), self.peukert_k - 1.0)
        i_term = i_term * torch.sign(current)

        temp_corr = 1.0 + (t_cell - 25.0) * 0.0044
        temp_corr = torch.clamp(temp_corr, 0.7, 1.05)
        q_eff = self.capacity_coulomb * temp_corr

        dsoc_dt = -i_term / q_eff

        dvp1_dt = (current - vp1 / rp1) / cp1
        dvp2_dt = (current - vp2 / rp2) / cp2

        # 更加科学的热生成模型: q_gen = I^2*R0 + Vp1^2/Rp1 + Vp2^2/Rp2
        q_gen = torch.pow(current, 2) * r0 + torch.pow(vp1, 2) / torch.clamp(rp1, 1e-6) + torch.pow(vp2, 2) / torch.clamp(rp2, 1e-6)

        # 物理参数修正 (符合 18650 实际规格)
        m_cell = 0.048  # 48g
        cp_cell = 950.0 # 修正比热容 (J/kgK)
        h_conv = 12.0   # 修正对流系数 (W/m2K)
        area_cell = 0.0045 # 增加有效换热面积 (m2)

        q_diss = h_conv * area_cell * (t_cell - temp_amb)
        dt_dt = (q_gen - q_diss) / (m_cell * cp_cell)

        return torch.stack([dsoc_dt, dvp1_dt, dvp2_dt, dt_dt], dim=1)

    def terminal_voltage(self, state, current):
        soc = torch.clamp(state[:, 0], 0.0, 1.0)
        vp1 = state[:, 1]
        vp2 = state[:, 2]
        t_cell = state[:, 3]
        r0, rp1, cp1, rp2, cp2, ocv = self.get_params(soc, t_cell)
        return ocv - current * r0 - vp1 - vp2

    def step_closed_form(self, state, current, temp_amb, dt_s):
        soc = torch.clamp(state[:, 0], 0.0, 1.0)
        vp1 = state[:, 1]
        vp2 = state[:, 2]
        t_cell = state[:, 3]

        r0, rp1, cp1, rp2, cp2, _ = self.get_params(soc, t_cell)

        i_abs = torch.clamp(torch.abs(current), 1e-12, 1e12)
        i_term = torch.pow(i_abs, self.peukert_k) / torch.pow(torch.tensor(self.i_ref, device=current.device), self.peukert_k - 1.0)
        i_term = i_term * torch.sign(current)

        temp_corr = 1.0 + (t_cell - 25.0) * 0.0044
        temp_corr = torch.clamp(temp_corr, 0.7, 1.05)
        q_eff = self.capacity_coulomb * temp_corr

        dt_tensor = torch.tensor(dt_s, device=state.device)
        
        soc_next = soc - (dt_tensor * i_term) / q_eff

        tau1 = torch.clamp(rp1 * cp1, 1e-6, 1e12)
        a1 = torch.exp(-dt_tensor / tau1)
        vp1_next = vp1 * a1 + current * rp1 * (1.0 - a1)

        tau2 = torch.clamp(rp2 * cp2, 1e-6, 1e12)
        a2 = torch.exp(-dt_tensor / tau2)
        vp2_next = vp2 * a2 + current * rp2 * (1.0 - a2)

        m_cell = 0.048
        cp_cell = 950.0
        h_conv = 12.0
        area_cell = 0.0045
        hA = h_conv * area_cell
        c_th = m_cell * cp_cell
        tau_th = c_th / hA
        tau_th_tensor = torch.tensor(tau_th, device=state.device)

        # 闭式解中也使用更准确的热生成模型
        # 这里为了简化，我们假设稳态电阻 r_int = r0 + rp1 + rp2
        r_int = r0 + rp1 + rp2
        t_ss = temp_amb + (current * current) * r_int / hA
        a_th = torch.exp(-dt_tensor / tau_th_tensor)
        t_next = t_ss + (t_cell - t_ss) * a_th

        return torch.stack([soc_next, vp1_next, vp2_next, t_next], dim=1)
