import numpy as np
import json
import yaml
import os
from scipy.interpolate import interp1d, RegularGridInterpolator

class BatteryModel:
    def __init__(self, config_path="config/config.yaml", params_path="data/processed/params_2d_lookup.json", soh=1.0):
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.soh = soh
        # Load preprocessed parameters
        with open(params_path, "r") as f:
            self.params = json.load(f)
            
        # Basic constants
        self.capacity_ah = (self.config['battery']['nominal_capacity_mah'] / 1000.0) * self.soh
        self.capacity_coulomb = self.capacity_ah * 3600.0
        self.peukert_k = self.params['peukert_k']
        
        # Interpolation for OCV(SOC)
        self.f_ocv = interp1d(self.params['ocv_soc']['soc'], 
                             self.params['ocv_soc']['ocv'], 
                             kind='cubic', fill_value="extrapolate")
        
        # 2D Interpolation for R0, Rp, Cp (Temp, SOC)
        temp_axis = np.array(self.params['params_2d']['temp_axis'])
        soc_axis = np.array(self.params['params_2d']['soc_axis'])
        
        # RegularGridInterpolator expects (points, values)
        # points: tuple of 1D arrays defining the grid
        # values: n-dimensional array of values
        # We'll use (temp, soc) as the grid
        r0_values = np.array(self.params['params_2d']['r0'])
        rp_values = np.array(self.params['params_2d']['rp'])
        cp_values = np.array(self.params['params_2d']['cp'])
        
        self.f_r0 = RegularGridInterpolator((temp_axis, soc_axis), r0_values, bounds_error=False, fill_value=None)
        self.f_rp = RegularGridInterpolator((temp_axis, soc_axis), rp_values, bounds_error=False, fill_value=None)
        self.f_cp = RegularGridInterpolator((temp_axis, soc_axis), cp_values, bounds_error=False, fill_value=None)

    def get_params(self, soc, temp):
        """Returns (R0, Rp, Cp, OCV) at given SOC and Temperature."""
        # Ensure SOC and temp are within reasonable bounds
        soc = np.clip(soc, 0, 1)
        
        # RegularGridInterpolator expects an array of points [[temp, soc]]
        point = np.array([temp, soc])
        
        # Resistance increases as SoH decreases
        r_scale = 1.0 / self.soh
        
        r0 = np.maximum(self.f_r0(point)[0], 0.001) * r_scale
        rp = np.maximum(self.f_rp(point)[0], 0.001) * r_scale
        cp = np.maximum(self.f_cp(point)[0], 100.0)
        ocv = self.f_ocv(soc)
        
        return r0, rp, cp, ocv

    def state_derivatives(self, t, y, current_func, temp_func):
        """
        ODE State Derivatives.
        y = [SOC, Vp]
        """
        soc, vp = y
        i = current_func(t)
        temp = temp_func(t)
        
        r0, rp, cp, ocv = self.get_params(soc, temp)
        
        # 1. dSOC/dt (with Peukert and Temperature correction)
        temp_corr = 1.0 + (temp - 25.0) * 0.0044
        temp_corr = np.clip(temp_corr, 0.7, 1.05)
        q_eff = self.capacity_coulomb * temp_corr
        
        # 2. Add High-Temp Self-discharge (Arrhenius-like)
        # 25C -> negligible, 50C -> approx 0.02A constant drain
        i_self = 0.001 * np.exp(0.1 * (temp - 25.0)) if temp > 25 else 0.0
        
        # Total current affecting SOC
        i_total = i + i_self
        
        dsoc_dt = -(np.power(abs(i_total), self.peukert_k) * np.sign(i_total)) / q_eff
        
        # 3. dVp/dt
        dvp_dt = (i - vp / rp) / cp
        
        return [dsoc_dt, dvp_dt]

    def get_terminal_voltage(self, soc, vp, i, temp):
        """Calculates terminal voltage Vt = OCV - i*R0 - Vp."""
        r0, rp, cp, ocv = self.get_params(soc, temp)
        vt = ocv - i * r0 - vp
        return vt
