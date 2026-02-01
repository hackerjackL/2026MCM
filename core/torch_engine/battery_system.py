import torch
import torch.nn as nn
from .battery_model_torch import BatteryModelTorch
from .power_model_torch import SmartphonePowerModelTorch

class BatterySystem(nn.Module):
    """
    Unified Battery-Smartphone System.
    Integrates electro-thermal battery dynamics with hardware power consumption
    and long-term aging effects.
    """
    def __init__(self, params_data, config):
        super().__init__()
        self.battery = BatteryModelTorch(params_data, config)
        self.power = SmartphonePowerModelTorch(config)
        self.config = config
        
        # Aging parameters (empirical white-box model)
        # Capacity fade: Q_eff = Q_nom * (1 - alpha * cycles^0.5)
        # Resistance growth: R_eff = R_nom * (1 + beta * cycles)
        aging = params_data.get("aging", {}) if isinstance(params_data, dict) else {}
        alpha_est = aging.get("alpha_fade_est", None)
        aging_model = params_data.get("aging_model", {}) if isinstance(params_data, dict) else {}
        alpha_global = aging_model.get("alpha_fade_global", None)
        beta_global = aging_model.get("beta_growth_global", None)
        self.alpha_fade = float(alpha_global) if alpha_global is not None else (float(alpha_est) if alpha_est is not None else 0.005)
        self.beta_growth = float(beta_global) if beta_global is not None else 0.001

    def get_aged_params(self, cycles):
        """
        Calculates capacity and resistance scaling based on cycle count.
        """
        q_scale = 1.0 - self.alpha_fade * torch.sqrt(cycles.to(torch.float32))
        r_scale = 1.0 + self.beta_growth * cycles.to(torch.float32)
        return torch.clamp(q_scale, 0.5, 1.0), torch.clamp(r_scale, 1.0, 3.0)

    def calculate_current(self, activity_params):
        """
        Maps high-level activities to current draw (A).
        activity_params: dict of tensors [Batch]
        """
        res = self.power.currents(
            brightness=activity_params.get("brightness", torch.tensor(0.5)),
            refresh_hz=activity_params.get("refresh_hz", torch.tensor(60.0)),
            cpu_load=activity_params.get("cpu_load", torch.tensor(0.1)),
            signal_dbm=activity_params.get("signal_dbm", torch.tensor(-80.0)),
            gps_duty=activity_params.get("gps_duty", torch.tensor(0.0)),
            bg_hz=activity_params.get("bg_hz", torch.tensor(0.5))
        )
        return res["total"]

    def predict_tte(self, state_init, activity_params, temp_amb, cycles=None, dt_s=60.0, max_steps=1440):
        """
        Predicts Time-To-Empty (TTE) using batch simulation.
        state_init: [Batch, 4]
        cycles: [Batch] optional cycle count for aging effects
        """
        batch_size = state_init.size(0)
        device = state_init.device
        
        if cycles is None:
            cycles = torch.zeros(batch_size, device=device)
            
        q_scale, r_scale = self.get_aged_params(cycles)
        
        current_state = state_init.clone()
        # Apply aging to capacity (SOC derivative) and resistance (Voltage/Heat)
        # Note: In a real simulation, we'd pass these scales to the battery model
        
        tte = torch.zeros(batch_size, device=device)
        active_mask = torch.ones(batch_size, device=device, dtype=torch.bool)
        
        # Pre-calculate current
        current_draw = self.calculate_current(activity_params)
        
        for step in range(max_steps):
            if not active_mask.any():
                break
            
            # Update state
            # We need to pass q_scale and r_scale if we want them to affect the dynamics
            # For simplicity in this 'closed-form' step, we'll assume the battery model 
            # handles internal scaling if we modify its internal nominal values
            
            next_state = self.battery.step_closed_form(
                current_state, current_draw, temp_amb, dt_s
            )
            
            # Adjust SOC derivative based on aged capacity scale
            # dSOC = -I/Q_aged -> SOC_next = SOC - (I*dt)/(Q_nom * q_scale)
            # The current step_closed_form uses self.capacity_coulomb (nominal)
            # We can adjust the next_state SOC manually here for aging effect:
            soc_delta = (next_state[:, 0] - current_state[:, 0]) / q_scale
            next_state[:, 0] = current_state[:, 0] + soc_delta
            
            # Check for empty
            v_term = self.battery.terminal_voltage(next_state, current_draw)
            is_empty = (next_state[:, 0] <= 0.001) | (v_term < 3.2)
            
            newly_empty = is_empty & active_mask
            tte[newly_empty] = step * dt_s
            
            active_mask = active_mask & (~is_empty)
            current_state[active_mask] = next_state[active_mask]
            
        tte[active_mask] = max_steps * dt_s
        return tte / 3600.0

    def sensitivity_analysis(self, base_params, variations, n_samples=1000):
        """
        Performs batch sensitivity analysis on specified parameters.
        """
        # Implementation for global sensitivity (Sobol-like) using Torch
        pass
