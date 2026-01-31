import torch
import torch.nn as nn


class SmartphonePowerModelTorch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.i_idle = 0.04

        self.i_screen_base = 0.02
        self.i_screen_brightness = 0.35
        self.i_screen_refresh = 0.0006

        self.i_cpu_base = 0.05
        self.i_cpu_quad = 0.55

        self.i_net_base = 0.03
        self.i_net_span = 0.35

        self.i_gps_base = 0.0
        self.i_gps_span = 0.18

        self.i_background_base = 0.01
        self.i_background_span = 0.12

    def currents(self, brightness, refresh_hz, cpu_load, signal_dbm, gps_duty, bg_hz):
        brightness = torch.clamp(brightness, 0.0, 1.0)
        cpu_load = torch.clamp(cpu_load, 0.0, 1.0)
        gps_duty = torch.clamp(gps_duty, 0.0, 1.0)

        refresh_hz = torch.clamp(refresh_hz, 30.0, 120.0)
        signal_dbm = torch.clamp(signal_dbm, -120.0, -50.0)
        bg_hz = torch.clamp(bg_hz, 0.0, 2.0)

        i_screen = self.i_screen_base + self.i_screen_brightness * brightness + self.i_screen_refresh * refresh_hz
        i_cpu = self.i_cpu_base + self.i_cpu_quad * (cpu_load ** 2)

        signal_factor = (signal_dbm + 120.0) / 70.0
        signal_factor = torch.clamp(signal_factor, 0.0, 1.0)
        i_net = self.i_net_base + self.i_net_span * (1.0 - signal_factor)

        i_gps = self.i_gps_base + self.i_gps_span * gps_duty

        bg_level = 1.0 - torch.exp(-2.0 * bg_hz)
        i_bg = self.i_background_base + self.i_background_span * bg_level

        i_total = self.i_idle + i_screen + i_cpu + i_net + i_gps + i_bg

        return {
            "idle": torch.full_like(i_total, self.i_idle),
            "screen": i_screen,
            "cpu": i_cpu,
            "network": i_net,
            "gps": i_gps,
            "background": i_bg,
            "total": i_total,
        }
