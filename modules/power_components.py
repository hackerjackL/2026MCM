import numpy as np

class PowerModule:
    def __init__(self, name, base_current=0.0):
        self.name = name
        self.base_current = base_current
        self.active = False

    def get_current(self, t):
        return self.base_current if self.active else 0.0

class ScreenModule(PowerModule):
    def __init__(self, brightness_level=0.5, refresh_rate=60):
        super().__init__("Screen", base_current=0.1)
        self.brightness = brightness_level
        self.refresh_rate = refresh_rate

    def get_current(self, t):
        if not self.active: return 0.0
        # Model: I = k1 * L + k2 * f
        return 0.15 * self.brightness + 0.001 * self.refresh_rate

class CPUModule(PowerModule):
    def __init__(self, load=0.2):
        super().__init__("CPU", base_current=0.05)
        self.load = load

    def get_current(self, t):
        if not self.active: return 0.0
        # Model: P prop to f*V^2, here simplified to current prop to load^2
        return 0.05 + 0.4 * (self.load ** 2)

class NetworkModule(PowerModule):
    def __init__(self, signal_strength=-90):
        super().__init__("Network", base_current=0.02)
        self.signal_strength = signal_strength # in dBm

    def get_current(self, t):
        if not self.active: return 0.0
        # Model: Lower signal -> Higher transmission power
        signal_factor = np.clip((self.signal_strength + 110) / 50.0, 0, 1)
        return 0.3 - 0.25 * signal_factor

class GPSModule(PowerModule):
    def __init__(self, sampling_rate=1.0):
        super().__init__("GPS", base_current=0.01)
        self.sampling_rate = sampling_rate # 0 to 1 (duty cycle)

    def get_current(self, t):
        if not self.active: return 0.0
        # GPS is high power during active acquisition
        return 0.05 + 0.15 * self.sampling_rate

class BackgroundModule(PowerModule):
    def __init__(self, sync_frequency=0.1):
        super().__init__("Background", base_current=0.005)
        self.sync_frequency = sync_frequency # tasks per second

    def get_current(self, t):
        if not self.active: return 0.0
        # Periodic bursts + constant background sync
        burst = 0.1 if np.sin(2 * np.pi * self.sync_frequency * t) > 0.9 else 0.0
        return 0.01 + burst

class MultimediaModule(PowerModule):
    def __init__(self, volume=0.5, camera_on=False):
        super().__init__("Multimedia", base_current=0.0)
        self.volume = volume
        self.camera_on = camera_on

    def get_current(self, t):
        if not self.active: return 0.0
        audio_pwr = 0.05 * self.volume
        camera_pwr = 0.4 if self.camera_on else 0.0
        return audio_pwr + camera_pwr

class PowerManager:
    def __init__(self, idle_current=0.01):
        self.idle_current = idle_current
        self.modules = {}
        self.throttling_temp = 45.0 # Celsius

    def add_module(self, module):
        self.modules[module.name] = module

    def get_total_current(self, t, temp=25.0):
        total = self.idle_current
        
        # Apply Thermal Throttling if needed
        throttle_factor = 1.0
        if temp > self.throttling_temp:
            # Linear throttling: 100% at 45C, 40% at 55C
            throttle_factor = np.clip(1.0 - (temp - 45.0) * 0.06, 0.4, 1.0)
            
        for mod in self.modules.values():
            curr = mod.get_current(t)
            # Only throttle high-power modules
            if mod.name in ['CPU', 'Screen', 'Multimedia']:
                curr *= throttle_factor
            total += curr
        return total
