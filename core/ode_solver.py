import numpy as np
from scipy.integrate import solve_ivp
from .battery_model import BatteryModel

class BatterySimulation:
    def __init__(self, battery_model: BatteryModel):
        self.model = battery_model

    def run_simulation(self, t_span, y0, current_func, temp_func, dt=1.0):
        """
        Runs the continuous-time simulation.
        """
        
        # Define the system of ODEs
        def system(t, y):
            # Do NOT manually zero the derivative here as it creates a discontinuity
            # that can confuse the adaptive solver.
            return self.model.state_derivatives(t, y, current_func, temp_func)

        # Event function to stop when SOC reaches 0
        def event_soc_zero(t, y):
            return y[0]
        event_soc_zero.terminal = True
        event_soc_zero.direction = -1

        # Solve the IVP
        t_eval = np.arange(t_span[0], t_span[1], dt)
        sol = solve_ivp(system, t_span, y0, 
                        t_eval=t_eval, 
                        events=event_soc_zero,
                        method='LSODA', # More robust for potentially stiff problems
                        rtol=1e-6, atol=1e-8)
        
        # Check if event was triggered
        tte = None
        if sol.t_events[0].size > 0:
            tte = sol.t_events[0][0]
        elif sol.y[0, -1] <= 1e-4: # Fallback if event missed by a hair
            tte = sol.t[-1]
            
        # Calculate terminal voltage for the results
        v_terminal = []
        for i in range(len(sol.t)):
            soc = sol.y[0, i]
            vp = sol.y[1, i]
            curr = current_func(sol.t[i])
            temp = temp_func(sol.t[i])
            vt = self.model.get_terminal_voltage(soc, vp, curr, temp)
            v_terminal.append(vt)
            
        return {
            "t": sol.t,
            "soc": sol.y[0],
            "vp": sol.y[1],
            "v_terminal": np.array(v_terminal),
            "status": sol.message,
            "tte": tte
        }

    def predict_tte(self, initial_soc, current_func, temp_func, max_time=100000):
        """Predicts Time-to-Empty (TTE)."""
        res = self.run_simulation((0, max_time), [initial_soc, 0.0], current_func, temp_func)
        return res["tte"]
