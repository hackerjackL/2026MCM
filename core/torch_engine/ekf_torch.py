import torch
import torch.nn as nn

class EKFEstimator(nn.Module):
    def __init__(self, model, process_noise=1e-5, meas_noise=1e-2):
        super().__init__()
        self.model = model
        self.Q = torch.eye(4) * process_noise
        self.Q[3, 3] *= 10.0
        self.R = torch.tensor([[meas_noise]])
        
    def predict(self, x, P, current, temp_amb, dt):
        """
        EKF Prediction Step.
        x: State [Batch, 4]
        P: Covariance [Batch, 4, 4]
        """
        batch_size = x.shape[0]
        state_dim = 4
        
        # 1. State Prediction (Euler)
        derivatives = self.model(0, x, current, temp_amb)
        x_pred = x + derivatives * dt
        
        # 2. Jacobian Calculation (Finite Diff)
        epsilon = 1e-4
        F = torch.eye(state_dim, device=x.device).unsqueeze(0).repeat(batch_size, 1, 1)
        
        for i in range(state_dim):
            x_perturb = x.clone()
            x_perturb[:, i] += epsilon
            der_p = self.model(0, x_perturb, current, temp_amb)
            df_dxi = (der_p - derivatives) / epsilon
            F[:, :, i] += df_dxi * dt
        
        # 3. Covariance Prediction
        P_pred = torch.bmm(torch.bmm(F, P), F.transpose(1, 2)) + self.Q.to(x.device)
        
        return x_pred, P_pred

    def update(self, x_pred, P_pred, z_meas, current, temp_amb):
        """
        EKF Update Step.
        z_meas: Measured Terminal Voltage [Batch, 1]
        """
        soc = x_pred[:, 0]
        vp1 = x_pred[:, 1]
        vp2 = x_pred[:, 2]
        t_cell = x_pred[:, 3]

        r0, rp1, cp1, rp2, cp2, ocv = self.model.get_params(soc, t_cell)
        z_pred = ocv - current * r0 - vp1 - vp2
        z_pred = z_pred.unsqueeze(1)
        
        # 2. Measurement Jacobian H = dh/dx
        
        epsilon = 1e-4
        r0_s, _, _, _, _, ocv_s = self.model.get_params(soc + epsilon, t_cell)
        dh_dsoc = (ocv_s - ocv) / epsilon - current * (r0_s - r0) / epsilon

        dh_dvp1 = torch.full_like(dh_dsoc, -1.0)
        dh_dvp2 = torch.full_like(dh_dsoc, -1.0)

        r0_t, _, _, _, _, ocv_t = self.model.get_params(soc, t_cell + epsilon)
        dh_dt = (ocv_t - ocv) / epsilon - current * (r0_t - r0) / epsilon

        H = torch.stack([dh_dsoc, dh_dvp1, dh_dvp2, dh_dt], dim=1).unsqueeze(1)
        
        # 3. Kalman Gain
        S = torch.bmm(torch.bmm(H, P_pred), H.transpose(1, 2)) + self.R.to(x_pred.device)
        K = torch.bmm(torch.bmm(P_pred, H.transpose(1, 2)), torch.inverse(S))
        
        # 4. State Update
        y = z_meas - z_pred
        x_new = x_pred + torch.bmm(K, y.unsqueeze(2)).squeeze(2)
        
        # 5. Covariance Update
        I = torch.eye(4, device=x_pred.device).unsqueeze(0)
        P_new = torch.bmm(I - torch.bmm(K, H), P_pred)
        
        return x_new, P_new
