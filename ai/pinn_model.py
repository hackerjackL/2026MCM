import torch
import torch.nn as nn
import numpy as np
import yaml

class PINN(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, output_dim=1):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, t):
        return self.net(t)

def physics_loss(model, t, current_val, capacity_coulomb, peukert_k):
    """
    Calculates the residual of the ODE: dSOC/dt + (I^k / Q) = 0
    """
    t.requires_grad = True
    soc_pred = model(t)
    
    # Calculate dSOC/dt using automatic differentiation
    dsoc_dt = torch.autograd.grad(
        soc_pred, t, 
        grad_outputs=torch.ones_like(soc_pred),
        create_graph=True
    )[0]
    
    # ODE residual: dSOC/dt + (I^k / Q) = 0
    # Note: current_val is normalized or scaled appropriately
    residual = dsoc_dt + (torch.pow(torch.tensor(abs(current_val)), peukert_k) * np.sign(current_val)) / capacity_coulomb
    
    return torch.mean(residual**2)

class PINNTrainer:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.model = PINN()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4) # Slightly lower LR
        self.capacity = (self.config['battery']['nominal_capacity_mah'] / 1000.0) * 3600.0
        self.t_max = 1.0 # Will be set during training
        
    def train(self, t_data, soc_data, current_val, peukert_k, epochs=2000):
        self.t_max = np.max(t_data)
        t_norm = t_data / self.t_max
        
        t_tensor = torch.tensor(t_norm, dtype=torch.float32).view(-1, 1)
        soc_tensor = torch.tensor(soc_data, dtype=torch.float32).view(-1, 1)
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            t_tensor.requires_grad = True
            soc_pred = self.model(t_tensor)
            
            # 1. Data Loss
            loss_data = torch.mean((soc_pred - soc_tensor)**2)
            
            # 2. Physics Loss
            # dsoc/dt = (dsoc/dt_norm) * (dt_norm/dt) = (dsoc/dt_norm) / t_max
            dsoc_dtnorm = torch.autograd.grad(
                soc_pred, t_tensor, 
                grad_outputs=torch.ones_like(soc_pred),
                create_graph=True
            )[0]
            
            dsoc_dt = dsoc_dtnorm / self.t_max
            
            # ODE residual
            residual = dsoc_dt + (torch.pow(torch.tensor(abs(current_val)), peukert_k) * np.sign(current_val)) / self.capacity
            loss_physics = torch.mean(residual**2)
            
            # 3. Total Loss (Scale physics loss to match data loss magnitude)
            total_loss = loss_data + 1.0 * loss_physics
            
            total_loss.backward()
            self.optimizer.step()
            
            if epoch % 400 == 0:
                print(f"Epoch {epoch}: Loss Data = {loss_data.item():.8f}, Loss Physics = {loss_physics.item():.8f}")
        
        return self.model, self.t_max
