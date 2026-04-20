import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import f
import numpy as np

class UnivariateNonLinear(nn.Module):
    def __init__(self, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        return self.net(x)

class ANLTSM_AdditiveTorchModel(nn.Module): 
    def __init__(
        self,
        num_conditioning_vars: int,             # Số biến trong tập nguyên nhân
        max_lag: int,                           # Độ trễ tối đa
        num_confounders: int = 0,               # Số biến ẩn
        hidden_dim: int = 16                    # Số chiều ẩn (cho phép phi tuyến)
    ):
        super().__init__()
        self.max_lag = max_lag
        self.hidden_dim = hidden_dim
        self.num_conditioning_vars = num_conditioning_vars
        
        self.num_linear_params = num_conditioning_vars                  # Linear dùng cho tức thời
        self.num_nonlinear_params = num_conditioning_vars * max_lag     # Nonlinear dùng cho quá khứ

        # Khởi tạo lớp linear: shape = (số biến Z)
        self.linear = nn.Linear(num_conditioning_vars, 1, bias=False)

        # Khởi tạo lớp nonlinear
        self.nonlinear = nn.ModuleDict({
            f"p{p}_l{l}": UnivariateNonLinear(hidden_dim)
            for p in range(num_conditioning_vars)
            for l in range(max_lag)
        })
        
        # Khởi tạo cho hidden confounding
        self.confounder = nn.Linear(num_confounders, 1, bias=False) if num_confounders > 0 else None
        
        # Noise
        self.noise = nn.Parameter(torch.zeros(1))
        
    def forward(
        self,
        Z_t: torch.Tensor,                          # (batch, số biến Z)
        Z_lag: torch.Tensor,                        # (batch, số biến Z, lag)
        U_t: torch.Tensor = None                    # (batch, số biến ẩn)
    ) -> torch.Tensor:
        B, num_z = Z_t.shape

        y_pred = self.bias.expand(B, 1)
        
        # Linear cho tức thời
        y_pred += self.linear(Z_t)
            
        # Nonlinear cho lag
        for p in range(self.num_conditioning_vars):
            for l in range(self.max_lag):
                y_pred += self.nonlinear[f"p{p}_l{l}"](
                    Z_lag[:, p, l].unsqueeze(1)
                )
        
        if self.confounder and U_t is not None:
            y_pred += self.confounder(U_t)

        return y_pred

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def fit_additive_model(
    y: torch.Tensor,                # biến phụ thuộc Y_t, shape (B, 1)
    z_t: torch.Tensor,              # tập biến điều kiện z_t, shape (B, d)
    z_lag: torch.Tensor,            # tập biến điều kiện z_lag, shape (B, d, lag)
    d: int,                         # số biến điều kiện
    lag: int,                       # độ trễ tối đa
    epochs: int = 300,              # số epoch
    lr: float = 0.01                # learning rate
):
    model = ANLTSM_AdditiveTorchModel(num_conditioning_vars=d, max_lag=lag)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        y_pred = model(Z_t=z_t, Z_lag=z_lag)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(Z_t=z_t, Z_lag=z_lag)
        rss = torch.sum((y - y_pred) ** 2).item()

    return model, rss, model.count_parameters()


def anltsm_ci_test_torch(
    y: torch.Tensor,
    z_t_0: torch.Tensor,
    z_lag_0: torch.Tensor,
    z_t_1: torch.Tensor,
    z_lag_1: torch.Tensor,
    d: int,
    lag: int,
    epochs: int = 300,
    lr: float = 0.01
) -> tuple[float, float]:
    """
    Kiểm tra độc lập có điều kiện: X _|_ Y | Z dùng F-test trên ANLTSM Pytorch Model.
    M0 (Restricted, không có X): dùng z_t_0, z_lag_0
    M1 (Full, có mặt X): dùng z_t_1, z_lag_1
    """
    n = y.shape[0]
    
    # 1. Huấn luyện Mô hình Hạn chế (M0)
    _, rss0, p0 = fit_additive_model(y, z_t_0, z_lag_0, d, lag, epochs, lr)
    
    # 2. Huấn luyện Mô hình Đầy đủ (M1)
    _, rss1, p1 = fit_additive_model(y, z_t_1, z_lag_1, d, lag, epochs, lr)
    
    # 3. Tính F-statistic
    df_num = p1 - p0
    df_den = n - p1
    
    if df_num <= 0: df_num = 1
    if df_den <= 0: df_den = 1
        
    if rss1 <= 0:
        return 0.0, 1.0 # Perfect fit => không bác bỏ
        
    f_stat = ((rss0 - rss1) / df_num) / (rss1 / df_den)
    
    if f_stat <= 0:
        return 0.0, 1.0
        
    # Tính P-value dựa trên thư viện scipy
    p_value = 1 - f.cdf(f_stat, df_num, df_den)
    
    return f_stat, float(p_value)



