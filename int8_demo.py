import torch

# 가상 텐서
x = torch.randn(1000) * 4  # 범위 약 ±12

# 대칭 양자화
scale = x.abs().max() / 127
zp = 0
q = torch.round(x / scale + zp).clamp(-127, 127).to(torch.int8)
x_recon = scale * (q.float() - zp)

# 오차
mse = (x - x_recon).pow(2).mean()
print(f"Symmetric INT8 MSE: {mse:.6f}, scale={scale:.4f}")

# 비대칭 양자화
scale = (x.max() - x.min()) / 255
zp = torch.round(-x.min() / scale).int()
q = torch.round(x / scale + zp).clamp(0, 255).to(torch.uint8)
x_recon = scale * (q.float() - zp)
mse = (x - x_recon).pow(2).mean()
print(f"Asymmetric UINT8 MSE: {mse:.6f}, scale={scale:.4f}, zp={zp}")
