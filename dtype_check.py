import torch

for dtype in [torch.float32, torch.float16, torch.bfloat16,
              torch.float8_e4m3fn, torch.float8_e5m2]:
    info = torch.finfo(dtype)
    print(f"{dtype}: max={info.max:.2e}, min={info.min:.2e}, "
          f"eps={info.eps:.2e}, bits={info.bits}")

# 출력 예:
# torch.float32: max=3.40e+38, min=-3.40e+38, eps=1.19e-07, bits=32
# torch.float16: max=6.55e+04, min=-6.55e+04, eps=9.77e-04, bits=16
# torch.bfloat16: max=3.39e+38, min=-3.39e+38, eps=7.81e-03, bits=16
# torch.float8_e4m3fn: max=4.48e+02, min=-4.48e+02, eps=1.25e-01, bits=8
# torch.float8_e5m2: max=5.73e+04, min=-5.73e+04, eps=2.50e-01, bits=8
