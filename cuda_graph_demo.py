import torch

model = torch.hub.load('pytorch/vision', 'resnet50').cuda().eval()
x = torch.randn(1, 3, 224, 224).cuda()

# 1) 워밍업 (CUDA Graph 캡처 전 필수)
for _ in range(3):
    with torch.no_grad():
        y = model(x)

# 2) 그래프 캡처
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = model(x)

# 3) 실행 (반복)
for _ in range(100):
    g.replay()
    # 결과는 y에 누적됨
