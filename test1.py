import torch
import math
import time  # 导入时间模块

dtype = torch.float
# --- 切换这里来对比 ---
# device = torch.device("cuda:0") # 使用 GPU
device = torch.device("cpu")    # 使用 CPU

# 增加数据量到 100 万点，否则 GPU 还没发热就结束了
n_points = 1000000

# 创建数据w
x = torch.linspace(-math.pi, math.pi, n_points, device=device, dtype=dtype)
y = torch.sin(x)

# 初始化权重
a = torch.randn((), device=device, dtype=dtype)
b = torch.randn((), device=device, dtype=dtype)
c = torch.randn((), device=device, dtype=dtype)
d = torch.randn((), device=device, dtype=dtype)

learning_rate = 1e-9 # 随着点数增加，学习率要调小，否则 loss 会变成 nan

# --- 计时开始 ---
if device.type == 'cuda':
    torch.cuda.synchronize() 
start_time = time.time()

for t in range(2000):
    # 前向传播
    y_pred = a + b * x + c * x ** 2 + d * x ** 3

    # 计算 Loss (item 会导致 GPU 同步，频繁调用会变慢，所以每 100 次才调一次)
    if t % 100 == 99:
        loss = (y_pred - y).pow(2).sum().item()
        print(t, loss)

    # 手动计算梯度
    grad_y_pred = 2.0 * (y_pred - y)
    grad_a = grad_y_pred.sum()
    grad_b = (grad_y_pred * x).sum()
    grad_c = (grad_y_pred * x ** 2).sum()
    grad_d = (grad_y_pred * x ** 3).sum()

    # 更新权重
    a -= learning_rate * grad_a
    b -= learning_rate * grad_b
    c -= learning_rate * grad_c
    d -= learning_rate * grad_d

# --- 计时结束 ---
if device.type == 'cuda':
    torch.cuda.synchronize()
end_time = time.time()

print(f"\n设备 {device} 总耗时: {end_time - start_time:.4f} 秒")
print(f'结果: y = {a.item()} + {b.item()} x + {c.item()} x^2 + {d.item()} x^3')