import numpy as np
import time
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler


class SimpleMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, output_dim=3):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def approximate_curvature(model, inputs, targets, h=0.001, niter=5):
    """
    使用扰动法近似估计损失曲率（loss curvature）
    返回每个样本的平均曲率估计值 [B]

    改进点：
    - 逐样本处理，避免一次性前向传播整个 batch，降低显存占用；
    - 扰动仅作用于当前样本，不会累积梯度或保留计算图；
    """
    device = inputs.device
    batch_size = inputs.shape[0]
    curvatures = torch.zeros(batch_size, device=device)

    # 设置为 eval 模式，但允许梯度计算（只针对输入）
    model.eval()
    inputs.requires_grad_(True)

    for _ in range(niter):
        # Rademacher 扰动 (+1/-1) [B, C, H, W]
        v = 2 * torch.randint(0, 2, size=inputs.shape, device=device).float() - 1
        v = h * v

        logits_orig = model(inputs)
        loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

        # 扰动后损失
        logits_perturbed = model(inputs + v)
        loss_perturbed = F.cross_entropy(logits_perturbed, targets, reduction='none')  # [B]
        # 损失差分
        loss_diff = loss_perturbed - loss_orig  # [B]

        # 计算梯度差分 ∂L/∂x ⋅ v ≈ (L(x+v) - L(x)) / h
        grad_dot_v = torch.autograd.grad(
            loss_diff,
            inputs,
            grad_outputs=torch.ones_like(loss_diff),
            retain_graph=True,
            create_graph=False
        )[0]  # [B, C, H, W]

        # 曲率估计（梯度与扰动方向的内积）
        curvature_est = (grad_dot_v * v).view(batch_size, -1).sum(dim=1)  # [B]
        curvatures += curvature_est.abs().detach()

    curvatures /= niter
    return curvatures

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)

    save_path = "/data/s2024104100/LAS/plots/exp"
    timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒

    # 生成3个部分重叠的高斯簇
    X, y = make_blobs(n_samples=3000, centers=3, cluster_std=1, random_state=0)
    X = StandardScaler().fit_transform(X)  # 标准化

    # 转为 PyTorch 张量
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # 可视化数据
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=10)
    plt.title("Generated 2D Data (3 Gaussians with Overlap)")
    filename = f"scatter_{timestamp}.png"
    full_save_path = os.path.join(save_path, filename)
    plt.savefig(full_save_path)

    model = SimpleMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 训练模型
    model.train()
    for epoch in range(100):  # 轻度训练
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # 创建网格
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.tensor(grid_points, dtype=torch.float32)
    with torch.no_grad():
        logits_target = model(grid_tensor)
        probs = F.softmax(logits_target, dim=1)
        pseudo_labels = probs.argmax(dim=1)

    # 计算每个网格点的曲率
    curvatures = approximate_curvature(model, grid_tensor, pseudo_labels, h=0.001, niter=5)

    curvatures = curvatures.reshape(xx.shape)

    curvatures = curvatures.cpu().numpy()

    curvatures = (curvatures - np.min(curvatures)) / (np.max(curvatures) - np.min(curvatures))

    # curvatures = (curvatures-np.mean(curvatures))/np.std(curvatures)

    # 绘制热力图
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, curvatures, levels=50, cmap='viridis', alpha=0.7)
    plt.colorbar(label='Curvature')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='jet', s=10, edgecolor='k')
    plt.title("Loss Curvature Heatmap on 2D Input Space")
    plt.xlabel("x1")
    plt.ylabel("x2")
    filename = f"curv_heatmap_{timestamp}.png"
    full_save_path = os.path.join(save_path, filename)
    plt.savefig(full_save_path)


    # 获取每个样本 top2 的概率和索引
    top2_values, top2_indices = torch.topk(probs, k=2, dim=1)

    # 计算 BVSB
    bvsb_values = top2_values[:, 0] - top2_values[:, 1]
    bvsb_grid = bvsb_values.reshape(xx.shape).cpu().numpy()

    # 绘制 BVSB 热力图
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, bvsb_grid, levels=50, cmap='plasma', alpha=0.7)
    plt.colorbar(label='BVSB')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='jet', s=10, edgecolor='k')
    plt.title("BVSB Heatmap on 2D Input Space")
    plt.xlabel("x1")
    plt.ylabel("x2")
    filename_bvsb = f"bvsb_heatmap_{timestamp}.png"
    full_save_path_bvsb = os.path.join(save_path, filename_bvsb)
    plt.savefig(full_save_path_bvsb)