"""
一个一维的toy model，研究curvature与bvsb的变化差异
"""
import numpy as np
import time
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# plt.rcParams['font.family'] = 'Times New Roman'

def generate_and_filter_data(center, std_main, std_tail, n_samples, gap=1.5):
    """
    生成并根据条件筛选数据。
    :param center: 数据中心点位置。
    :param std_main: 主区域标准差。
    :param std_tail: 尾部区域标准差。
    :param n_samples: 总样本数。
    :return: 经过筛选的数据。
    """
    # 生成主区域和尾部区域的数据
    main_data = np.random.normal(loc=center, scale=std_main, size=n_samples)
    tail_data = np.random.normal(loc=center, scale=std_tail, size=n_samples)

    # 筛选主区域数据（在center ± 0.5内）
    filtered_main_data = main_data[(main_data >= center - gap) & (main_data <= center + gap)]

    # 筛选尾部区域数据（在center ± 0.5外）
    filtered_tail_data = tail_data[(tail_data < center - gap) | (tail_data > center + gap)]

    sampled_tail_data = np.random.choice(filtered_tail_data, size=int(len(filtered_tail_data)*0.5), replace=False)

    return np.concatenate([filtered_main_data, sampled_tail_data])



class SimpleMLP(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, output_dim=2):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def approximate_curvature(model, inputs, targets, h=0.0001, niter=5):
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

    n_samples = 10000
    n_samples_per_class = n_samples // 2
    center_0 = -1
    center_1 = 1
    std_main = 0.5  # 主区域标准差
    std_tail = 0.5  # 尾部标准差
    gap = 0.5

    # 生成类别0和类别1的数据
    X1 = generate_and_filter_data(center_0, std_main, std_tail, n_samples_per_class, gap=gap)
    X2 = generate_and_filter_data(center_1, std_main, std_tail, n_samples_per_class, gap=gap)
    X = np.concatenate([X1, X2]).reshape(-1, 1)
    y = np.array([0] * (len(X1)) + [1] * (len(X2)))


    # n_samples = 5000
    # mu1, sigma1 = -1.0, 2.0
    # mu2, sigma2 = 1.0, 2.0
    #
    # X1 = np.random.normal(mu1, sigma1, n_samples // 2)
    # X2 = np.random.normal(mu2, sigma2, n_samples // 2)
    # X = np.concatenate([X1, X2]).reshape(-1, 1)
    # y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    # 标准化
    # X = StandardScaler().fit_transform(X)

    # 转为张量
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # 可视化直方图
    # plt.figure(figsize=(8, 4))
    # plt.hist(X[y == 0], bins=50, alpha=0.6, label='Class 0', color='blue')
    # plt.hist(X[y == 1], bins=50, alpha=0.6, label='Class 1', color='red')
    # plt.title("1D Gaussian Data with Overlap")
    # plt.legend()
    # filename = f"scatter1D_{timestamp}.png"
    # full_save_path = os.path.join(save_path, filename)
    # plt.savefig(full_save_path)

    model = SimpleMLP(hidden_dim=128)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 训练模型
    model.train()
    for epoch in range(50):  # 轻度训练
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # 创建网格
    x_min, x_max = X.min() - 1, X.max() + 1
    x_grid = np.linspace(x_min, x_max, 1000).reshape(-1, 1)
    x_grid_tensor = torch.tensor(x_grid, dtype=torch.float32, requires_grad=True)

    with torch.no_grad():
        logits_target = model(x_grid_tensor)
        probs = F.softmax(logits_target, dim=1)
        pseudo_labels = probs.argmax(dim=1)


    # 计算每个网格点的曲率
    curvatures = approximate_curvature(model, x_grid_tensor, pseudo_labels, h=0.0005, niter=5)
    curvatures = curvatures.reshape(x_grid.shape)
    curvatures = curvatures.cpu().numpy()

    # 计算每个网格点的交叉熵损失
    criterion = nn.CrossEntropyLoss(reduction='none')
    losses = criterion(logits_target, pseudo_labels).cpu().numpy()

    # curvatures = (curvatures - np.min(curvatures)) / (np.max(curvatures) - np.min(curvatures))

    # curvatures = (curvatures-np.mean(curvatures))/np.std(curvatures)

    # 获取每个样本 top2 的概率和索引
    top2_values, top2_indices = torch.topk(probs, k=2, dim=1)

    # 计算 BVSB
    bvsb_values = 1-(top2_values[:, 0] - top2_values[:, 1])
    bvsb_grid = bvsb_values.reshape(x_grid.shape).cpu().numpy()

    # 创建图形
    fig, ax1 = plt.subplots(figsize=(10, 8), dpi=1200)

    # 直方图（类分布）
    ax1.hist(X[y == 0], bins=50, alpha=0.3, color='blue', label='Class 0')
    ax1.hist(X[y == 1], bins=50, alpha=0.3, color='red', label='Class 1')
    ax1.set_xlabel("Input Value (x)", fontsize=16, fontweight='bold')
    ax1.set_ylabel("Density", fontsize=16, fontweight='bold')
    ax1.legend(loc='upper left', prop={'size': 18, 'weight': 'bold'})
    ax1.tick_params(axis='y', labelsize=14, width=2)
    ax1.tick_params(axis='x', labelsize=14, width=2)

    rect1 = Rectangle((-0.6, 40), 0.5, 25, linewidth=3, edgecolor='red', facecolor='none')
    ax1.add_patch(rect1)

    rect2 = Rectangle((0.15, 50), 0.4, 25, linewidth=3, edgecolor='red', facecolor='none')
    ax1.add_patch(rect2)

    rect3 = Rectangle((-1.2, 235), 0.3, 20, linewidth=3, edgecolor='blue', facecolor='none')
    ax1.add_patch(rect3)

    rect4 = Rectangle((0.65, 270), 0.3, 20, linewidth=3, edgecolor='blue', facecolor='none')
    ax1.add_patch(rect4)

    rect5 = Rectangle((-0.2, 10), 0.4, 20, linewidth=3, edgecolor='yellow', facecolor='none')
    ax1.add_patch(rect5)

    # 曲率曲线图
    ax2 = ax1.twinx()
    ax2.plot(x_grid, curvatures, color='green', label='Curvature', linewidth=2)
    ax2.set_ylabel("Curvature", color='green', fontsize=18)
    ax2.tick_params(axis='y', labelcolor='green', labelsize=14)

    # 可选：叠加预测概率曲线
    ax3 = ax1.twinx()
    ax3.plot(x_grid, bvsb_grid, color='orange', linestyle='--', label='P(Class 1)', linewidth=1.5)
    ax3.spines["right"].set_position(("axes", 1.1))
    ax3.set_ylabel("bvsb", color='orange', fontsize=18)
    ax3.tick_params(axis='y', labelcolor='orange', labelsize=14)

    # 叠加预测的交叉熵损失曲线
    # ax4 = ax1.twinx()
    # ax4.plot(x_grid, losses, color='purple', linestyle='-', label='Cross-Entropy Loss', linewidth=1.5)
    # ax4.spines["right"].set_position(("axes", 1.2))
    # ax4.set_ylabel("Cross-Entropy Loss", color='purple')
    # ax4.tick_params(axis='y', labelcolor='purple')

    # plt.title("1D Input Distribution, Curvature, and Bvsb")
    fig.tight_layout()

    filename_bvsb = f"bvsb_heatmap_1D_{timestamp}.pdf"
    full_save_path_bvsb = os.path.join(save_path, filename_bvsb)
    plt.savefig(full_save_path_bvsb)

