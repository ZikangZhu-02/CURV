import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist

from .utils import row_norms, kmeans_plus_plus_opt, get_embedding, ActualSequentialSampler
from .sampler import register_strategy, SamplingStrategy

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# 在CUR_NNB的基础上加上margin
@register_strategy('CUR_mle')
class CurvatureSamplingMLE(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingMLE, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.h = cfg.CUR.H
        self.niter = 5
        self.batch_size = cfg.DATALOADER.BATCH_SIZE
        self.type = self.cfg.CUR.TYPE

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        _, all_probs, _, _, all_embs = self.pred(with_emb=True)
        all_embs = torch.tensor(all_embs, device=device)  # [N, D]

        all_targets = []

        self.model.eval()
        with torch.no_grad():
            for inputs, targets, _, *_ in data_loader:
                targets = targets.to(device)
                all_targets.append(targets.cpu())

        true_targets = torch.cat(all_targets).to(device)

        with torch.no_grad():
            embs = all_embs.detach()
            logits = self.model.classifier(embs)
            probs = F.softmax(logits, dim=1)
            pseudo_labels = probs.argmax(dim=1)  # [N]

        curvatures = self.approximate_curvature(embs, pseudo_labels, h=self.h, niter=self.niter)
        true_curvatures = self.approximate_curvature(embs, true_targets, h=self.h, niter=self.niter)

        curvatures = curvatures.detach().cpu()
        true_curvatures = true_curvatures.detach().cpu()

        # get Q_score
        all_embs = all_embs.cpu()
        sim = all_embs.mm(all_embs.transpose(1, 0))
        K = self.cfg.CUR.S_K
        sim_topk, topk = torch.topk(sim, k=K + 1, dim=1)
        sim_topk, topk = sim_topk[:, 1:], topk[:, 1:]
        wgt_topk = (sim_topk / sim_topk.sum(dim=1, keepdim=True))

        # propagate Q_score
        for i in range(self.cfg.LADA.S_PROP_ITER):
            curvatures += (wgt_topk * curvatures[topk]).sum(-1) * self.cfg.LADA.S_PROP_COEF


        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        BvSB_scores = BvSB_scores.cpu().numpy()

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        def z_score_normalize(tensor):
            mean = tensor.mean()
            std = tensor.std()
            return (tensor - mean) / (std + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        curv_norm = min_max_normalize(curvatures)

        curvatures = self.cfg.CUR.CUR * curv_norm + self.cfg.CUR.MAR * BvSB_norm

        c_idxs = curvatures.sort(descending=True)[1]
        M = self.cfg.LADA.S_M
        c_idxs = c_idxs.cpu().numpy()
        c_topk = c_idxs[:n * (1 + M)]
        km = KMeans(n_clusters=n)
        km.fit(all_embs[c_topk])
        dists = euclidean_distances(km.cluster_centers_, all_embs[c_topk])
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        q_idxs = c_idxs[q_idxs]

        # 排序选择 top-n 样本
        # topk_indices = torch.argsort(curvatures, descending=True)[:n]  # [n]

        self.visualize_embeddings_2d(embs, curvatures, true_curvatures, q_idxs, epoch)

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[q_idxs]

        return selected_indices


    def approximate_curvature(self, inputs, targets, h=0.01, niter=5):
        """
        使用扰动法近似估计损失曲率（loss curvature）
        返回每个样本的平均曲率估计值 [B]

        改进点：
        - 逐样本处理，避免一次性前向传播整个 batch，降低显存占用；
        - 扰动仅作用于当前样本，不会累积梯度或保留计算图；
        """
        # 初始化曲率容器
        device = self.device
        num_samples = inputs.shape[0]

        curvatures = torch.zeros(num_samples, device=device)

        # 分 batch 处理防止爆显存
        for start in range(0, num_samples, self.batch_size):
            end = min(start + self.batch_size, num_samples)
            batch_embs = inputs[start:end].clone().requires_grad_(True)  # [B, D]
            batch_labels = targets[start:end]  # [B]

            # 多次扰动估计平均曲率
            for _ in range(self.niter):
                # Rademacher 扰动方向 v ∈ {+1, -1}
                v = 2 * torch.randint(0, 2, size=batch_embs.shape, device=device).float() - 1
                v = self.h * v  # 缩放因子 h

                if self.type == "CUR":
                    # 原始损失
                    logits_orig = self.model.classifier(batch_embs)
                    loss_orig = F.cross_entropy(logits_orig, batch_labels, reduction='none')  # [B]

                    # 扰动后损失
                    logits_perturbed = self.model.classifier(batch_embs + v)
                    loss_perturbed = F.cross_entropy(logits_perturbed, batch_labels, reduction='none')  # [B]
                else:
                    # 原始损失
                    logits_orig = self.model.classifier(batch_embs)
                    loss_orig = self.brier_score_loss(logits_orig, batch_labels, num_classes=self.num_classes)  # [B]

                    # 扰动后损失
                    logits_perturbed = self.model.classifier(batch_embs + v)
                    loss_perturbed = self.brier_score_loss(logits_perturbed, batch_labels,
                                                           num_classes=self.num_classes)  # [B]

                # 一阶差分
                loss_diff = (loss_perturbed - loss_orig)  # [B]

                # 计算 ∇ₓL · v
                grad_dot_v = torch.autograd.grad(
                    loss_diff,
                    batch_embs,
                    grad_outputs=torch.ones_like(loss_diff),
                    retain_graph=False,
                    create_graph=False
                )[0]  # [B, D]

                # 计算 (∇ₓL · v) ⋅ v ≈ 曲率估计
                curvature_est = (grad_dot_v * v).view(grad_dot_v.shape[0], -1).sum(dim=1).abs()  # [B]

                # 累加到结果
                curvatures[start:end] += curvature_est

        # 平均多次迭代的结果
        curvatures /= self.niter

        return curvatures

    def visualize_embeddings_2d(self, embs, pseudo_curvatures, true_curvatures, selected_points, epoch, save_path = "/data/s2024104100/LAS/plots/CURE"):
        """
        在二维 embedding 空间上绘制热力图和高亮样本
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"{self.type}_CURMR_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        if isinstance(true_curvatures, torch.Tensor):
            true_curvatures = true_curvatures.cpu().numpy()
        if isinstance(pseudo_curvatures, torch.Tensor):
            pseudo_curvatures = pseudo_curvatures.cpu().numpy()

        # Step 1: PCA -> 保留前50个主成分（加速 t-SNE）
        pca = PCA(n_components=50)
        embs_pca = pca.fit_transform(embs)

        # Step 2: t-SNE 降到 2D
        tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
        embs_2d = tsne.fit_transform(embs_pca)

        selected_points = embs_2d[selected_points]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 第一行：真实 vs 伪曲率
        sc0 = axes[0, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=true_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 0].set_title("True Curvature Distribution")
        plt.colorbar(sc0, ax=axes[0, 0], label="Curvature")

        sc1 = axes[0, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=pseudo_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 1].set_title("Pseudo Curvature Distribution")
        plt.colorbar(sc1, ax=axes[0, 1], label="Curvature")

        # 第二行：高亮选中样本
        axes[1, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=true_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 0].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 0].set_title("Selected Samples (True Curvature)")

        axes[1, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=pseudo_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 1].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 1].set_title("Selected Samples (Pseudo Curvature)")

        plt.tight_layout()

        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()

    def brier_score_loss(self, logits, labels, num_classes):
        """
        自定义 Brier Score Loss 函数
        输入:
            logits: [B, C] 分类器输出的 logits
            labels: [B] 真实类别标签
            num_classes: int 类别数量
        输出:
            brier_scores: [B] 每个样本的 Brier Score
        """
        probs = F.softmax(logits, dim=1)  # [B, C]

        # 创建 one-hot 标签
        one_hot = F.one_hot(labels, num_classes=num_classes).float()  # [B, C]

        # 计算 Brier Score
        brier_scores = ((probs - one_hot) ** 2).sum(dim=1) / num_classes  # 均值归一化

        return brier_scores


# 在CUR_NNB的基础上加上margin，但是使用真实空间上的损失曲率
@register_strategy('CUR_mlr')
class CurvatureSamplingMLR(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingMLR, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.h = cfg.CUR.H
        self.niter = 5
        self.batch_size = cfg.DATALOADER.BATCH_SIZE
        self.type = self.cfg.CUR.TYPE

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        _, all_probs, all_log_probs, _, all_embs = self.pred(with_emb=True)
        all_embs = torch.tensor(all_embs, device=device)  # [N, D]
        embs = all_embs.detach()
        entropy = -(all_probs * all_log_probs).sum(1).cpu().numpy()
        all_curvatures = []

        all_true_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            with torch.no_grad():
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels, h=self.h)
            # true_curvatures = self.approximate_curvature(inputs, targets, h=self.h)
            all_curvatures.append(curvatures)
            # all_true_curvatures.append(true_curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        # all_true_curvatures = torch.cat(all_true_curvatures, dim=0)

        # curvatures = self.approximate_curvature(embs, pseudo_labels, h=self.h, niter=self.niter)
        # true_curvatures = self.approximate_curvature(embs, true_targets, h=self.h, niter=self.niter)

        curvatures = all_curvatures.detach().cpu()
        # true_curvatures = all_true_curvatures.detach().cpu()

        # get Q_score
        all_embs = all_embs.cpu()
        sim = all_embs.mm(all_embs.transpose(1, 0))
        K = self.cfg.CUR.S_K
        sim_topk, topk = torch.topk(sim, k=K + 1, dim=1)
        sim_topk, topk = sim_topk[:, 1:], topk[:, 1:]
        wgt_topk = (sim_topk / sim_topk.sum(dim=1, keepdim=True))

        # propagate Q_score
        for i in range(self.cfg.LADA.S_PROP_ITER):
            curvatures += (wgt_topk * curvatures[topk]).sum(-1) * self.cfg.LADA.S_PROP_COEF


        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        BvSB_scores = BvSB_scores.cpu().numpy()

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        def z_score_normalize(tensor):
            mean = tensor.mean()
            std = tensor.std()
            return (tensor - mean) / (std + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        curv_norm = min_max_normalize(curvatures)
        entropy_norm = min_max_normalize(entropy)

        curvatures = self.cfg.CUR.CUR * curv_norm + self.cfg.CUR.MAR * BvSB_norm + self.cfg.CUR.ENT * entropy_norm

        c_idxs = curvatures.sort(descending=True)[1]
        M = self.cfg.LADA.S_M
        c_idxs = c_idxs.cpu().numpy()
        c_topk = c_idxs[:n * (1 + M)]
        km = KMeans(n_clusters=n)
        km.fit(all_embs[c_topk])
        dists = euclidean_distances(km.cluster_centers_, all_embs[c_topk])
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        q_idxs = c_idxs[q_idxs]

        # 排序选择 top-n 样本
        # topk_indices = torch.argsort(curvatures, descending=True)[:n]  # [n]

        # self.visualize_embeddings_2d(embs, curvatures, true_curvatures, q_idxs, epoch)

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[q_idxs]

        return selected_indices


    def approximate_curvature(self, inputs, targets, h=0.05, niter=5):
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
        self.model.eval()
        inputs.requires_grad_(True)

        for _ in range(niter):
            # Rademacher 扰动 (+1/-1) [B, C, H, W]
            v = 2 * torch.randint(0, 2, size=inputs.shape, device=device).float() - 1
            v = h * v

            if self.type == "CUR":
                logits_orig = self.model(inputs)
                loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

                # 扰动后损失
                logits_perturbed = self.model(inputs + v)
                loss_perturbed = F.cross_entropy(logits_perturbed, targets, reduction='none')  # [B]
            else:
                logits_orig = self.model(inputs)
                loss_orig = self.brier_score_loss(logits_orig, targets, self.num_classes)  # [B]

                # 扰动后损失
                logits_perturbed = self.model(inputs + v)
                loss_perturbed = self.brier_score_loss(logits_perturbed, targets, self.num_classes)  # [B]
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

    def visualize_embeddings_2d(self, embs, pseudo_curvatures, true_curvatures, selected_points, epoch, save_path = "/data/s2024104100/LAS/plots/CURE"):
        """
        在二维 embedding 空间上绘制热力图和高亮样本
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"{self.type}_CURM_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        if isinstance(true_curvatures, torch.Tensor):
            true_curvatures = true_curvatures.cpu().numpy()
        if isinstance(pseudo_curvatures, torch.Tensor):
            pseudo_curvatures = pseudo_curvatures.cpu().numpy()

        # Step 1: PCA -> 保留前50个主成分（加速 t-SNE）
        pca = PCA(n_components=50)
        embs_pca = pca.fit_transform(embs)

        # Step 2: t-SNE 降到 2D
        tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
        embs_2d = tsne.fit_transform(embs_pca)

        selected_points = embs_2d[selected_points]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 第一行：真实 vs 伪曲率
        sc0 = axes[0, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=true_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 0].set_title("True Curvature Distribution")
        plt.colorbar(sc0, ax=axes[0, 0], label="Curvature")

        sc1 = axes[0, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=pseudo_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 1].set_title("Pseudo Curvature Distribution")
        plt.colorbar(sc1, ax=axes[0, 1], label="Curvature")

        # 第二行：高亮选中样本
        axes[1, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=true_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 0].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 0].set_title("Selected Samples (True Curvature)")

        axes[1, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=pseudo_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 1].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 1].set_title("Selected Samples (Pseudo Curvature)")

        plt.tight_layout()

        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()

    def brier_score_loss(self, logits, labels, num_classes):
        """
        自定义 Brier Score Loss 函数
        输入:
            logits: [B, C] 分类器输出的 logits
            labels: [B] 真实类别标签
            num_classes: int 类别数量
        输出:
            brier_scores: [B] 每个样本的 Brier Score
        """
        probs = F.softmax(logits, dim=1)  # [B, C]

        # 创建 one-hot 标签
        one_hot = F.one_hot(labels, num_classes=num_classes).float()  # [B, C]

        # 计算 Brier Score
        brier_scores = ((probs - one_hot) ** 2).sum(dim=1) / num_classes  # 均值归一化

        return brier_scores



# 在CUR_NNB的基础上加上margin，但是使用真实空间上的损失曲率
@register_strategy('CUR_mr')
class CurvatureSamplingMR(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingMR, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.h = cfg.CUR.H
        self.niter = 5
        self.batch_size = cfg.DATALOADER.BATCH_SIZE
        self.type = self.cfg.CUR.TYPE

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        _, all_probs, _, _, all_embs = self.pred(with_emb=True)
        all_embs = torch.tensor(all_embs, device=device)  # [N, D]
        embs = all_embs.detach()

        all_curvatures = []
        all_true_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            with torch.no_grad():
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels)
            true_curvatures = self.approximate_curvature(inputs, targets)
            all_curvatures.append(curvatures)
            all_true_curvatures.append(true_curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        all_true_curvatures = torch.cat(all_true_curvatures, dim=0)

        # curvatures = self.approximate_curvature(embs, pseudo_labels, h=self.h, niter=self.niter)
        # true_curvatures = self.approximate_curvature(embs, true_targets, h=self.h, niter=self.niter)

        curvatures = all_curvatures.detach().cpu()
        true_curvatures = all_true_curvatures.detach().cpu()

        # get Q_score
        all_embs = all_embs.cpu()
        # sim = all_embs.mm(all_embs.transpose(1, 0))
        # K = self.cfg.CUR.S_K
        # sim_topk, topk = torch.topk(sim, k=K + 1, dim=1)
        # sim_topk, topk = sim_topk[:, 1:], topk[:, 1:]
        # wgt_topk = (sim_topk / sim_topk.sum(dim=1, keepdim=True))
        #
        # # propagate Q_score
        # for i in range(self.cfg.LADA.S_PROP_ITER):
        #     curvatures += (wgt_topk * curvatures[topk]).sum(-1) * self.cfg.LADA.S_PROP_COEF


        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        BvSB_scores = BvSB_scores.cpu().numpy()

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        def z_score_normalize(tensor):
            mean = tensor.mean()
            std = tensor.std()
            return (tensor - mean) / (std + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        curv_norm = min_max_normalize(curvatures)

        curvatures = self.cfg.CUR.CUR * curv_norm + self.cfg.CUR.MAR * BvSB_norm

        c_idxs = curvatures.sort(descending=True)[1]
        M = self.cfg.LADA.S_M
        c_idxs = c_idxs.cpu().numpy()
        c_topk = c_idxs[:n * (1 + M)]
        km = KMeans(n_clusters=n)
        km.fit(all_embs[c_topk])
        dists = euclidean_distances(km.cluster_centers_, all_embs[c_topk])
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        q_idxs = c_idxs[q_idxs]

        # 排序选择 top-n 样本
        # topk_indices = torch.argsort(curvatures, descending=True)[:n]  # [n]

        self.visualize_embeddings_2d(embs, curvatures, true_curvatures, q_idxs, epoch)

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[q_idxs]

        return selected_indices


    def approximate_curvature(self, inputs, targets, h=0.05, niter=5):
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
        self.model.eval()
        inputs.requires_grad_(True)

        for _ in range(niter):
            # Rademacher 扰动 (+1/-1) [B, C, H, W]
            v = 2 * torch.randint(0, 2, size=inputs.shape, device=device).float() - 1
            v = h * v

            if self.type == "CUR":
                logits_orig = self.model(inputs)
                loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

                # 扰动后损失
                logits_perturbed = self.model(inputs + v)
                loss_perturbed = F.cross_entropy(logits_perturbed, targets, reduction='none')  # [B]
            else:
                logits_orig = self.model(inputs)
                loss_orig = self.brier_score_loss(logits_orig, targets, self.num_classes)  # [B]

                # 扰动后损失
                logits_perturbed = self.model(inputs + v)
                loss_perturbed = self.brier_score_loss(logits_perturbed, targets, self.num_classes)  # [B]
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

    def visualize_embeddings_2d(self, embs, pseudo_curvatures, true_curvatures, selected_points, epoch, save_path = "/data/s2024104100/LAS/plots/CURE"):
        """
        在二维 embedding 空间上绘制热力图和高亮样本
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"{self.type}_MR_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        if isinstance(true_curvatures, torch.Tensor):
            true_curvatures = true_curvatures.cpu().numpy()
        if isinstance(pseudo_curvatures, torch.Tensor):
            pseudo_curvatures = pseudo_curvatures.cpu().numpy()

        # Step 1: PCA -> 保留前50个主成分（加速 t-SNE）
        pca = PCA(n_components=50)
        embs_pca = pca.fit_transform(embs)

        # Step 2: t-SNE 降到 2D
        tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
        embs_2d = tsne.fit_transform(embs_pca)

        selected_points = embs_2d[selected_points]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 第一行：真实 vs 伪曲率
        sc0 = axes[0, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=true_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 0].set_title("True Curvature Distribution")
        plt.colorbar(sc0, ax=axes[0, 0], label="Curvature")

        sc1 = axes[0, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                 c=pseudo_curvatures,
                                 cmap='viridis', s=10, alpha=0.8)
        axes[0, 1].set_title("Pseudo Curvature Distribution")
        plt.colorbar(sc1, ax=axes[0, 1], label="Curvature")

        # 第二行：高亮选中样本
        axes[1, 0].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=true_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 0].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 0].set_title("Selected Samples (True Curvature)")

        axes[1, 1].scatter(embs_2d[:, 0], embs_2d[:, 1],
                           c=pseudo_curvatures,
                           cmap='viridis', s=10, alpha=0.5)
        axes[1, 1].scatter(selected_points[:, 0], selected_points[:, 1],
                           c='red', s=50, edgecolor='black', marker='o')
        axes[1, 1].set_title("Selected Samples (Pseudo Curvature)")

        plt.tight_layout()

        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()

    def brier_score_loss(self, logits, labels, num_classes):
        """
        自定义 Brier Score Loss 函数
        输入:
            logits: [B, C] 分类器输出的 logits
            labels: [B] 真实类别标签
            num_classes: int 类别数量
        输出:
            brier_scores: [B] 每个样本的 Brier Score
        """
        probs = F.softmax(logits, dim=1)  # [B, C]

        # 创建 one-hot 标签
        one_hot = F.one_hot(labels, num_classes=num_classes).float()  # [B, C]

        # 计算 Brier Score
        brier_scores = ((probs - one_hot) ** 2).sum(dim=1) / num_classes  # 均值归一化

        return brier_scores
