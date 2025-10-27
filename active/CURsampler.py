import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

from .utils import ActualSequentialSampler
from .sampler import register_strategy, SamplingStrategy

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)



@register_strategy('CUR')
class Cursampling(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(Cursampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        """
        主动学习查询函数，输入本次需要选择的样本数量 n
        返回选中的样本在 target domain 中的 index
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 获取预测结果
        idxs_unlabeled, all_probs, all_log_probs, logits_all, features_all = self.pred(with_emb=True)
        features_all = features_all.to(device)
        all_probs = all_probs.to(device)
        all_log_probs = all_log_probs.to(device)

        # Step 1: 计算熵 H(p) = -sum(p * log(p))
        entropy = -(all_probs * all_log_probs).sum(dim=1)  # [N]

        # Step 2: 初次聚类：KMeans 聚类成 2n 个簇（使用 KMeans++ 初始化）
        b = n
        k_initial = 2 * b
        features_np = features_all.cpu().numpy()

        # 使用 KMeans++ 初始化
        kmeans = KMeans(n_clusters=k_initial, init='k-means++', n_init=10, random_state=0).fit(features_np)
        cluster_labels = torch.from_numpy(kmeans.labels_).to(device)  # [N]

        # Step 3: 对每个簇选出置信度最高的前 a% 样本（默认 40%）
        a_percent = 0.2
        cluster_ids, counts = torch.unique(cluster_labels, return_counts=True)
        top_k_per_cluster = (counts.float() * a_percent).clamp(min=1).long()

        # 构建 mask：每个簇中熵最小的 top_k_per_cluster 个样本
        idxs_unlabeled_tensor = torch.from_numpy(idxs_unlabeled).to(device)
        high_confidence_mask = torch.zeros_like(idxs_unlabeled_tensor, dtype=torch.bool)

        # 创建一个掩码矩阵：mask_matrix[i][j] 表示第 i 个样本是否属于第 j 个簇
        N = len(cluster_labels)
        mask_matrix = torch.zeros((N, k_initial), dtype=torch.bool, device=device)
        mask_matrix.scatter_(1, cluster_labels.unsqueeze(1).long(), 1)

        # 扩展熵以匹配 mask_matrix 形状，并应用掩码获取每个簇内的熵
        entropy_expanded = entropy.unsqueeze(1).expand_as(mask_matrix)
        masked_entropy = torch.where(mask_matrix, entropy_expanded, torch.inf)

        # 在每个簇中取熵最小的 top_k_per_cluster 个样本
        _, top_indices = torch.topk(-masked_entropy, dim=0, k=top_k_per_cluster.max())

        # 将 top_indices 转换为全局索引
        selected_in_each_cluster = []
        for i in range(k_initial):
            valid_top_k = top_k_per_cluster[i]
            cluster_top_indices = top_indices[:valid_top_k, i]
            selected_in_each_cluster.append(cluster_top_indices)

        # 拼接所有选中的样本索引
        high_confidence_indices = torch.cat(selected_in_each_cluster)
        high_confidence_mask[high_confidence_indices.cpu().numpy()] = True

        # Step 4: 对高置信度样本估算损失曲率（使用扰动法近似）

        unlabeled_high_indices = idxs_unlabeled_tensor[high_confidence_mask].tolist()
        high_subset = Subset(self.query_dset, unlabeled_high_indices)

        high_loader = DataLoader(
            high_subset,
            batch_size=self.cfg.DATALOADER.BATCH_SIZE,
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            shuffle=False  # 保持顺序一致
        )

        all_inputs = []
        all_targets = []

        self.model.eval()
        with torch.no_grad():
            for inputs, targets, _, *_ in high_loader:
                inputs = inputs.to(device)
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                pseudo_labels = probs.argmax(dim=1)

                all_inputs.append(inputs.cpu())
                all_targets.append(pseudo_labels.cpu())

        # 获取所有高置信度样本的数据和伪标签
        X_high_conf = torch.cat(all_inputs).to(device)
        y_high_conf = torch.cat(all_targets).to(device)

        # X_high_conf = self.tgt_dset[torch.tensor(idxs_unlabeled_tensor[high_confidence_mask])][0].to(device)
        # y_high_conf = all_probs.argmax(dim=1)[high_confidence_mask]
        curvatures = self.approximate_curvature(X_high_conf, y_high_conf)

        # Step 5: 给每个簇赋一个“代表曲率”，等于其内高置信度样本的平均曲率
        high_conf_cluster_ids = cluster_labels[high_confidence_mask]
        cluster_curvatures = torch.zeros(k_initial, device=device)
        cluster_curvatures.scatter_reduce_(dim=0,
                                           index=high_conf_cluster_ids.long(),
                                           src=curvatures,
                                           reduce="mean")

        # Step 6: 给每个样本赋予所属簇的曲率
        sample_curvatures = cluster_curvatures[cluster_labels]  # [N]

        # Step 7: 使用 Z-score + ExpNormalize 归一化曲率和熵，并相乘
        def z_exp_normalize(x):
            x = (x - x.mean()) / (x.std() + 1e-8)
            return torch.exp(x)

        curvature_norm = z_exp_normalize(sample_curvatures)
        # entropy_norm = z_exp_normalize(entropy)
        # scores = curvature_norm * entropy_norm  # [N]
        scores = curvature_norm

        # Step 8: 加权 KMeans 聚类（权重为 scores），聚类数为 b
        weighted_features = features_np * scores.cpu().numpy()[:, None]  # [N, D]
        kmeans_final = KMeans(n_clusters=b, init='k-means++', n_init=10, random_state=0).fit(weighted_features)
        final_cluster_labels = kmeans_final.labels_

        # Step 9: 选择每个簇中距离中心最近的样本（向量化版本）
        cluster_centers = kmeans_final.cluster_centers_
        distances = cdist(weighted_features, cluster_centers)  # [N, b]
        cluster_closest_indices = torch.from_numpy(np.argmin(distances, axis=0))  # [b]

        # 最终选中的样本索引
        selected_indices = idxs_unlabeled[cluster_closest_indices.cpu().numpy()]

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

        for i in range(batch_size):  # 逐样本处理
            x = inputs[i].unsqueeze(0).clone().detach().requires_grad_(True)  # shape: [1, C, H, W]
            y = targets[i].unsqueeze(0)  # shape: [1]

            curv_i = 0.0

            for _ in range(niter):
                # Rademacher 扰动 (+1/-1)
                v = torch.randint(0, 2, size=x.shape, device=device).float()
                v[v == 0] = -1
                v = h * v

                # 原始损失
                loss_orig = F.cross_entropy(self.model(x), y)

                # 扰动后损失
                loss_perturbed = F.cross_entropy(self.model(x + v), y)

                # 梯度差分
                grad_diff = torch.autograd.grad((loss_perturbed - loss_orig), x,
                                                grad_outputs=torch.ones_like(loss_orig),
                                                create_graph=False)[0]

                # 曲率估计
                curv_i += grad_diff.view(-1).norm().item()

                # 清理缓存
                if x.grad is not None:
                    x.grad.zero_()

            curvatures[i] = curv_i / niter

        return curvatures.detach()


# 用于观察真实损失曲率对ADA效果影响的实验版本
@register_strategy('CUR_t')
class CurvatureSamplingGT(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingGT, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.h = cfg.CUR.H

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        all_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, targets, h=self.h)
            all_curvatures.append(curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)

        # 按照曲率从大到小排序
        topk_indices = torch.argsort(all_curvatures, descending=True)[:n]

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[topk_indices.cpu().numpy()]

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

            # 原始损失
            logits_orig = self.model(inputs)
            loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

            # 扰动后损失
            logits_perturbed = self.model(inputs + v)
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


# 用于观察伪标签损失曲率对ADA效果影响的实验版本
@register_strategy('CUR_f')
class CurvatureSamplingFT(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingFT, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        all_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs = inputs.to(device)
            logits = self.model(inputs)
            probs = F.softmax(logits, dim=1)
            pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels)
            all_curvatures.append(curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)

        # 按照曲率从大到小排序
        topk_indices = torch.argsort(all_curvatures, descending=True)[:n]

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[topk_indices.cpu().numpy()]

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

            # 原始损失
            logits_orig = self.model(inputs)
            loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

            # 扰动后损失
            logits_perturbed = self.model(inputs + v)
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


# 用于可视化观察熵和损失曲率关系的实验版本
@register_strategy('CUR_d')
class CurvatureSamplingDR(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingDR, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        all_curvatures = []
        all_pseudo_curvatures = []
        all_pseudo_curvatures_second = []
        all_entropies = []
        all_labels = []
        all_pseudo_labels = []
        all_pseudo_labels_second = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, targets)
            all_curvatures.append(curvatures.cpu().numpy())

            with torch.no_grad():
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)  # 防止 log(0)
                # pseudo_labels = torch.argmax(probs, dim=1)
                topk_values, topk_indices = torch.topk(probs, k=2, dim=1)
                # 提取第一和第二大类
                pseudo_labels = topk_indices[:, 0]
                pseudo_labels_second = topk_indices[:, 1]
                all_entropies.append(entropy.cpu().numpy())
                all_labels.append(targets.cpu().numpy())
                all_pseudo_labels.append(pseudo_labels.cpu().numpy())

            pseudo_curvatures = self.approximate_curvature(inputs, pseudo_labels)
            all_pseudo_curvatures.append(pseudo_curvatures.cpu().numpy())
            # pseudo_curvatures_second = self.approximate_curvature(inputs, pseudo_labels_second)
            # all_pseudo_curvatures_second.append(pseudo_curvatures_second.cpu().numpy())

        # 合并所有 batch 的曲率
        curvatures_all = np.concatenate(all_curvatures, axis=0)
        pseudo_curvatures_all = np.concatenate(all_pseudo_curvatures, axis=0)
        # pseudo_curvatures_second = np.concatenate(all_pseudo_curvatures_second, axis=0)
        entropies_all = np.concatenate(all_entropies, axis=0)
        labels_all = np.concatenate(all_labels, axis=0)
        pseudo_labels_all = np.concatenate(all_pseudo_labels, axis=0)

        self.visualize_relationships(entropies_all, curvatures_all, pseudo_curvatures_all
                                     , labels_all, pseudo_labels_all, epoch)

        # 按照曲率从大到小排序
        topk_indices = np.argsort(curvatures_all)[::-1][:n]  # 根据真实损失曲率挑选
        selected_indices = idxs_unlabeled[topk_indices]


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

            # 原始损失
            logits_orig = self.model(inputs)
            loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

            # 扰动后损失
            logits_perturbed = self.model(inputs + v)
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

    def visualize_relationships(self, entropies, curvatures, pseudo_curvatures, true_labels, pseudo_labels
                                , epoch, save_path = "/data/s2024104100/LAS/plots"):
        """
        可视化熵与真实损失曲率的关系，以及伪标签损失曲率与真实损失曲率的关系。
        :param entropies: 所有样本的熵
        :param curvatures: 所有样本的真实损失曲率
        :param pseudo_curvatures: 所有样本的伪标签损失曲率
        :param true_labels: 所有样本的真实标签
        :param pseudo_labels: 所有样本的伪标签
        """

        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"entropy_curvature_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        correct_pseudo_labels = (pseudo_labels == true_labels)  # 判断伪标签是否正确
        curvatures_minus = np.abs(curvatures-pseudo_curvatures)
        # curvatures_minus_second = np.abs(pseudo_curvatures-pseudo_curvatures_second)
        curvatures_plus = (pseudo_curvatures + pseudo_curvatures_second)/2

        plt.figure(figsize=(15, 6))

        # 熵 vs 真实损失曲率
        plt.subplot(2, 3, 1)
        plt.scatter(entropies[correct_pseudo_labels], curvatures[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(entropies[~correct_pseudo_labels], curvatures[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('Entropy')
        plt.ylabel('True Curvature')
        plt.legend()
        plt.title('Entropy vs True Curvature for epoch %d' % epoch)

        # 熵 vs 伪标签损失曲率
        plt.subplot(2, 3, 2)
        plt.scatter(entropies[correct_pseudo_labels], pseudo_curvatures[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(entropies[~correct_pseudo_labels], pseudo_curvatures[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('Entropy')
        plt.ylabel('Pseudo Curvature')
        plt.legend()
        plt.title('Pseudo Curvature vs True Curvature for epoch %d' % epoch)

        # 伪标签损失曲率 vs 真实标签损失曲率
        plt.subplot(2, 3, 3)
        plt.scatter(pseudo_curvatures[correct_pseudo_labels], curvatures[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(pseudo_curvatures[~correct_pseudo_labels], curvatures[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('Pseudo Curvature')
        plt.ylabel('True Curvature')
        plt.legend()
        plt.title('Pseudo Curvature vs True Curvature for epoch %d' % epoch)

        plt.subplot(2, 3, 4)
        plt.scatter(entropies[correct_pseudo_labels], curvatures_minus[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(entropies[~correct_pseudo_labels], curvatures_minus[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('Entropy')
        plt.ylabel('Curvature Error (|pseudo - true|)')
        plt.legend()
        plt.title('Entropy vs Curvature Error for epoch %d' % epoch)

        plt.subplot(2, 3, 5)
        plt.scatter(curvatures[correct_pseudo_labels], curvatures_plus[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(curvatures[~correct_pseudo_labels], curvatures_plus[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('True Curvature')
        plt.ylabel('Curvature Error (|pseudo - pseudo_second|)')
        plt.legend()
        plt.title('True Curvature vs Curvature Error Second for epoch %d' % epoch)

        plt.subplot(2, 3, 6)
        plt.scatter(pseudo_curvatures[correct_pseudo_labels], pseudo_curvatures_second[correct_pseudo_labels], c='blue',
                    label='Correct Pseudo Labels')
        plt.scatter(pseudo_curvatures[~correct_pseudo_labels], pseudo_curvatures_second[~correct_pseudo_labels], c='red',
                    label='Incorrect Pseudo Labels')
        plt.xlabel('Pseudo Curvature')
        plt.ylabel('Pseudo Curvature Second')
        plt.legend()
        plt.title('Pseudo Curvature vs Pseudo Curvature Second for epoch %d' % epoch)

        plt.tight_layout()

        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()


# 用于观察topk加权伪标签损失曲率对ADA效果影响的实验版本
@register_strategy('CUR_w')
class CurvatureSamplingWA(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingWA, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        topk = 2
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=int(self.cfg.DATALOADER.BATCH_SIZE), drop_last=False)

        all_pseudo_labels = []
        all_pseudo_labels_second = []
        all_probs = []
        all_probs_second = []
        all_pseudo_curvatures = []
        all_pseudo_curvatures_second = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            # 计算每个样本的topk曲率
            with torch.no_grad():
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                # pseudo_labels = torch.argmax(probs, dim=1)
                topk_values, topk_indices = torch.topk(probs, k=topk, dim=1)
                pseudo_labels = topk_indices[:, 0]
                pseudo_labels_second = topk_indices[:, 1]
                pseudo_probs = topk_values[:, 0]
                pseudo_probs_second = topk_values[:, 1]
                all_pseudo_labels_second.append(pseudo_labels_second.cpu().numpy())
                all_pseudo_labels.append(pseudo_labels.cpu().numpy())
                all_probs.append(pseudo_probs.cpu().numpy())
                all_probs_second.append(pseudo_probs_second.cpu().numpy())

            pseudo_curvatures = self.approximate_curvature(inputs, pseudo_labels)
            all_pseudo_curvatures.append(pseudo_curvatures.cpu().numpy())
            pseudo_curvatures_second = self.approximate_curvature(inputs, pseudo_labels_second)
            all_pseudo_curvatures_second.append(pseudo_curvatures_second.cpu().numpy())

        pseudo_curvatures_all = np.concatenate(all_pseudo_curvatures, axis=0)
        pseudo_curvatures_second = np.concatenate(all_pseudo_curvatures_second, axis=0)
        probs_all = np.concatenate(all_probs, axis=0)
        probs_second = np.concatenate(all_probs_second, axis=0)
        probs_add = probs_all + probs_second
        curvatures_all = (probs_all * pseudo_curvatures_all + probs_second * pseudo_curvatures_second)/probs_add

        # 按照曲率从大到小排序
        topk_indices = np.argsort(curvatures_all)[::-1][:n]  # 根据真实损失曲率挑选
        selected_indices = idxs_unlabeled[topk_indices]


        return selected_indices

    def approximate_curvature(self, inputs, targets, h=0.1, niter=5):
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

            # 原始损失
            logits_orig = self.model(inputs)
            loss_orig = F.cross_entropy(logits_orig, targets, reduction='none')  # [B]

            # 扰动后损失
            logits_perturbed = self.model(inputs + v)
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


# 使用软标签计算损失曲率的实验版本
@register_strategy('CUR_s')
class CurvatureSamplingSF(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingSF, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        temperature = 0.2
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        all_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs = inputs.to(device)
            logits = self.model(inputs)
            probs = F.softmax(logits/temperature, dim=1)
            soft_label = probs

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, soft_label)
            all_curvatures.append(curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)

        # 按照曲率从大到小排序
        topk_indices = torch.argsort(all_curvatures, descending=True)[:n]

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[topk_indices.cpu().numpy()]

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

            # 原始 log-probs
            logits_orig = self.model(inputs)
            log_probs_orig = F.log_softmax(logits_orig, dim=1)

            # 扰动后 log-probs
            logits_perturbed = self.model(inputs + v)
            log_probs_perturbed = F.log_softmax(logits_perturbed, dim=1)

            # Soft label 交叉熵损失差分
            loss_orig = -(targets * log_probs_orig).sum(dim=1)  # [B]
            loss_perturbed = -(targets * log_probs_perturbed).sum(dim=1)  # [B]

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