import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from scipy.spatial.distance import cdist

from .utils import ActualSequentialSampler
from .sampler import register_strategy, SamplingStrategy
from .utils import row_norms, kmeans_plus_plus_opt, get_embedding, ActualSequentialSampler

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)



@register_strategy('CLUE_c')
class CLUESampling(SamplingStrategy):
    """
    Implements CLUE: CLustering via Uncertainty-weighted Embeddings
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CLUESampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.random_state = np.random.RandomState(cfg.SEED)
        self.T = 0.1

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        self.model.eval()

        if 'LeNet' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 500
        elif 'ResNet34' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 512
        elif 'ResNet50' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 256

        # Get embedding of target instances
        tgt_emb, tgt_lab, tgt_preds, tgt_pen_emb = get_embedding(self.model, data_loader, self.device,
                                                                       self.num_classes, \
                                                                       self.cfg, with_emb=True, emb_dim=emb_dim)
        tgt_pen_emb = tgt_pen_emb.cpu().numpy()
        all_curvatures = []

        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs = inputs.to(device)
            logits = self.model(inputs)
            probs = F.softmax(logits, dim=1)
            pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels)
            all_curvatures.append(curvatures)

        sample_weights = np.concatenate(all_curvatures, axis=0)
        # Run weighted K-means over embeddings
        km = KMeans(n)
        km.fit(tgt_pen_emb, sample_weight=sample_weights)

        # Find nearest neighbors to inferred centroids
        dists = euclidean_distances(km.cluster_centers_, tgt_pen_emb)
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        return idxs_unlabeled[q_idxs]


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
        return curvatures.detach().cpu().numpy()


# 先从每个类别中选出曲率最高的部分样本构成候选集，再从中挑出曲率最大的一些样本。
@register_strategy('CUR_cb')
class CurvatureSamplingCB(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingCB, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        all_curvatures = []
        all_preds = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs = inputs.to(device)
            logits = self.model(inputs)
            probs = F.softmax(logits, dim=1)
            pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels)
            all_curvatures.append(curvatures)
            all_preds.append(pseudo_labels)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        all_preds = torch.cat(all_preds, dim=0)
        idxs_unlabeled = torch.from_numpy(idxs_unlabeled).to(device)

        class_topk = {}
        topk_per_class = 3   # 每类先取前 5 个高曲率样本（可调）
        for cls in range(self.num_classes):
            mask = (all_preds == cls)
            if mask.sum() == 0:
                continue
            scores_cls = all_curvatures[mask]
            indices_cls = idxs_unlabeled[mask]
            # 取当前类中曲率最大的 topk 个样本
            topk_scores, topk_local_indices = torch.topk(scores_cls, min(topk_per_class, mask.sum()), largest=True)
            topk_global_indices = indices_cls[topk_local_indices]
            class_topk[cls] = list(zip(topk_scores.cpu(), topk_global_indices.cpu()))

        # 合并所有类别的 topk 样本
        combined_candidates = []
        for cls in class_topk:
            combined_candidates.extend(class_topk[cls])

        # 转换为张量进行排序
        combined_scores, combined_indices = zip(*combined_candidates)
        combined_scores = torch.tensor(combined_scores)
        combined_indices = torch.tensor(combined_indices)

        # 在合并候选集中选择整体最高曲率的 b 个样本
        final_topk = min(n, len(combined_candidates))
        _, final_topk_local = torch.topk(combined_scores, final_topk, largest=True)
        selected_indices = combined_indices[final_topk_local].numpy()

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



@register_strategy('margin_c')
class MarginSamplingCU(SamplingStrategy):
    """
    Implements margin based sampling
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(MarginSamplingCU, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        idxs_unlabeled, all_probs, _, _ = self.pred()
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

        all_curvatures = torch.cat(all_curvatures, dim=0)
        idxs_unlabeled = torch.from_numpy(idxs_unlabeled).to(device)
        # Compute BvSB margin，并进行降序排列，分数越高代表越不确定
        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        bvsb_descending = BvSB_scores.sort(descending=True)[1]

        # 分成两组：前50%是 high uncertainty 区域，后50%是 moderate confidence 区域
        sample_ratio = 0.8
        total_samples = len(idxs_unlabeled)
        mid_idx = int(total_samples*sample_ratio)

        # A组：high uncertainty → 只选 BvSB 最大（即排名靠前）
        a_indices = bvsb_descending[:mid_idx]  # 前50%
        a_bvsb = BvSB_scores[a_indices]
        a_topk = min(int(n * sample_ratio), len(a_indices))
        _, a_selected_local = torch.topk(a_bvsb, a_topk, largest=True)
        a_selected_global = a_indices[a_selected_local]

        # B组：moderate confidence → 选 Curvature 最大
        b_indices = bvsb_descending[mid_idx:]  # 后50%
        b_curvatures = all_curvatures[b_indices]
        b_topk = n - a_topk
        if len(b_indices) > 0:
            _, b_selected_local = torch.topk(b_curvatures, min(b_topk, len(b_indices)), largest=True)
            b_selected_global = b_indices[b_selected_local]
        else:
            b_selected_global = torch.tensor([], device=device, dtype=torch.long)

        # 合并结果
        selected_indices_global = torch.cat([a_selected_global, b_selected_global], dim=0)
        selected_indices_cpu = selected_indices_global.cpu().numpy()

        # 返回原始数据集中的 index
        return idxs_unlabeled[selected_indices_cpu].cpu().numpy()

        # q_idxs = (BvSB_scores).sort(descending=True)[1][:n]
        # q_idxs = q_idxs.cpu().numpy()
        # return idxs_unlabeled[q_idxs]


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


# 将margin得分和曲率得分分别归一化后相加的做法
@register_strategy('CUR_m')
class CurvatureSamplingMA(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingMA, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        _, all_probs, _, _ = self.pred()
        all_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            with torch.no_grad():
                inputs = inputs.to(device)
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels, h=self.cfg.CUR.H)
            all_curvatures.append(curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        # Compute BvSB margin，并进行降序排列，分数越高代表越不确定
        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        def z_score_normalize(tensor):
            mean = tensor.mean()
            std = tensor.std()
            return (tensor - mean) / (std + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        curv_norm = min_max_normalize(all_curvatures)

        # BvSB_norm = z_score_normalize(BvSB_scores)
        # curv_norm = z_score_normalize(all_curvatures)

        combined_scores = self.cfg.CUR.MAR * BvSB_norm + curv_norm

        topk_indices = torch.argsort(combined_scores, descending=True)[:n]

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



# 将entropy得分和曲率得分分别归一化后相加的做法
@register_strategy('CUR_e')
class CurvatureSamplingEN(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingEN, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        idxs_unlabeled, all_probs, all_log_probs, _ = self.pred()
        all_curvatures = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs = inputs.to(device)
            logits = self.model(inputs)
            probs = F.softmax(logits, dim=1)
            pseudo_labels = probs.argmax(dim=1)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels, h=self.cfg.CUR.H)
            all_curvatures.append(curvatures)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        # Compute BvSB margin，并进行降序排列，分数越高代表越不确定
        entropy = -(all_probs * all_log_probs).sum(1)

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        ENtropy_norm = min_max_normalize(entropy)
        curv_norm = min_max_normalize(all_curvatures)

        combined_scores = ENtropy_norm + curv_norm

        topk_indices = torch.argsort(combined_scores, descending=True)[:n]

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


# 观察真实曲率和伪曲率到底差异在什么地方
@register_strategy('CUR_tf')
class CurvatureSamplingTF(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CurvatureSamplingTF, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                  num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

        _, all_probs, _, _, all_embs = self.pred(with_emb=True)

        all_curvatures = []
        all_pseudo_curvatures = []
        all_entropies = []

        self.model.eval()
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, targets, h=self.cfg.CUR.H, niter=10)
            all_curvatures.append(curvatures.cpu().numpy())

            with torch.no_grad():
                logits = self.model(inputs)
                probs = F.softmax(logits, dim=1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)  # 防止 log(0)
                # pseudo_labels = torch.argmax(probs, dim=1)
                topk_values, topk_indices = torch.topk(probs, k=2, dim=1)
                # 提取第一和第二大类
                pseudo_labels = topk_indices[:, 0]
                all_entropies.append(entropy.cpu().numpy())

            pseudo_curvatures = self.approximate_curvature(inputs, pseudo_labels, h=self.cfg.CUR.H, niter=10)
            all_pseudo_curvatures.append(pseudo_curvatures.cpu().numpy())

        # 合并所有 batch 的曲率
        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        curvatures_all = np.concatenate(all_curvatures, axis=0)
        pseudo_curvatures_all = np.concatenate(all_pseudo_curvatures, axis=0)
        entropies_all = np.concatenate(all_entropies, axis=0)

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        curv_norm = min_max_normalize(curvatures_all)
        pseudo_curv_norm = min_max_normalize(pseudo_curvatures_all)
        entropy_norm = min_max_normalize(entropies_all)

        metrics_dict = {
            'True Curvature': curv_norm,
            'Pseudo Curvature': pseudo_curv_norm,
            'BvSB': BvSB_norm.cpu().numpy(),
            'Entropy': entropy_norm
        }
        self.visualize_embeddings(all_embs, metrics_dict, epoch, n)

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

    def visualize_embeddings(self, all_embs, metrics_dict, epoch, n=10, save_path = "/data/s2024104100/LAS/plots"):
        """
        可视化嵌入空间中的样本，并根据不同指标绘制热力图和高亮选中样本。

        参数：
            all_embs: 所有样本的嵌入向量 (N, D)
            metrics_dict: 包含各种指标的字典，如 {'curv': curvatures_all, ...}
            n: 要高亮的样本数
        """
        # Step 1: PCA + t-SNE 降维到2D

        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"CUR_TF_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        pca = PCA(n_components=50)
        embs_pca = pca.fit_transform(all_embs)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embs_2d = tsne.fit_transform(embs_pca)

        metric_names = list(metrics_dict.keys())
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        cmap = 'viridis'

        selected_masks = {}
        for name, values in metrics_dict.items():
            top_indices = np.argsort(values)[::-1][:n]  # 从大到小取前n个
            mask = np.zeros(len(values), dtype=bool)
            mask[top_indices] = True
            selected_masks[name] = mask

        # 第一排：热力图（每个指标按数值着色）
        for i, (name, values) in enumerate(metrics_dict.items()):
            sc = axes[0, i].scatter(embs_2d[:, 0], embs_2d[:, 1],
                                    c=values, cmap=cmap, s=10, alpha=0.8)
            plt.colorbar(sc, ax=axes[0, i], label=name)
            axes[0, i].set_title(f'{name} Heatmap')
            axes[0, i].axis('off')

        # 第二排：高亮 top-n 样本
        for i, name in enumerate(metric_names):
            axes[1, i].scatter(embs_2d[:, 0], embs_2d[:, 1], c='lightgray', s=10, alpha=0.5)
            mask = selected_masks[name]
            axes[1, i].scatter(embs_2d[mask, 0], embs_2d[mask, 1], c='red', s=20, label=f'Top-{n}')
            axes[1, i].set_title(f'{name} Top {n} Samples')
            axes[1, i].legend()
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()