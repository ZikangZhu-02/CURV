import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from model.network import MultiClassify
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist
from torch.utils.data.sampler import Sampler, SubsetRandomSampler
from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim

from .utils import ActualSequentialSampler
from .sampler import register_strategy, SamplingStrategy
from .utils import row_norms, kmeans_plus_plus_opt, get_embedding, ActualSequentialSampler, get_consistency
from .TQS_trans import *
from dataset.ASDADataset import ASDADataset
from dataset.image_list import ImageList
from solver import get_solver
from model import get_model
import utils.utils as utils

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)


@register_strategy('TQSC')
class TQSCSampling(SamplingStrategy):
    """
    Implements CLUE: CLustering via Uncertainty-weighted Embeddings
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(TQSCSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.random_state = np.random.RandomState(cfg.SEED)
        self.transform1 = {'train':train_transform1, 'query':train_transform1, 'test':train_transform1}
        self.transform2 = {'train':train_transform2, 'query':train_transform2, 'test':train_transform2}
        self.transform3 = {'train':train_transform3, 'query':train_transform3, 'test':train_transform3}
        self.transform4 = {'train':train_transform4, 'query':train_transform4, 'test':train_transform4}
        self.transform5 = {'train':train_transform5, 'query':train_transform5, 'test':train_transform5}
        self.src_dset1 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                           num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                           num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform1)
        self.src_dset2 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform2)
        self.src_dset3 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform3)
        self.src_dset4 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform4)
        self.src_dset5 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform5)

        self.Multi = MultiClassify(bottleneck_dim=256, class_num=num_classes).to(device)
        self.opt_multi = optim.Adam(self.Multi.parameters(), lr=cfg.OPTIM.SOURCE_LR)



    def train_uda(self, epochs=1):
        """
            Unsupervised adaptation of source model to target at round 0
            Returns:
                Model post adaptation
        """
        source = self.cfg.DATASET.SOURCE_DOMAIN
        target = self.cfg.DATASET.TARGET_DOMAIN
        uda_strat = self.cfg.ADA.UDA

        adapt_dir = os.path.join('checkpoints', 'adapt')
        adapt_net_file = os.path.join(adapt_dir, '{}_{}_{}_{}_{}.pth'.format(uda_strat, source, target,
                                                        self.cfg.MODEL.BACKBONE.NAME, self.cfg.TRAINER.MAX_UDA_EPOCHS))

        if not os.path.exists(adapt_dir):
            os.makedirs(adapt_dir)

        if self.cfg.TRAINER.LOAD_FROM_CHECKPOINT and os.path.exists(adapt_net_file):
            logging.info('Found pretrained uda checkpoint, loading...')
            adapt_model = get_model('AdaptNet', num_cls=self.num_classes, weights_init=adapt_net_file,
                                    model=self.cfg.MODEL.BACKBONE.NAME)
        else:
            src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader = self.build_loaders()

            src_train_loader = self.src_dset.get_loaders()[0]
            target_train_dset = self.tgt_dset.get_dsets()[0]
            train_sampler = SubsetRandomSampler(self.tgt_dset.train_idx[self.idxs_lb])
            tgt_sup_loader = torch.utils.data.DataLoader(target_train_dset, sampler=train_sampler,
                                                         num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                         batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
            tgt_unsup_loader = torch.utils.data.DataLoader(target_train_dset, shuffle=True,
                                                           num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                           batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

            logging.info('No pretrained checkpoint found, training...')
            adapt_model = get_model('AdaptNet', num_cls=self.num_classes, src_weights_init=self.model,
                                    model=self.cfg.MODEL.BACKBONE.NAME, normalize=self.cfg.MODEL.NORMALIZE, temp=self.cfg.MODEL.TEMP)
            opt_net_tgt = utils.get_optim(self.cfg.OPTIM.UDA_NAME, adapt_model.tgt_net.parameters(self.cfg.OPTIM.UDA_LR, self.cfg.OPTIM.BASE_LR_MULT),
                                         lr=self.cfg.OPTIM.UDA_LR)
            uda_solver = get_solver(uda_strat, adapt_model.tgt_net, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader,
                       joint_sup_loader, opt_net_tgt, False, self.device, self.cfg)

            for epoch in range(epochs):
                print("Running uda epoch {}/{}".format(epoch, epochs))
                if uda_strat in ['dann']:
                    opt_discrim = optim.Adadelta(adapt_model.discrim.parameters(), lr=self.cfg.OPTIM.UDA_LR)
                    uda_solver.solve(epoch, adapt_model.discrim, opt_discrim)
                elif uda_strat in ['mme']:
                    uda_solver.solve(epoch)
                else:
                    logging.info('Warning: no uda training with {}, skipped'.format(uda_strat))
                    return self.model

            adapt_model.save(adapt_net_file)

        self.model = adapt_model.tgt_net
        self.train_multi()
        return self.model


    def train_multi(self):
        self.model.eval()
        self.Multi.train()
        iters = self.build_loaders_samll()
        for batch_idx, ((data1, target1, _), (data2, target2, _), (data3, target3, _),
                        (data4, target4, _), (data5, target5, _)) in enumerate(iters):
            data1 = data1.to(self.device)
            data2 = data2.to(self.device)
            data3 = data3.to(self.device)
            data4 = data4.to(self.device)
            data5 = data5.to(self.device)

            target1 = target1.to(self.device)
            target2 = target2.to(self.device)
            target3 = target3.to(self.device)
            target4 = target4.to(self.device)
            target5 = target5.to(self.device)

            with torch.no_grad():
                _, feature1 = self.model(data1, with_emb=True)
                _, feature2 = self.model(data2, with_emb=True)
                _, feature3 = self.model(data3, with_emb=True)
                _, feature4 = self.model(data4, with_emb=True)
                _, feature5 = self.model(data5, with_emb=True)

            self.opt_multi.zero_grad()

            y1_d1, y2_d1, y3_d1, y4_s1, y5_s1 = self.Multi(feature1.detach())
            y1_d2, y2_d2, y3_d2, y4_s2, y5_s2 = self.Multi(feature2.detach())
            y1_d3, y2_d3, y3_d3, y4_s3, y5_s3 = self.Multi(feature3.detach())
            y1_d4, y2_d4, y3_d4, y4_s4, y5_s4 = self.Multi(feature4.detach())
            y1_d5, y2_d5, y3_d5, y4_s5, y5_s5 = self.Multi(feature5.detach())

            consistency1 = get_consistency(y1_d1, y2_d1, y3_d1, y4_s1, y5_s1)
            consistency2 = get_consistency(y1_d2, y2_d2, y3_d2, y4_s2, y5_s2)
            consistency3 = get_consistency(y1_d3, y2_d3, y3_d3, y4_s3, y5_s3)
            consistency4 = get_consistency(y1_d4, y2_d4, y3_d4, y4_s4, y5_s4)
            consistency5 = get_consistency(y1_d5, y2_d5, y3_d5, y4_s5, y5_s5)
            consistency = torch.mean(consistency1) + torch.mean(consistency2) + torch.mean(consistency3) + \
                           torch.mean(consistency4) + torch.mean(consistency5)

            loss1 = F.cross_entropy(y1_d1, target1)
            loss2 = F.cross_entropy(y2_d2, target2)
            loss3 = F.cross_entropy(y3_d3, target3)
            loss4 = F.cross_entropy(y4_s4, target4)
            loss5 = F.cross_entropy(y5_s5, target5)
            loss = loss1 + loss2 + loss3 + loss4 + loss5 + consistency

            loss.backward()
            self.opt_multi.step()


    def build_loaders_samll(self):
        # create joint src_tgt_sup loader as commonly used
        joint_list = [self.src_dset.train_dataset.samples[_] for _ in self.src_dset.train_idx] + \
                        [self.tgt_dset.train_dataset.samples[_] for _ in self.tgt_dset.train_idx[self.idxs_lb]]

        # use source train transform
        join_transform1 = self.src_dset1.get_dsets()[0].transform
        joint_train_ds1 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform1)
        joint_sup_loader1 = DataLoader(joint_train_ds1, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform2 = self.src_dset2.get_dsets()[0].transform
        joint_train_ds2 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform2)
        joint_sup_loader2 = DataLoader(joint_train_ds2, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform3 = self.src_dset3.get_dsets()[0].transform
        joint_train_ds3 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform3)
        joint_sup_loader3 = DataLoader(joint_train_ds3, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform4 = self.src_dset4.get_dsets()[0].transform
        joint_train_ds4 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform4)
        joint_sup_loader4 = DataLoader(joint_train_ds4, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform5 = self.src_dset5.get_dsets()[0].transform
        joint_train_ds5 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform5)
        joint_sup_loader5 = DataLoader(joint_train_ds5, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        iters = zip(joint_sup_loader1, joint_sup_loader2, joint_sup_loader3, joint_sup_loader4, joint_sup_loader5)

        return iters


    def train(self, epoch):
        src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader = self.build_loaders()

        if self.opt_net_tgt is None:
            self.opt_net_tgt = utils.get_optim(self.cfg.OPTIM.NAME, self.model.parameters(self.cfg.OPTIM.ADAPT_LR,
                                   self.cfg.OPTIM.BASE_LR_MULT), lr=self.cfg.OPTIM.ADAPT_LR, weight_decay=0.00001)

        if self.opt_discrim is None:
            self.opt_discrim = utils.get_optim(self.cfg.OPTIM.NAME, self.discrim.parameters(), lr=self.cfg.OPTIM.ADAPT_LR, weight_decay=0)

        solver = get_solver(self.cfg.ADA.DA, self.model, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader,
                                     joint_sup_loader, self.opt_net_tgt, True, self.device, self.cfg)

        if self.cfg.ADA.DA in ['dann']:
            solver.solve(epoch, self.discrim, self.opt_discrim)
        elif self.cfg.ADA.DA in ['LAA', 'RAA']:
            train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx)
            seq_query_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                           num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                           batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
            solver.solve(epoch, seq_query_loader)
        else:
            solver.solve(epoch)

        self.train_multi()
        return self.model


    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        idxs_unlabeled, all_probs, _, _, all_embs = self.pred(with_emb=True)

        self.model.eval()
        self.Multi.eval()
        all_curvatures = []
        all_consistency = []
        all_avg_probs = []
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            with torch.no_grad():
                inputs = inputs.to(device)
                logits, features = self.model(inputs, with_emb=True)
                y1, y2, y3, y4, y5 = self.Multi(features)
                probs = torch.stack([
                    F.softmax(y1, dim=1),
                    F.softmax(y2, dim=1),
                    F.softmax(y3, dim=1),
                    F.softmax(y4, dim=1),
                    F.softmax(y5, dim=1)
                ], dim=0)  # shape: [5, N, C]
                avg_probs = probs.mean(dim=0)  # shape: [N, C]
                pseudo_labels = avg_probs.argmax(dim=1)  # shape: [N]
                all_avg_probs.append(avg_probs)

            # 计算每个样本的曲率
            curvatures = self.approximate_curvature(inputs, pseudo_labels, h=self.cfg.CUR.H)
            all_curvatures.append(curvatures)
            consistency = get_consistency(y1, y2, y3, y4, y5)
            all_consistency.append(consistency)

        # 合并所有 batch 的曲率
        all_curvatures = torch.cat(all_curvatures, dim=0)
        all_consistency = torch.cat(all_consistency, dim=0)
        all_avg_probs = torch.cat(all_avg_probs, dim=0)
        # Compute BvSB margin，并进行降序排列，分数越高代表越不确定
        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1])
        avg_top2 = torch.topk(all_avg_probs, 2).values
        avg_BvSB_scores = 1 - (avg_top2[:, 0] - avg_top2[:, 1])

        def min_max_normalize(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-8)  # 加小数防止除以0

        BvSB_norm = min_max_normalize(BvSB_scores)
        avg_BvSB_norm = min_max_normalize(avg_BvSB_scores)
        curv_norm = min_max_normalize(all_curvatures)
        cons_norm = min_max_normalize(all_consistency)

        # combined_scores = curv_norm + cons_norm + (avg_BvSB_norm + BvSB_norm)/2
        combined_scores = self.cfg.CUR.CUR * curv_norm + self.cfg.CUR.MAR * BvSB_norm + \
                           self.cfg.CUR.AVG * avg_BvSB_norm + self.cfg.CUR.CONS * cons_norm
        # combined_scores = curv_norm + BvSB_norm

        # 先聚类再选，增加多样性
        topk_indices = self.cluster_and_select(all_embs, combined_scores, n, 1)
        selected_indices = idxs_unlabeled[topk_indices]

        self.visualize_metrics(all_embs, curv_norm, cons_norm,
                          BvSB_norm, avg_BvSB_norm, combined_scores, topk_indices, epoch)

        # 直接选取最大的几个
        # topk_indices = torch.argsort(combined_scores, descending=True)[:n]
        #
        # # 返回原始数据集中的 index
        # selected_indices = idxs_unlabeled[topk_indices.cpu().numpy()]
        #
        # self.visualize_metrics(all_embs, curv_norm, cons_norm,
        #                   BvSB_norm, avg_BvSB_norm, combined_scores, topk_indices.cpu().numpy(), epoch)

        return selected_indices


    def approximate_curvature(self, inputs, targets, h=0.05, niter=5):
        """
        使用扰动法近似估计损失曲率（loss curvature）
        返回每个样本的平均曲率估计值 [B]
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

    def visualize_metrics(self, all_embs, all_curvatures, all_consistency,
                          BvSB_scores, avg_BvSB_scores, combined_scores, selected_indices, epoch, save_path = "/data/s2024104100/LAS/plots"):

        timestamp = time.strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
        filename = f"TQS_curv_cons_{self.src_dset.domain}_{self.tgt_dset.domain}_{epoch}_{timestamp}.png"
        full_save_path = os.path.join(save_path, filename)

        # 转换为 numpy 数组
        embs = all_embs.cpu().numpy()
        curvs = all_curvatures.cpu().numpy()
        cons = all_consistency.cpu().numpy()
        bvsb = BvSB_scores.cpu().numpy()
        avg_bvsb = avg_BvSB_scores.cpu().numpy()
        comb = combined_scores.cpu().numpy()

        # Step 1: PCA -> 保留前50个主成分（加速 t-SNE）
        pca = PCA(n_components=50)
        embs_pca = pca.fit_transform(embs)

        # Step 2: t-SNE 降到 2D
        tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
        embs_2d = tsne.fit_transform(embs_pca)

        # Step 3: 绘图
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        cmap = 'viridis'

        def plot_scatter(ax, x, y, values, title, selected_idx):
            # 所有样本
            sc = ax.scatter(x, y, c=values, cmap=cmap, s=10, alpha=0.6)

            # 高亮选中的样本
            ax.scatter(x[selected_idx], y[selected_idx],
                       c='red', edgecolor='black', s=100, linewidths=1.5, label='Selected')

            ax.set_title(title)
            ax.axis('off')
            plt.colorbar(sc, ax=ax, fraction=0.03)

        plot_scatter(axes[0, 0], embs_2d[:, 0], embs_2d[:, 1], curvs, "Curvature", selected_indices)
        plot_scatter(axes[0, 1], embs_2d[:, 0], embs_2d[:, 1], cons, "Consistency", selected_indices)
        plot_scatter(axes[0, 2], embs_2d[:, 0], embs_2d[:, 1], avg_bvsb, "Avg BvSB Score", selected_indices)
        plot_scatter(axes[1, 0], embs_2d[:, 0], embs_2d[:, 1], bvsb, "BvSB Score", selected_indices)
        plot_scatter(axes[1, 1], embs_2d[:, 0], embs_2d[:, 1], comb, "Combined Score", selected_indices)

        # 第6张图：只包含 curvature + avg_BvSB + BvSB 的组合
        part_score = curvs + (bvsb + avg_bvsb)/2

        plot_scatter(axes[1, 2], embs_2d[:, 0], embs_2d[:, 1], part_score,
                     "Part Combined Score (Curv + Avg BvSB + BvSB)", selected_indices)

        plt.tight_layout()
        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        print(f"image has been saved to: {full_save_path}")

        plt.close()


    def cluster_and_select(self, all_embs, combined_scores, num_clusters, samples_per_cluster):
        """
        :param all_embs: tensor of shape [N, D]
        :param combined_scores: tensor of shape [N], 表示每个样本的综合得分
        :param num_clusters: int, 要聚成多少个类
        :param samples_per_cluster: 每个类中要选多少个样本
        :return: numpy array of indices selected from unlabeled set (local index)
        """

        # Step 1: 聚类
        embs = all_embs.cpu().numpy()
        kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(embs)
        labels = kmeans.labels_  # 每个样本所属的 cluster 编号

        selected_indices = []

        # Step 2: 每个 cluster 里挑出得分最高的几个样本
        for cluster_id in range(num_clusters):
            mask = (labels == cluster_id)
            cluster_scores = combined_scores[mask]

            # 获取当前 cluster 内所有样本在原始数组中的索引
            cluster_indices = np.where(mask)[0]

            # 按照得分排序，取 top-k
            topk = torch.topk(cluster_scores, min(samples_per_cluster, len(cluster_indices)), largest=True).indices.tolist()
            selected_indices.extend(cluster_indices[topk])

        return np.array(selected_indices)