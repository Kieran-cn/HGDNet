import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
import numpy as np
from random import sample
from gcnet.diffusion.cross_modal.scoremodel import ScoreNet

class CrossModalDiffusion(nn.Module):
    def __init__(self, imder_config, device='cuda'):
        super(CrossModalDiffusion, self).__init__()
        self.device = device

        # IMDER 中的扩散模型配置
        sigma = 25.0
        self.marginal_prob_std_fn = functools.partial(marginal_prob_std, sigma=sigma)
        self.diffusion_coeff_fn = functools.partial(diffusion_coeff, sigma=sigma)

        # 模态间扩散得分网络
        self.score_l = ScoreNet(marginal_prob_std=self.marginal_prob_std_fn)
        self.score_v = ScoreNet(marginal_prob_std=self.marginal_prob_std_fn)
        self.score_a = ScoreNet(marginal_prob_std=self.marginal_prob_std_fn)

        # 模态间组合和恢复模块
        self.rec_l = nn.Sequential(
            nn.Conv1d(imder_config['dim']['d_l'], imder_config['dim']['d_l'] * 2, 1),
            Group(num_channels=imder_config['dim']['d_l'] * 2, num_blocks=20, reduction=16),
            nn.Conv1d(imder_config['dim']['d_l'] * 2, imder_config['dim']['d_l'], 1)
        )
        self.rec_v = nn.Sequential(
            nn.Conv1d(imder_config['dim']['d_v'], imder_config['dim']['d_v'] * 2, 1),
            Group(num_channels=imder_config['dim']['d_v'] * 2, num_blocks=20, reduction=16),
            nn.Conv1d(imder_config['dim']['d_v'] * 2, imder_config['dim']['d_v'], 1)
        )
        self.rec_a = nn.Sequential(
            nn.Conv1d(imder_config['dim']['d_a'], imder_config['dim']['d_a'] * 2, 1),
            Group(num_channels=imder_config['dim']['d_a'] * 2, num_blocks=20, reduction=16),
            nn.Conv1d(imder_config['dim']['d_a'] * 2, imder_config['dim']['d_a'], 1)
        )
        self.MSE = nn.MSELoss()  # MSE损失用于恢复误差计算

    def forward(self, feature, matrix):
        """
        输入:
            - feature: [batch, d, seq_len] 的特征矩阵，包含缺失值
            - matrix: [batch, d, seq_len] 的缺失矩阵，1表示观测到的数据，0表示缺失值
        输出:
            - 补全后的特征矩阵
        """
        # 将 `feature` 按模态分离
        proj_x_l, proj_x_a, proj_x_v = feature

        # 处理有缺失数据的模态
        ava_modal_idx = [i for i in range(3) if matrix[i].sum() > 0]  # 获取观测到的模态
        if len(ava_modal_idx) == 1:  # 仅有一个模态
            if ava_modal_idx[0] == 0:  # 仅有文本模态
                conditions = proj_x_l
                proj_x_a = self._restore_with_diffusion(proj_x_a, self.score_a, conditions, gt=proj_x_a)
                proj_x_v = self._restore_with_diffusion(proj_x_v, self.score_v, conditions, gt=proj_x_v)
            elif ava_modal_idx[0] == 1:  # 仅有视频模态
                conditions = proj_x_v
                proj_x_l = self._restore_with_diffusion(proj_x_l, self.score_l, conditions, gt=proj_x_l)
                proj_x_a = self._restore_with_diffusion(proj_x_a, self.score_a, conditions, gt=proj_x_a)
            else:  # 仅有音频模态
                conditions = proj_x_a
                proj_x_l = self._restore_with_diffusion(proj_x_l, self.score_l, conditions, gt=proj_x_l)
                proj_x_v = self._restore_with_diffusion(proj_x_v, self.score_v, conditions, gt=proj_x_v)
        elif len(ava_modal_idx) == 2:  # 两个模态
            if set([0, 1]) == set(ava_modal_idx):  # 缺失音频模态
                conditions = torch.cat([proj_x_l, proj_x_v], dim=1)
                proj_x_a = self._restore_with_diffusion(proj_x_a, self.score_a, conditions, gt=proj_x_a)
            elif set([0, 2]) == set(ava_modal_idx):  # 缺失视频模态
                conditions = torch.cat([proj_x_l, proj_x_a], dim=1)
                proj_x_v = self._restore_with_diffusion(proj_x_v, self.score_v, conditions, gt=proj_x_v)
            elif set([1, 2]) == set(ava_modal_idx):  # 缺失文本模态
                conditions = torch.cat([proj_x_v, proj_x_a], dim=1)
                proj_x_l = self._restore_with_diffusion(proj_x_l, self.score_l, conditions, gt=proj_x_l)

        # 返回补全后的模态特征
        return proj_x_l, proj_x_a, proj_x_v

    def _restore_with_diffusion(self, proj_x, score_model, conditions, gt):
        # 使用扩散模型生成样本并计算恢复误差
        restored_proj_x = Euler_Maruyama_sampler(
            score_model, self.marginal_prob_std_fn, self.diffusion_coeff_fn,
            batch_size=proj_x.size(0), condition=conditions, device=self.device
        )
        restored_proj_x = self.rec_a(restored_proj_x) if score_model == self.score_a else (
            self.rec_v(restored_proj_x) if score_model == self.score_v else self.rec_l(restored_proj_x))
        loss = self.MSE(restored_proj_x, gt)
        return restored_proj_x


# 辅助模块和损失函数
def marginal_prob_std(t, sigma):
    return torch.sqrt((sigma ** 2) * (1 - torch.exp(-2 * t)))


def diffusion_coeff(t, sigma):
    return sigma * torch.sqrt(1 - torch.exp(-2 * t))

class CALayer(nn.Module):
    def __init__(self, num_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv_du = nn.Sequential(
            nn.Conv1d(num_channels, num_channels//reduction, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv1d(num_channels//reduction, num_channels, 1, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class RCAB(nn.Module):
    def __init__(self, num_channels, reduction, res_scale):
        super().__init__()

        body = [
            nn.Conv1d(num_channels, num_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(num_channels, num_channels, 3, 1, 1),
        ]
        body.append(CALayer(num_channels, reduction))

        self.body = nn.Sequential(*body)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x
        return res


class Group(nn.Module):
    def __init__(self, num_channels, num_blocks, reduction, res_scale=1.0):
        super().__init__()

        body = list()
        for _ in range(num_blocks):
            body += [RCAB(num_channels, reduction, res_scale)]
        body += [nn.Conv1d(num_channels, num_channels, 3, 1, 1)]
        self.body = nn.Sequential(*body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res