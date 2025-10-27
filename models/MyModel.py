import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parameter import Parameter
import numpy as np
from .BasicModule import BasicModule
from .DWT_IDWT_layer import *
import math



class RUL(BasicModule):
    def __init__(self):
        super(RUL, self).__init__()
        self.in_feature=100
        self.fft_fc = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(self.in_feature),
            nn.Linear(self.in_feature,1),
            nn.ReLU(),
            # nn.Dropout(0.5),
            # nn.Linear(5,1),
            # nn.ReLU(),
        )

    def forward(self, x):
        x=self.fft_fc(x[:,:,:self.in_feature])

        return x

class Contrast(nn.Module):
    def __init__(self):
        super(Contrast, self).__init__()
        self.in_feature=100
        self.fft_fc = nn.Sequential(
            nn.Flatten(),
            # nn.BatchNorm1d(self.in_feature),
            nn.Linear(self.in_feature,1),
            # nn.ReLU(),
            # nn.Dropout(0.5),
            # nn.Linear(5,1),
            # nn.ReLU(),
        )

    def forward(self, x):
        x1=self.fft_fc(x[:,:,:self.in_feature])
        x2=self.fft_fc(x[:,:,1024:1024+self.in_feature])

        return x1,x2
    
    
def info_nce_loss(z1,z2, temperature=0.5):
    """
    计算 InfoNCE 损失。

    参数:
        features: torch.Tensor, 特征张量，形状为 (batch_size, feature_dim)。
                  假设已经拼接了正样本对（如 [z_1, z_2, ..., z_N, z_1+, z_2+, ..., z_N+]）。
        temperature: float, 温度参数 τ。

    返回:
        loss: torch.Tensor, InfoNCE 损失标量。
    """
    # 对特征进行归一化，计算余弦相似度
    z1 = z1.unsqueeze(1)  # (batch_size, 1)
    z2 = z2.unsqueeze(1)  # (batch_size, 1)
    # z1 = F.normalize(z1, p=1,dim=0)  # (batch_size, 1)
    # z2 = F.normalize(z2, p=1,dim=0)  # (batch_size, 1)
    features = torch.cat([z1, z2], dim=0)  # (2 * batch_size, 1)
    features_expanded = features.unsqueeze(0) - features.unsqueeze(1)  # (2*batch_size, 2*batch_size)
    features_expanded = features_expanded.squeeze(2)  # (2*batch_size, 2*batch_size)
    euclidean_distances = torch.abs(features_expanded)  # (2*batch_size, 2*batch_size)
    similarity_matrix = - euclidean_distances
    # 计算相似度矩阵
    # similarity_matrix = torch.matmul(features, features.T)  # (2N, 2N)
    
    # 创建标签，正样本对在对角线两侧
    batch_size = features.shape[0] // 2
    labels = torch.cat([torch.arange(batch_size)+batch_size, torch.arange(batch_size)], dim=0).to(features.device)
    
    # Mask: 排除自身作为负样本
    mask = torch.eye(similarity_matrix.shape[0], dtype=torch.bool).to(features.device)
    
    # 相似度除以温度
    similarity_matrix = similarity_matrix / temperature
    
    # 计算 softmax 分布
    similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))  # 去掉对角线
    log_prob = F.log_softmax(similarity_matrix, dim=1)
    
    # 提取正样本对的 log-probability
    loss = -log_prob[torch.arange(similarity_matrix.shape[0]), labels]

    
    # 平均损失
    return loss.mean()

