import torch
import torch.nn as nn
import numpy as np


# FocalLoss 定义
class FocalLoss(nn.Module):
    def __init__(self, alpha_pos=None, alpha_neg=None, gamma=2.0, reduction='mean', num_classes=7):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.num_classes = num_classes
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

        # 处理正样本权重
        if alpha_pos is not None:
            if isinstance(alpha_pos, (list, tuple, np.ndarray)):
                alpha_pos = torch.tensor(alpha_pos, dtype=torch.float32)
            elif isinstance(alpha_pos, float):
                alpha_pos = torch.tensor([alpha_pos] * num_classes, dtype=torch.float32)
            else:
                raise ValueError("alpha_pos must be a float or list/tuple")
            self.register_buffer('alpha_pos', alpha_pos.view(1, -1))  # 形状 [1, num_classes]
        else:
            self.alpha_pos = None

        # 处理负样本权重
        if alpha_neg is not None:
            if isinstance(alpha_neg, (list, tuple, np.ndarray)):
                alpha_neg = torch.tensor(alpha_neg, dtype=torch.float32)
            elif isinstance(alpha_neg, float):
                alpha_neg = torch.tensor([alpha_neg] * num_classes, dtype=torch.float32)
            else:
                raise ValueError("alpha_neg must be a float or list/tuple")
            self.register_buffer('alpha_neg', alpha_neg.view(1, -1))  # 形状 [1, num_classes]
        else:
            self.alpha_neg = None

    def forward(self, inputs, targets):
        # inputs: [batch_size, num_classes], logits
        # targets: [batch_size, num_classes], 0 或 1
        bce_loss = self.bce_loss(inputs, targets)  # [batch_size, num_classes]
        inputs_sigmoid = torch.sigmoid(inputs)  # [batch_size, num_classes]
        pt = torch.where(targets == 1, inputs_sigmoid, 1 - inputs_sigmoid)  # p_t
        focal_term = (1 - pt) ** self.gamma * bce_loss  # (1 - p_t)^gamma * bce_loss

        if self.alpha_pos is not None and self.alpha_neg is not None:
            alpha_factor = torch.where(targets == 1, self.alpha_pos, self.alpha_neg)  # 广播
            focal_loss = alpha_factor * focal_term
        else:
            focal_loss = focal_term

        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        elif self.reduction == 'sum':
            return torch.sum(focal_loss)
        return focal_loss