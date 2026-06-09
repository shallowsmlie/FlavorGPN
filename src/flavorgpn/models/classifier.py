import torch.nn as nn
import torch
from kan import KAN

class FlavorClassifier(nn.Module):
    def __init__(self, pretrained_gnn, num_classes):
        super(FlavorClassifier, self).__init__()
        self.gnn = pretrained_gnn
        self.classifier = nn.Sequential(
            nn.Linear(300, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(64, num_classes)
        )  # emb_dim=300，输出7个类别

    def forward(self, data):
        # 提取分子特征
        x = self.gnn(data)  # 假设GNNGraphPred输出形状为 (batch_size, emb_dim)
        x = self.classifier(x)  # 输出 (batch_size, num_classes)
        return x


class FlavorClassifier_diff(nn.Module):
    def __init__(self, pretrained_gnn, num_classes,
                 emb_dim=300, num_clusters=10, use_diffpool=False):
        super().__init__()
        self.gnn = pretrained_gnn
        self.use_diffpool = use_diffpool
        self.num_clusters = num_clusters
        self.emb_dim = emb_dim

        # Diffpool 情况下的输入维度是 num_clusters * emb_dim
        #n_dim = num_clusters * emb_dim if use_diffpool else emb_dim
        in_dim = emb_dim  # 现在是池化后的单向量


        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(64, num_classes)
        )

    def forward(self, data):
        if self.use_diffpool:
            graph_emb, link_loss, ent_loss = self.gnn(data)
            out = self.classifier(graph_emb)
            return out, link_loss, ent_loss
        else:
            graph_emb = self.gnn(data)
            out = self.classifier(graph_emb)
            return out

# 定义具有共享层的分类头的模型
class FlavorClassifier_KAN(nn.Module):
    def __init__(self, pretrained_gnn, num_classes):
        super(FlavorClassifier_KAN, self).__init__()
        self.gnn = pretrained_gnn
        # 使用 KAN 替代 MLP

        self.classifier = KAN(
            width=[300, 32, num_classes],  # 输入 300 维，隐藏层 64 节点，输出 7 个类别
            grid=5,  # 网格大小，控制样条分段
            k=3,  # 样条阶数，较低以减少波动
            noise_scale=0.2,  # 噪声缩放，防止过拟合
            base_fun=torch.nn.ReLU(),  # 基础激活函数
            symbolic_enabled=False,  # 关闭符号计算以提高效率
            affine_trainable=True,  # 允许训练仿射参数
            grid_eps=1.0,  # 均匀网格
            grid_range=[-1, 1],  # 网格范围
            sp_trainable=True,  # 样条缩放可训练
            sb_trainable=True,  # 基础缩放可训练
            device='cuda' if torch.cuda.is_available() else 'cpu',  # 自动选择设备
            seed=42,  # 固定随机种子，减少结果波动
            save_act=False,  # 不保存中间激活
            sparse_init=False,  # 使用密集初始化
            auto_save=False,  # 不自动保存检查点
            ckpt_path='./model',  # 检查点路径
        )

    def forward(self, data):
        # 提取分子特征
        x = self.gnn(data)  # 假设 GNN 输出形状为 (batch_size, emb_dim=300)
        x = self.classifier(x)  # 输出 (batch_size, num_classes)
        return x