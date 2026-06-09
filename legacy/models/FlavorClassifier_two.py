import torch.nn as nn
import torch

# 定义带分类头的模型
class FlavorClassifier(nn.Module):
    def __init__(self, pretrained_gnn, num_classes):
        super(FlavorClassifier, self).__init__()
        self.gnn = pretrained_gnn
        self.classifier = nn.Sequential(
            nn.Linear(300, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
            #是否加一个Sigmoid？
        )  # emb_dim=300，输出2个类别

    def forward(self, data):
        # 提取分子特征
        x = self.gnn(data)  # 假设GNNGraphPred输出形状为 (batch_size, emb_dim)
        x = self.classifier(x)  # 输出 (batch_size, num_classes)
        return x

