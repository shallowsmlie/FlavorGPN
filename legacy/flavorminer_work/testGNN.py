from Model.GMforTwo import GNNGraphPred
import os
# 初始化模型
model_bitter = GNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.0,
    graph_pooling="mean",
    gnn_type="gin"
)
# 加载预训练权重
pretrained_weights_path = os.path.join('..', 'Binary_Models', 'model_bitter.pth')