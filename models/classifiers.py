"""
多种分类头定义
在冻结的 BERT 特征之上训练不同复杂度的分类器

包含:
  1. DNN: 全连接神经网络（基线）
  2. TextCNN: 1D 卷积神经网络
  3. BiLSTM: 双向 LSTM
  4. BiLSTM_Attention: 双向 LSTM + 自注意力机制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import BERT_HIDDEN_SIZE, NUM_CLASSES


# ======================== 1. DNN（全连接基线） ========================

class DNNClassifier(nn.Module):
    """
    全连接神经网络分类器
    结构: Linear → BN → ReLU → Dropout → Linear → BN → ReLU → Dropout → Output
    """
    def __init__(self, input_dim=BERT_HIDDEN_SIZE, hidden_dims=None, 
                 num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


# ======================== 2. TextCNN ========================

class TextCNNClassifier(nn.Module):
    """
    TextCNN 分类器
    使用多种卷积核大小 (3, 4, 5) 捕获不同 n-gram 特征
    注意：输入需要 reshape 为 (batch, 1, hidden_dim) 以适配 1D 卷积
    """
    def __init__(self, input_dim=BERT_HIDDEN_SIZE, num_filters=128,
                 filter_sizes=None, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        if filter_sizes is None:
            filter_sizes = [2, 3, 4, 5]
        
        # 多尺度 1D 卷积
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, num_filters, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
            )
            for k in filter_sizes
        ])
        
        # 全局最大池化后的全连接
        self.fc = nn.Sequential(
            nn.Linear(num_filters * len(filter_sizes), 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, input_dim) → (batch, 1, input_dim) for Conv1d
        x = x.unsqueeze(1)
        
        # 多尺度卷积 + 全局最大池化
        conv_outputs = []
        for conv in self.convs:
            c = conv(x)              # (batch, num_filters, seq_len')
            c = F.adaptive_max_pool1d(c, 1).squeeze(-1)  # (batch, num_filters)
            conv_outputs.append(c)
        
        # 拼接所有卷积输出
        out = torch.cat(conv_outputs, dim=1)  # (batch, num_filters * len(filter_sizes))
        return self.fc(out)


# ======================== 3. BiLSTM ========================

class BiLSTMClassifier(nn.Module):
    """
    双向 LSTM 分类器
    将 BERT 特征视为单步序列，通过 LSTM 建模
    """
    def __init__(self, input_dim=BERT_HIDDEN_SIZE, hidden_dim=256,
                 num_layers=2, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),  # *2 因为双向
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, input_dim) → (batch, 1, input_dim) for LSTM
        x = x.unsqueeze(1)
        
        lstm_out, (h_n, _) = self.lstm(x)
        # h_n: (num_layers*2, batch, hidden_dim)
        # 取最后一层的前向和后向隐状态拼接
        forward_h = h_n[-2]   # 最后一层前向
        backward_h = h_n[-1]  # 最后一层后向
        combined = torch.cat([forward_h, backward_h], dim=1)  # (batch, hidden_dim*2)
        
        return self.fc(combined)


# ======================== 4. BiLSTM + Attention ========================

class SelfAttention(nn.Module):
    """自注意力机制"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_dim)
        attn_scores = self.attention(lstm_output)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len, 1)
        context = (lstm_output * attn_weights).sum(dim=1)  # (batch, hidden_dim)
        return context, attn_weights


class BiLSTMAttentionClassifier(nn.Module):
    """
    BiLSTM + 自注意力分类器
    通过注意力机制自动学习对不同时间步的关注权重
    """
    def __init__(self, input_dim=BERT_HIDDEN_SIZE, hidden_dim=256,
                 num_layers=2, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = SelfAttention(hidden_dim * 2)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, input_dim) → (batch, 1, input_dim)
        x = x.unsqueeze(1)
        
        lstm_out, _ = self.lstm(x)  # (batch, 1, hidden_dim*2)
        context, attn_weights = self.attention(lstm_out)  # (batch, hidden_dim*2)
        
        return self.fc(context)


# ======================== 工厂函数 ========================

def get_classifier(name, input_dim=BERT_HIDDEN_SIZE, **kwargs):
    """
    分类器工厂函数
    
    Args:
        name: 分类器名称 (dnn/textcnn/bilstm/bilstm_attn)
        input_dim: 输入特征维度
        **kwargs: 其他超参数
    
    Returns:
        nn.Module 实例
    """
    classifiers = {
        "dnn": DNNClassifier,
        "textcnn": TextCNNClassifier,
        "bilstm": BiLSTMClassifier,
        "bilstm_attn": BiLSTMAttentionClassifier,
    }
    
    if name not in classifiers:
        raise ValueError(f"未知分类器: {name}. 可选: {list(classifiers.keys())}")
    
    return classifiers[name](input_dim=input_dim, **kwargs)


def count_parameters(model):
    """统计可训练参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ======================== 测试 ========================

if __name__ == "__main__":
    batch_size = 4
    input_dim = BERT_HIDDEN_SIZE
    x = torch.randn(batch_size, input_dim)
    
    for name in ["dnn", "textcnn", "bilstm", "bilstm_attn"]:
        model = get_classifier(name, input_dim=input_dim, dropout=0.3)
        total, trainable = count_parameters(model)
        output = model(x)
        print(f"\n{name}:")
        print(f"  总参数: {total:,} | 可训练: {trainable:,}")
        print(f"  输入: {x.shape} → 输出: {output.shape}")
