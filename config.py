"""
全局配置文件
基于深度学习的新闻文本分类 - 基于冻结 Chinese-BERT-base
"""
import os
import torch

# ======================== 路径配置 ========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FEATURES_DIR = os.path.join(DATA_DIR, "features")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "checkpoints")

# 创建目录
for d in [DATA_DIR, FEATURES_DIR, RESULTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ======================== 数据配置 ========================
# THUCNews 14 类标签
LABELS = [
    "财经", "时政", "社会", "国际", "健康", "娱乐", "汽车",
    "科技", "教育", "军事", "旅游", "文化", "体育", "股票"
]
NUM_CLASSES = len(LABELS)
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

# 数据集划分比例
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# 每个类别的最大样本数（控制总量，适配 Colab 显存）
MAX_SAMPLES_PER_CLASS = 5000

# ======================== BERT 配置 ========================
BERT_MODEL_NAME = "bert-base-chinese"
BERT_HIDDEN_SIZE = 768
MAX_SEQ_LENGTH = 64  # 标题文本较短，64 足够
BERT_BATCH_SIZE = 256  # 特征提取时的 batch size（冻结模型，显存占用小）

# ======================== 训练配置 ========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 分类器通用超参数
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 64
DEFAULT_DROPOUT = 0.3
DEFAULT_PATIENCE = 5  # 早停耐心值

# ======================== 实验配置 ========================
CLASSIFIERS = ["dnn", "textcnn", "bilstm", "bilstm_attn"]
FEATURE_TYPES = ["cls", "mean_pool"]  # [CLS] 向量 vs 均值池化

# 超参数搜索空间（用于对比实验）
HPARAM_GRID = {
    "lr": [1e-3, 5e-4, 1e-4],
    "dropout": [0.1, 0.3, 0.5],
    "batch_size": [32, 64, 128],
    "epochs": [10, 20, 30],
}
