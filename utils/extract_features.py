"""
BERT 特征提取器（冻结参数）
使用 Chinese-BERT-base 提取 [CLS] 向量和 Mean Pooling 向量
特征保存到磁盘，后续分类头直接加载，避免重复计算
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, FEATURES_DIR, BERT_MODEL_NAME, BERT_HIDDEN_SIZE,
    MAX_SEQ_LENGTH, BERT_BATCH_SIZE, DEVICE
)


# ======================== Dataset ========================

class NewsTitleDataset(Dataset):
    """新闻标题数据集"""
    def __init__(self, texts, labels, tokenizer, max_length=MAX_SEQ_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }


# ======================== 特征提取 ========================

def extract_features(df, split_name, tokenizer, model):
    """
    使用冻结的 BERT 提取特征
    
    返回:
        cls_features: [CLS] 向量 (N, 768)
        mean_features: Mean Pooling 向量 (N, 768)
        labels: 标签数组 (N,)
    """
    dataset = NewsTitleDataset(
        texts=df["title"].tolist(),
        labels=df["label_id"].tolist(),
        tokenizer=tokenizer
    )
    dataloader = DataLoader(
        dataset, batch_size=BERT_BATCH_SIZE, 
        shuffle=False, num_workers=2, pin_memory=True
    )
    
    all_cls = []
    all_mean = []
    all_labels = []
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Extracting [{split_name}]"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)
            labels = batch["label"]
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            
            # last_hidden_state: (batch, seq_len, hidden_size)
            last_hidden = outputs.last_hidden_state
            
            # [CLS] 向量：取第一个 token
            cls_vec = last_hidden[:, 0, :].cpu().numpy()
            
            # Mean Pooling：对非 padding token 取均值
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_hidden = (last_hidden * mask_expanded).sum(dim=1)
            mean_vec = (sum_hidden / mask_expanded.sum(dim=1)).cpu().numpy()
            
            all_cls.append(cls_vec)
            all_mean.append(mean_vec)
            all_labels.append(labels.numpy())
    
    cls_features = np.concatenate(all_cls, axis=0)
    mean_features = np.concatenate(all_mean, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    
    return cls_features, mean_features, labels_array


def main():
    print("=" * 60)
    print("BERT 特征提取（冻结参数模式）")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/4] 加载数据集...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # 加载 BERT（冻结）
    print(f"\n[2/4] 加载 {BERT_MODEL_NAME}...")
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = BertModel.from_pretrained(BERT_MODEL_NAME)
    
    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False
    
    model = model.to(DEVICE)
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  冻结参数: {frozen_params:,}")
    print(f"  设备: {DEVICE}")
    
    # 提取特征
    print("\n[3/4] 提取特征...")
    start_time = time.time()
    
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }
    
    for name, df in splits.items():
        cls_feat, mean_feat, labels = extract_features(df, name, tokenizer, model)
        
        # 保存特征
        np.save(os.path.join(FEATURES_DIR, f"{name}_cls.npy"), cls_feat)
        np.save(os.path.join(FEATURES_DIR, f"{name}_mean_pool.npy"), mean_feat)
        np.save(os.path.join(FEATURES_DIR, f"{name}_labels.npy"), labels)
        
        print(f"  {name}: CLS {cls_feat.shape}, MeanPool {mean_feat.shape}, Labels {labels.shape}")
    
    elapsed = time.time() - start_time
    print(f"\n[4/4] 特征提取完成！耗时: {elapsed:.1f}s")
    print(f"  特征保存目录: {FEATURES_DIR}")
    
    # 保存元信息
    meta = {
        "model_name": BERT_MODEL_NAME,
        "hidden_size": BERT_HIDDEN_SIZE,
        "max_seq_length": MAX_SEQ_LENGTH,
        "feature_types": ["cls", "mean_pool"],
        "num_classes": 14,
        "splits": {name: len(df) for name, df in splits.items()}
    }
    import json
    with open(os.path.join(FEATURES_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  元信息: {os.path.join(FEATURES_DIR, 'meta.json')}")


if __name__ == "__main__":
    main()
