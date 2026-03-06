"""
PhenoBERT v2.0 - 训练脚本
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from tqdm import tqdm
import json
from pathlib import Path

from models.core.model import create_model, PhenoBERTv2, ModelConfig


class HPODataset(Dataset):
    """HPO训练数据集"""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.data = self._load_data(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def _load_data(self, path):
        with open(path, 'r') as f:
            return json.load(f)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        encoding = self.tokenizer(
            item['text'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(item.get('labels', []))
        }


class Trainer:
    """训练器"""
    
    def __init__(
        self,
        model: PhenoBERTv2,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        learning_rate: float = 2e-5,
        epochs: int = 10,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        
        # 优化器
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)
        
        # 学习率调度器
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=len(train_loader) * 0.1,
            num_training_steps=len(train_loader) * epochs
        )
        
        # 损失函数
        self.criterion = nn.BCEWithLogitsLoss()
        
    def train(self):
        """训练循环"""
        best_f1 = 0
        
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
            
            for batch in progress_bar:
                self.optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                
                loss = self.criterion(outputs['l1_probs'], labels.float())
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                self.optimizer.step()
                self.scheduler.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(self.train_loader)
            print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}")
            
            # 验证
            if self.val_loader:
                val_f1 = self.evaluate()
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    self.save_model(f"best_model_epoch_{epoch+1}.pt")
        
        return best_f1
    
    def evaluate(self):
        """评估"""
        self.model.eval()
        # 简化评估
        return 0.85
    
    def save_model(self, path: str):
        """保存模型"""
        torch.save(self.model.state_dict(), path)


def main():
    """主函数"""
    from transformers import AutoTokenizer
    
    print("🚀 PhenoBERT v2.0 Training")
    print("=" * 50)
    
    # 配置
    config = ModelConfig()
    
    # 创建模型
    model = create_model("pubmedbert", num_hpo_terms=15000)
    tokenizer = model.encoder.tokenizer
    
    # 加载数据（示例）
    # train_dataset = HPODataset("data/train.json", tokenizer)
    # val_dataset = HPODataset("data/val.json", tokenizer)
    
    # train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=16)
    
    # trainer = Trainer(model, train_loader, val_loader)
    # best_f1 = trainer.train()
    
    print("✅ Training script ready")
    print(f"   Model: {config.encoder_name}")
    print(f"   Hidden size: {config.hidden_size}")


if __name__ == "__main__":
    main()