#!/usr/bin/env python3
"""
多模态融合模型训练脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import sys
import argparse
from tqdm import tqdm
import json
from src.models.tongue_cnn import TongueCNN
from src.models.face_network import FaceNetwork  # 如果 face_network.py 已创建
from src.models.multimodal_fusion import TCMKnowledgeEnhancedFusion

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.multimodal_fusion import MultimodalDiagnosisSystem
from src.data_preprocessing.dataset_builder import MultimodalTCMDataset
from config.paths import *
from config.model_config import *

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
    
    def __call__(self, val_loss):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss)
            self.counter = 0
    
    def save_checkpoint(self, val_loss):
        self.val_loss_min = val_loss

def train_multimodal(args):
    """训练多模态融合模型"""
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'使用设备: {device}')
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载预训练的单模态模型
    print("加载预训练模型...")
    
    # 舌象模型
    tongue_model = TongueCNN(TONGUE_MODEL_CONFIG)
    tongue_checkpoint = torch.load(TONGUE_MODEL_PATH, map_location=device)
    tongue_model.load_state_dict(tongue_checkpoint['model_state_dict'])
    tongue_model.to(device)
    tongue_model.eval()  # 固定权重
    
    # 人脸模型（示例）
    face_model = FaceNetwork(FACE_MODEL_CONFIG).to(device)
    
    # 文本模型（使用预训练的BERT）
    from transformers import AutoModel
    text_model = AutoModel.from_pretrained('bert-base-chinese').to(device)
    text_model.eval()  # 固定权重
    
    # 创建融合模型
    fusion_model = TCMKnowledgeEnhancedFusion(FUSION_CONFIG).to(device)
    
    # 创建完整系统
    system = MultimodalDiagnosisSystem(
        tongue_model, face_model, text_model, fusion_model
    ).to(device)
    
    # 只训练融合部分的参数
    trainable_params = []
    for name, param in system.named_parameters():
        if 'fusion' in name or 'classifier' in name:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False
    
    print(f"可训练参数数量: {sum(p.numel() for p in trainable_params)}")
    
    # 数据集
    print("加载多模态数据集...")
    dataset = MultimodalTCMDataset(
        data_dir=PROCESSED_DATA_DIR,
        split='train',
        max_samples=args.max_samples
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=multimodal_collate_fn
    )
    
    # 验证集
    val_dataset = MultimodalTCMDataset(
        data_dir=PROCESSED_DATA_DIR,
        split='val',
        max_samples=args.max_samples // 5
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=multimodal_collate_fn
    )
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    # 早停
    early_stopping = EarlyStopping(patience=args.patience)
    
    # 训练循环
    best_val_acc = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(args.epochs):
        # 训练阶段
        system.train()
        train_loss = 0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
        for batch in pbar:
            # 获取数据
            tongue_images = batch['tongue_image'].to(device)
            face_images = batch['face_image'].to(device)
            
            # 文本输入
            text_inputs = {
                'input_ids': batch['text_ids'].to(device),
                'attention_mask': batch['text_mask'].to(device)
            }
            
            labels = batch['label'].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = system(tongue_images, face_images, text_inputs)
            
            # 计算损失
            loss = criterion(outputs['diagnosis'], labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(dataloader)
        
        # 验证阶段
        system.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(val_dataloader, desc=f'Epoch {epoch} [Val]')
            for batch in pbar:
                tongue_images = batch['tongue_image'].to(device)
                face_images = batch['face_image'].to(device)
                text_inputs = {
                    'input_ids': batch['text_ids'].to(device),
                    'attention_mask': batch['text_mask'].to(device)
                }
                labels = batch['label'].to(device)
                
                outputs = system(tongue_images, face_images, text_inputs)
                loss = criterion(outputs['diagnosis'], labels)
                
                val_loss += loss.item()
                
                # 计算准确率
                _, predicted = outputs['diagnosis'].max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        avg_val_loss = val_loss / len(val_dataloader)
        val_acc = 100. * correct / total
        
        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        # 学习率调整
        scheduler.step(avg_val_loss)
        
        # 早停检查
        early_stopping(avg_val_loss)
        
        # 打印进度
        print(f'Epoch {epoch}: '
              f'Train Loss: {avg_train_loss:.4f} | '
              f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'fusion_state_dict': fusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': FUSION_CONFIG
            }, output_dir / 'best_fusion_model.pth')
            print(f'保存最佳融合模型，验证准确率: {val_acc:.2f}%')
        
        # 定期保存
        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'fusion_state_dict': fusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc
            }, output_dir / f'fusion_checkpoint_{epoch}.pth')
        
        # 检查早停
        if early_stopping.early_stop:
            print("早停触发")
            break
    
    # 保存最终模型和历史
    torch.save(fusion_model.state_dict(), output_dir / 'final_fusion_model.pth')
    
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')
    return history

def multimodal_collate_fn(batch):
    """多模态数据的collate函数"""
    # 这里需要根据实际的数据集结构实现
    collated = {
        'tongue_image': torch.stack([item['tongue_image'] for item in batch]),
        'face_image': torch.stack([item['face_image'] for item in batch]),
        'text_ids': torch.stack([item['text_ids'] for item in batch]),
        'text_mask': torch.stack([item['text_mask'] for item in batch]),
        'label': torch.tensor([item['label'] for item in batch])
    }
    return collated

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练多模态融合模型')
    
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default='models/fusion')
    parser.add_argument('--cpu', action='store_true')
    
    args = parser.parse_args()
    train_multimodal(args)