#!/usr/bin/env python3
"""
舌象CNN模型训练脚本（优化版：混合精度、验证集过滤、早停、类别权重）
骨干：ResNet50，简化数据增强，降低学习率
新增：生成训练结果文件（CSV、曲线、混淆矩阵、标签分布、batch图像）
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
import sys
import argparse
from tqdm import tqdm
import json
import csv
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.tongue_cnn import TongueCNN, MultiTaskLoss
from src.data_preprocessing.dataset_builder import TCMTongueDataset
from src.data_preprocessing.tongue_processor import TongueImageProcessor
from config.paths import *
from config.model_config import TONGUE_MODEL_CONFIG

def get_transforms(is_train=True):
    """获取数据增强管道（简化版）"""
    if is_train:
        return A.Compose([
            A.Resize(256, 256),
            A.RandomCrop(224, 224),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Rotate(limit=15, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer=None, scaler=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        targets = {
            'main_target': batch['label'].to(device),
            'coating_target': batch.get('coating_label', torch.zeros_like(batch['label'])).to(device),
            'crack_target': batch.get('crack_label', torch.zeros(len(batch['label']))).to(device)
        }
        optimizer.zero_grad()
        if scaler is not None:
            with autocast(device_type=device.type):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
        _, predicted = outputs['main'].max(1)
        total += targets['main_target'].size(0)
        correct += predicted.eq(targets['main_target']).sum().item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
        if writer and batch_idx % 10 == 0:
            writer.add_scalar('train/batch_loss', loss.item(), epoch * len(dataloader) + batch_idx)
            writer.add_scalar('train/batch_acc', 100.*correct/total, epoch * len(dataloader) + batch_idx)
    avg_loss = total_loss / len(dataloader)
    avg_acc = 100. * correct / total
    return avg_loss, avg_acc

def validate(model, dataloader, criterion, device, epoch, class_names, writer=None):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for batch in pbar:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            targets = {
                'main_target': labels,
                'coating_target': batch.get('coating_label', torch.zeros_like(labels)).to(device),
                'crack_target': batch.get('crack_label', torch.zeros(len(labels))).to(device)
            }
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            _, predicted = outputs['main'].max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    avg_loss = total_loss / len(dataloader)
    avg_acc = 100. * correct / total
    if writer:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/acc', avg_acc, epoch)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
        fig = plot_confusion_matrix(cm, class_names)
        writer.add_figure('val/confusion_matrix', fig, epoch)
    return avg_loss, avg_acc, all_labels, all_preds

def plot_confusion_matrix(cm, class_names, save_path=None):
    """绘制混淆矩阵（若提供save_path则保存文件，否则返回figure）"""
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        return None
    return fig

def plot_normalized_confusion_matrix(cm, class_names, save_path):
    """绘制归一化混淆矩阵"""
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Normalized Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_labels_distribution(labels, class_names, save_path):
    """绘制训练集类别分布直方图"""
    counter = Counter(labels)
    classes = sorted(counter.keys())
    counts = [counter[cls] for cls in classes]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(classes, counts, tick_label=[class_names[i] for i in classes])
    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title('Training Set Class Distribution')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def save_batch_images(dataloader, model, device, class_names, save_path, mode='train', max_images=16):
    """保存一个batch的图像，训练集只显示真实标签，验证集显示真实和预测标签"""
    model.eval()
    # 取第一个batch
    batch = next(iter(dataloader))
    images = batch['image'][:max_images].to(device)
    labels = batch['label'][:max_images]
    if mode == 'val':
        with torch.no_grad():
            outputs = model(images)
            _, preds = outputs['main'].max(1)
            preds = preds.cpu()
    # 反归一化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    images_np = images.cpu().numpy().transpose(0, 2, 3, 1)
    images_np = images_np * std + mean
    images_np = np.clip(images_np, 0, 1)
    # 计算网格大小
    n = len(images_np)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
    axes = axes.flatten() if rows*cols > 1 else [axes]
    for i in range(n):
        ax = axes[i]
        ax.imshow(images_np[i])
        if mode == 'train':
            title = f'True: {class_names[labels[i]]}'
        else:
            title = f'True: {class_names[labels[i]]}\nPred: {class_names[preds[i]]}'
        ax.set_title(title, fontsize=8)
        ax.axis('off')
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    model.train()  # 恢复训练模式

def plot_results(csv_path, save_path):
    """从CSV文件绘制损失和准确率曲线"""
    df = pd.read_csv(csv_path)
    epochs = df['epoch']
    fig, axes = plt.subplots(2, 1, figsize=(10, 12))
    # Loss
    axes[0].plot(epochs, df['train_loss'], label='Train Loss')
    axes[0].plot(epochs, df['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    # Accuracy
    axes[1].plot(epochs, df['train_acc'], label='Train Acc')
    axes[1].plot(epochs, df['val_acc'], label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'使用设备: {device}')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=output_dir / 'logs') if args.tensorboard else None

    processor = TongueImageProcessor(TONGUE_MODEL_CONFIG)
    num_classes = TONGUE_MODEL_CONFIG['num_classes']
    class_names = [processor.class_map.get(i, f"class_{i}") for i in range(num_classes)]
    print(f"类别名称: {class_names}")

    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)

    print("加载训练集...")
    train_dataset = TCMTongueDataset(
        split='train',
        transform=train_transform,
        processor=processor
    )
    train_labels = []
    for i in range(len(train_dataset)):
        train_labels.append(train_dataset[i]['label'].item())
    train_labels = np.array(train_labels)

    unique_classes = np.unique(train_labels)
    class_weights = compute_class_weight('balanced', classes=unique_classes, y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    full_class_weights = torch.ones(num_classes, dtype=torch.float).to(device)
    for cls, w in zip(unique_classes, class_weights):
        full_class_weights[cls] = w

    print(f"训练集出现类别: {unique_classes}")
    print(f"完整类别权重: {full_class_weights}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print("加载验证集...")
    val_dataset = TCMTongueDataset(
        split='val',
        transform=val_transform,
        processor=processor
    )
    val_labels = []
    for i in range(len(val_dataset)):
        val_labels.append(val_dataset[i]['label'].item())
    val_labels = np.array(val_labels)

    train_classes_set = set(unique_classes)
    filtered_indices = [i for i in range(len(val_dataset)) if val_labels[i] in train_classes_set]
    val_dataset = Subset(val_dataset, filtered_indices)
    print(f"过滤后验证集样本数: {len(val_dataset)} (原{len(val_labels)}，移除了{len(val_labels)-len(filtered_indices)}个样本)")

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")

    train_counter = Counter(train_labels)
    val_counter = Counter(val_labels[filtered_indices])
    print("\n训练集类别分布：")
    for cls in sorted(train_counter.keys()):
        print(f"  类别 {cls}: {train_counter[cls]} 样本")
    print("\n验证集类别分布：")
    for cls in sorted(val_counter.keys()):
        print(f"  类别 {cls}: {val_counter[cls]} 样本")
    print(f"\n训练集总样本: {len(train_labels)}")
    print(f"验证集总样本: {len(val_dataset)}")
    print(f"训练集出现类别数: {len(train_counter)}")
    print(f"验证集出现类别数: {len(val_counter)}")

    # 绘制训练集类别分布
    plot_labels_distribution(train_labels, class_names, output_dir / 'labels.jpg')

    print("创建模型...")
    model = TongueCNN(TONGUE_MODEL_CONFIG).to(device)

    criterion = MultiTaskLoss(class_weights=full_class_weights)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    if scaler:
        print("启用混合精度训练 (AMP)")

    # 初始化CSV文件
    csv_path = output_dir / 'results.csv'
    with open(csv_path, 'w', newline='') as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])

    print("开始训练...")
    best_val_acc = 0
    patience_counter = 0
    patience = 15

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer, scaler
        )
        val_loss, val_acc, val_labels_epoch, val_preds_epoch = validate(
            model, val_loader, criterion, device, epoch, class_names, writer
        )

        scheduler.step(val_loss)

        print(f'Epoch {epoch}: '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

        # 写入CSV
        with open(csv_path, 'a', newline='') as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([epoch, f'{train_loss:.6f}', f'{train_acc:.6f}', f'{val_loss:.6f}', f'{val_acc:.6f}'])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': TONGUE_MODEL_CONFIG
            }, output_dir / 'best_model.pth')
            print(f'保存最佳模型，验证准确率: {val_acc:.2f}%')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停触发，停止训练于 epoch {epoch}")
                break

        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc
            }, output_dir / f'checkpoint_epoch_{epoch}.pth')

    torch.save(model.state_dict(), output_dir / 'final_model.pth')

    config = {
        'args': vars(args),
        'model_config': TONGUE_MODEL_CONFIG,
        'best_val_acc': best_val_acc
    }
    with open(output_dir / 'training_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')

    # 训练结束后绘制结果曲线
    plot_results(csv_path, output_dir / 'results.png')

    # 加载最佳模型绘制混淆矩阵
    if (output_dir / 'best_model.pth').exists():
        checkpoint = torch.load(output_dir / 'best_model.pth', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        # 对整个验证集进行预测
        all_labels = []
        all_preds = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                outputs = model(images)
                _, preds = outputs['main'].max(1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

        plot_confusion_matrix(cm, class_names, save_path=output_dir / 'confusion_matrix.png')

        plot_normalized_confusion_matrix(cm, class_names, output_dir / 'confusion_matrix_normalized.png')

    # 保存训练batch图像
    save_batch_images(train_loader, model, device, class_names, output_dir / 'train_batch0.jpg', mode='train')

    # 保存验证batch图像（使用最佳模型）
    if (output_dir / 'best_model.pth').exists():
        save_batch_images(val_loader, model, device, class_names, output_dir / 'val_batch0_labels.jpg', mode='val')

    if writer:
        writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练舌象CNN模型（优化版）')
    parser.add_argument('--epochs', type=int, default=150, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--lr', type=float, default=5e-5, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-2, help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=8, help='数据加载线程数')
    parser.add_argument('--output_dir', type=str, default='models/tongue_cnn5', help='输出目录')
    parser.add_argument('--save_interval', type=int, default=5, help='保存间隔')
    parser.add_argument('--cpu', action='store_true', help='使用CPU')
    parser.add_argument('--tensorboard', action='store_true', help='使用TensorBoard')
    args = parser.parse_args()
    main(args)