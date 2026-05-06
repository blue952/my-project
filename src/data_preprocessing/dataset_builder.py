# src/data_preprocessing/dataset_builder.py

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
from config.paths import get_tongue_split_paths
from src.data_preprocessing.tongue_processor import TongueImageProcessor

class TCMTongueDataset(Dataset):
    """舌象数据集，支持 train/val/test 划分"""
    def __init__(self, split: str = 'train', transform=None, processor=None):
        """
        split: 'train', 'val', 'test'
        transform: 图像预处理变换（可选）
        processor: TongueImageProcessor 实例，用于解析标签
        """
        self.split = split
        self.images_dir, self.labels_dir = get_tongue_split_paths(split)
        self.transform = transform
        self.processor = processor or TongueImageProcessor(config={})  # 配置可传入

        # 获取所有图像文件（支持 .jpg .png）
        self.image_paths = sorted(
            list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        )

        # 过滤出有对应标签文件的图像
        self.valid_pairs = []
        for img_path in self.image_paths:
            label_path = self.labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                self.valid_pairs.append((img_path, label_path))
            else:
                print(f"Warning: 标签文件不存在，跳过 {img_path.name}")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_path, label_path = self.valid_pairs[idx]

        # 加载图像
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 解析标签，获取类别ID（假设每张图只有一个目标，取第一个）
        labels = self.processor.parse_txt_label(label_path)
        if labels:
            class_id = labels[0]['class_id']
        else:
            class_id = -1  # 无效标签，后续可能需过滤

        # 应用变换
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']

        return {
            'image': image,
            'label': torch.tensor(class_id, dtype=torch.long),
            'image_path': str(img_path),
            'label_path': str(label_path)
        }

def create_splits(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """划分数据集（如果原数据未划分，可以用此函数，但你的数据已划分，可不使用）"""
    total = len(dataset)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    indices = list(range(total))
    np.random.shuffle(indices)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]

def save_tongue_features(dataset, save_path):
    """提取并保存舌象特征（示例）"""
    features = []
    for i in range(len(dataset)):
        item = dataset[i]
        features.append({
            'image_path': item['image_path'],
            'label': item['label'].item(),
        })
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(features, f, indent=2)

def save_dataset_splits(train_idx, val_idx, test_idx, save_path):
    """保存数据集划分索引"""
    splits = {
        'train': train_idx,
        'val': val_idx,
        'test': test_idx
    }
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(splits, f, indent=2)