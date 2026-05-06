# src/utils/visualization.py

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from pathlib import Path

def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', save_path=None):
    """绘制混淆矩阵"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_attention(attention_weights, title='Attention Weights', save_path=None):
    """绘制注意力权重热图"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(attention_weights, annot=True, fmt='.3f', cmap='viridis')
    plt.title(title)
    plt.xlabel('Key Positions')
    plt.ylabel('Query Positions')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def visualize_features(features, labels, method='tsne', save_path=None):
    """特征降维可视化（t-SNE 或 PCA）"""
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA

    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
    else:
        reducer = PCA(n_components=2)
    features_2d = reducer.fit_transform(features)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='tab20', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(f'{method.upper()} visualization of features')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()