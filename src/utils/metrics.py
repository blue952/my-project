# src/utils/metrics.py

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def compute_classification_metrics(y_true, y_pred, average='weighted'):
    """计算分类指标"""
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }

def compute_retrieval_metrics(relevant_docs, retrieved_docs, k=5):
    """计算检索召回率（用于RAG评估）"""
    if not relevant_docs:
        return {'recall@k': 0.0}
    relevant_set = set(relevant_docs)
    retrieved_set = set(retrieved_docs[:k])
    recall = len(relevant_set & retrieved_set) / len(relevant_set) if relevant_set else 0
    return {f'recall@{k}': recall}