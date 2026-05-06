#!/usr/bin/env python3
"""
系统评估脚本（修正版，仅评估舌象模型和RAG系统，舌象准确率目标70%）
"""
import torch
import numpy as np
import json
from pathlib import Path
import sys
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from datetime import datetime
from torch.utils.data import DataLoader

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.tongue_cnn import TongueCNN
from src.models.rag_system import TCMRAGSystem
from src.data_preprocessing.dataset_builder import TCMTongueDataset
from src.data_preprocessing.tongue_processor import TongueImageProcessor
from config.paths import *
from config.model_config import TONGUE_MODEL_CONFIG

def load_test_dataset(transform=None):
    """加载测试数据集"""
    processor = TongueImageProcessor(TONGUE_MODEL_CONFIG)
    if transform is None:
        # 使用与验证集相同的变换（无增强）
        from src.training.train_tongue import get_transforms
        transform = get_transforms(is_train=False)
    dataset = TCMTongueDataset(
        split='test',
        transform=transform,
        processor=processor
    )
    return dataset

def evaluate_tongue_model(model_path: Path, test_loader):
    """评估舌象模型"""
    print("评估舌象模型...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TongueCNN(TONGUE_MODEL_CONFIG).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="测试中"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, extract_features=False)
            probs = torch.softmax(outputs['main'], dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted'
    )
    
    print(f"舌象模型评估结果:")
    print(f"  准确率: {accuracy:.4f}")
    print(f"  精确率: {precision:.4f}")
    print(f"  召回率: {recall:.4f}")
    print(f"  F1分数: {f1:.4f}")
    
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, title="舌象分类混淆矩阵")
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist()
    }

def evaluate_rag_system(vector_store_path: Path, metadata_path: Path, test_questions: list):
    """评估RAG系统"""
    print("\n评估RAG系统...")
    
    # 根据实际配置修改以下参数
    rag_system = TCMRAGSystem(
        vector_store_path,
        metadata_path,
        ollama_model="qwen3:8b",  # 请根据实际使用的模型修改
        embedding_model_name_or_path="D:/models/BAAI/bge-m3"  # 请根据实际路径修改
    )
    
    results = []
    for question in test_questions[:10]:
        result = rag_system.query(question)
        results.append({
            'question': question,
            'answer_length': len(result.get('answer', '')),
            'documents_retrieved': len(result.get('relevant_docs', [])),
            'has_diagnosis_info': bool(result.get('diagnosis_info', {}))
        })
    
    avg_answer_len = np.mean([r['answer_length'] for r in results])
    avg_docs_retrieved = np.mean([r['documents_retrieved'] for r in results])
    success_rate = np.mean([1 if r['has_diagnosis_info'] else 0 for r in results])
    
    print(f"RAG系统评估结果:")
    print(f"  平均回答长度: {avg_answer_len:.1f} 字符")
    print(f"  平均检索文档数: {avg_docs_retrieved:.1f}")
    print(f"  诊断信息提取成功率: {success_rate:.1%}")
    
    return {
        'avg_answer_length': float(avg_answer_len),
        'avg_documents_retrieved': float(avg_docs_retrieved),
        'diagnosis_extraction_success_rate': float(success_rate),
        'sample_results': results[:3]
    }

def plot_confusion_matrix(cm, title="Confusion Matrix"):
    """绘制混淆矩阵"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    output_path = PROCESSED_DATA_DIR / "evaluation" / f"{title.replace(' ', '_')}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"混淆矩阵已保存到: {output_path}")

def plot_metrics_comparison(metrics_dict: dict):
    """绘制指标对比图（仅用于已有模块）"""
    if not metrics_dict:
        return
    models = list(metrics_dict.keys())
    accuracies = [metrics_dict[m].get('accuracy', 0) if 'accuracy' in metrics_dict[m] else 0 for m in models]
    f1_scores = [metrics_dict[m].get('f1', 0) if 'f1' in metrics_dict[m] else 0 for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, accuracies, width, label='准确率')
    rects2 = ax.bar(x + width/2, f1_scores, width, label='F1分数')
    
    ax.set_xlabel('模块')
    ax.set_ylabel('分数')
    ax.set_title('各模块性能对比')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1])
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(rect.get_x() + rect.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom')
    
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    output_path = PROCESSED_DATA_DIR / "evaluation" / "module_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"模块对比图已保存到: {output_path}")

def generate_evaluation_report(metrics: dict, output_dir: Path):
    """生成评估报告"""
    report_lines = [
        "=" * 60,
        "中医诊断系统评估报告",
        "=" * 60,
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ""
    ]
    
    # 系统要求对照（仅针对已实现模块）
    requirements = {
        '舌象识别准确率': 0.70,        # 根据您的要求下调为70%
        'RAG检索召回率': 0.82,         # 保留原要求，但注意这里用的是诊断信息提取成功率近似
    }
    
    report_lines.append("【系统要求与实际性能对比】")
    report_lines.append("指标               要求值    实际值    是否达标")
    report_lines.append("-" * 50)
    
    tongue_acc = metrics.get('tongue_cnn', {}).get('accuracy', 0)
    tongue_meet = tongue_acc >= requirements['舌象识别准确率']
    report_lines.append(f"舌象识别准确率     {requirements['舌象识别准确率']:.2f}      {tongue_acc:.3f}      {'✓' if tongue_meet else '✗'}")
    
    # RAG系统指标（用诊断信息提取成功率近似召回率）
    rag_success = metrics.get('rag_system', {}).get('diagnosis_extraction_success_rate', 0)
    rag_meet = rag_success >= requirements['RAG检索召回率']
    report_lines.append(f"RAG信息提取成功率  {requirements['RAG检索召回率']:.2f}      {rag_success:.3f}      {'✓' if rag_meet else '✗'}")
    
    # 各模块详细性能
    report_lines.append("\n【各模块详细性能】")
    for module_name, module_metrics in metrics.items():
        report_lines.append(f"\n{module_name.upper()}:")
        for metric_name, value in module_metrics.items():
            if metric_name not in ['confusion_matrix', 'sample_results']:
                report_lines.append(f"  {metric_name}: {value:.4f}")
    
    # 总体评估
    report_lines.append("\n【总体评估】")
    total_reqs = 2  # 舌象和RAG
    met_reqs = sum([tongue_meet, rag_meet])
    compliance_rate = met_reqs / total_reqs
    
    report_lines.append(f"系统要求符合率: {compliance_rate:.1%} ({met_reqs}/{total_reqs})")
    if compliance_rate >= 0.8:
        report_lines.append("评估结果: ✅ 系统性能符合预期")
    elif compliance_rate >= 0.6:
        report_lines.append("评估结果: ⚠️ 系统性能基本符合，部分指标需改进")
    else:
        report_lines.append("评估结果: ❌ 系统性能未达到预期，需要优化")
    
    # 改进建议
    report_lines.append("\n【改进建议】")
    if not tongue_meet:
        report_lines.append("1. 舌象识别准确率未达标，建议:")
        report_lines.append("   - 增加训练数据量")
        report_lines.append("   - 使用数据增强技术")
        report_lines.append("   - 尝试不同的网络架构")
    if not rag_meet:
        report_lines.append("2. RAG系统信息提取成功率未达标，建议:")
        report_lines.append("   - 优化检索策略（调整分块大小、重叠等）")
        report_lines.append("   - 检查嵌入模型或替换更好的模型")
        report_lines.append("   - 丰富知识库内容")
    report_lines.append("3. 通用改进建议:")
    report_lines.append("   - 收集更多标注数据")
    report_lines.append("   - 进行模型集成")
    report_lines.append("   - 优化特征提取算法")
    
    # 保存报告
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    
    print(f"评估报告已生成: {report_path}")
    print("\n评估报告摘要:")
    print(f"舌象识别准确率: {tongue_acc:.3f} ({'达标' if tongue_meet else '未达标'})")
    print(f"RAG信息提取成功率: {rag_success:.3f} ({'达标' if rag_meet else '未达标'})")
    print(f"总体符合率: {compliance_rate:.1%}")

def main():
    print("=" * 60)
    print("中医诊断系统综合评估（仅舌象模型和RAG系统）")
    print("=" * 60)
    
    eval_dir = PROCESSED_DATA_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    all_metrics = {}
    
    # 1. 舌象模型评估
    tongue_model_path = TONGUE_MODEL_PATH
    if tongue_model_path.exists():
        test_dataset = load_test_dataset()
        test_loader = DataLoader(
            test_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=4
        )
        tongue_metrics = evaluate_tongue_model(tongue_model_path, test_loader)
        all_metrics['tongue_cnn'] = tongue_metrics
    else:
        print(f"舌象模型文件不存在: {tongue_model_path}")
    
    # 2. RAG系统评估
    vector_store_path = PROCESSED_DATA_DIR / "vector_db" / "tcm_rag_index.bin"
    metadata_path = vector_store_path.with_suffix('.json')
    test_questions = [
        "气虚证有什么症状？",
        "舌淡苔白是什么证型？",
        "推荐一个治疗失眠的方剂",
        "足三里穴有什么作用？"
    ]
    if vector_store_path.exists() and metadata_path.exists():
        rag_metrics = evaluate_rag_system(vector_store_path, metadata_path, test_questions)
        all_metrics['rag_system'] = rag_metrics
    else:
        print("RAG系统向量库或元数据文件不存在，跳过评估")
    
    # 3. 保存评估结果
    metrics_path = eval_dir / "evaluation_metrics.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\n评估结果已保存到: {metrics_path}")
    
    # 4. 生成可视化（如果有多于一个模块）
    if len(all_metrics) >= 2:
        plot_metrics_comparison(all_metrics)
    
    # 5. 生成评估报告
    generate_evaluation_report(all_metrics, eval_dir)
    
    print("\n" + "=" * 60)
    print("评估完成！")
    return all_metrics

if __name__ == "__main__":
    main()