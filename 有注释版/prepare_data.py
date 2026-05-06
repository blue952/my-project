# scripts/prepare_data.py

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data_preprocessing.dataset_builder import TCMTongueDataset
from src.data_preprocessing.tongue_processor import TongueImageProcessor
from src.data_preprocessing.text_processor import TCMTextProcessor
from config.paths import PROCESSED_DATA_DIR, QA_DATA_PATH, CLASSICS_DIR
from config.model_config import TONGUE_MODEL_CONFIG, RAG_CONFIG
import json

def prepare_all_data():
    print("=" * 60)
    print("开始准备中医多模态数据")
    print("=" * 60)

    # 1. 初始化处理器
    tongue_processor = TongueImageProcessor(TONGUE_MODEL_CONFIG)
    text_processor = TCMTextProcessor(RAG_CONFIG["embedding_model"])

    # 2. 构建舌象数据集（分别对 train/val/test）
    splits = ['train', 'val', 'test']
    tongue_datasets = {}
    for split in splits:
        print(f"\n处理 {split} 集...")
        dataset = TCMTongueDataset(split=split, processor=tongue_processor)
        tongue_datasets[split] = dataset
        print(f"{split} 样本数: {len(dataset)}") 

    # 3. 处理文本数据（问诊和经典）
    print("\n处理文本数据...")
    qa_data = text_processor.load_qa_data(QA_DATA_PATH)
    classics_data = text_processor.load_classics(CLASSICS_DIR)
    print(f"问诊数据: {len(qa_data)} 条")
    print(f"经典文本片段: {len(classics_data)} 个")

    # 构建 RAG 语料库
    documents = text_processor.build_rag_corpus(qa_data, classics_data)

    # 创建向量存储
    vector_db_dir = PROCESSED_DATA_DIR / "vector_db"
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    vector_store_path = vector_db_dir / "tcm_rag_index.bin"
    index, metadata = text_processor.create_vector_store(documents, vector_store_path)

    # 4. 保存舌象特征（可选）
    tongue_features_path = PROCESSED_DATA_DIR / "tongue_features.json"
    # 如果需要提取特征，可遍历 dataset 并保存
    # 这里仅作示例，保存各 split 的样本数
    summary = {
        'tongue_samples': {split: len(tongue_datasets[split]) for split in splits},
        'text_documents': len(documents)
    }
    with open(PROCESSED_DATA_DIR / "data_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("数据准备完成！")
    print(f"舌象总样本数: {sum(len(ds) for ds in tongue_datasets.values())}")
    print(f"文本总片段数: {len(documents)}")
    print(f"向量存储: {vector_store_path}")
    print("=" * 60)

if __name__ == "__main__":
    prepare_all_data()