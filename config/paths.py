import os
from pathlib import Path

# 项目根目录：config 目录的父目录的父目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 数据路径
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 舌象数据
TONGUE_DATA_DIR = RAW_DATA_DIR / "tcm_tongue"

# 根据 split 返回对应的 images 和 labels 目录
def get_tongue_split_paths(split: str = "train"):
    """
    split: 'train', 'val', 或 'test'
    """
    split_dir = TONGUE_DATA_DIR / split
    return split_dir / "images", split_dir / "labels"

# 问诊数据
QA_DATA_PATH = RAW_DATA_DIR / "qa" / "tcm_qa.json"
CLASSICS_DIR = RAW_DATA_DIR / "classics"

# 模型保存路径
MODELS_DIR = PROJECT_ROOT / "models"
# TONGUE_MODEL_PATH = MODELS_DIR / "tongue_cnn.pth"
TONGUE_MODEL_PATH = MODELS_DIR / "tongue_cnn5" / "best_model.pth"
FACE_MODEL_PATH = MODELS_DIR / "face_network.pth"
FUSION_MODEL_PATH = MODELS_DIR / "multimodal_fusion.pth"

# 向量数据库路径
VECTOR_DB_PATH = PROCESSED_DATA_DIR / "vector_db" / "faiss_index.bin"