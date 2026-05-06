#!/usr/bin/env python3
"""
诊断引擎（支持舌象分析 + RAG咨询，可传入舌象信息）
"""
import torch
import numpy as np
from pathlib import Path
import sys
import json
from typing import Dict, List, Optional
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.tongue_cnn import TongueCNN
from src.models.rag_system import TCMRAGSystem
from src.data_preprocessing.tongue_processor import TongueImageProcessor
from config.paths import *
from config.model_config import TONGUE_MODEL_CONFIG

class TCMDiagnosisEngine:
    """中医诊断引擎（仅需舌象模型和RAG系统）"""

    def __init__(self, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {}
        self.processors = {}
        self.rag_system = None
        self.is_initialized = False
        print(f"诊断引擎初始化，使用设备: {self.device}")

    def initialize(self):
        """初始化所有组件"""
        try:
            # 1. 加载舌象模型
            print("加载舌象模型...")
            tongue_model = TongueCNN(TONGUE_MODEL_CONFIG).to(self.device)
            tongue_checkpoint = torch.load(TONGUE_MODEL_PATH, map_location=self.device)
            tongue_model.load_state_dict(tongue_checkpoint['model_state_dict'])
            tongue_model.eval()
            self.models['tongue'] = tongue_model

            # 2. 加载舌象处理器
            self.processors['tongue'] = TongueImageProcessor(TONGUE_MODEL_CONFIG)

            # 3. 加载RAG系统
            print("加载RAG系统...")
            vector_store_path = PROCESSED_DATA_DIR / "vector_db" / "tcm_rag_index.bin"
            metadata_path = PROCESSED_DATA_DIR / "vector_db" / "tcm_rag_index.json"
            if vector_store_path.exists() and metadata_path.exists():
                self.rag_system = TCMRAGSystem(
                    vector_store_path, 
                    metadata_path,
                    embedding_model_name_or_path="D:/models/BAAI/bge-m3"  # 使用本地路径
                )
                print("RAG系统加载成功")
            else:
                print("警告: RAG系统未找到，问答功能将不可用")

            self.is_initialized = True
            print("诊断引擎初始化完成")

        except Exception as e:
            print(f"初始化失败: {e}")
            raise

    def is_ready(self) -> bool:
        return self.is_initialized

    def analyze_tongue(self, image_path: Path) -> Dict:
        """分析舌象图像，返回识别结果"""
        return self._analyze_tongue(image_path)

    def _analyze_tongue(self, image_path: Path) -> Dict:
        """分析舌象（内部实现）"""
        try:
            processor = self.processors['tongue']
            image = processor.load_image(image_path)

            transform = processor.create_augmentations(is_training=False)
            transformed = transform(image=image)
            image_tensor = transformed['image'].unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.models['tongue'](image_tensor)

            main_probs = torch.softmax(outputs['main'], dim=-1)
            top_probs, top_indices = torch.topk(main_probs, k=3)

            diagnosis = {
                'primary': {
                    'class_idx': int(top_indices[0][0]),
                    'class_name': processor.class_map.get(int(top_indices[0][0]), 'unknown'),
                    'confidence': float(top_probs[0][0])
                },
                'secondary': [
                    {
                        'class_idx': int(idx),
                        'class_name': processor.class_map.get(int(idx), 'unknown'),
                        'confidence': float(prob)
                    }
                    for prob, idx in zip(top_probs[0][1:], top_indices[0][1:])
                ],
                'confidence': float(top_probs[0][0])
            }
            return diagnosis

        except Exception as e:
            print(f"舌象分析失败: {e}")
            return {'error': str(e), 'confidence': 0.0}

    def consult(self, question: str, tongue_info: Optional[Dict] = None) -> Dict:
        """
        使用RAG系统进行咨询
        Args:
            question: 用户问题
            tongue_info: 舌象分析结果（可选）
        Returns:
            包含答案和参考文档的字典
        """
        if not self.rag_system:
            return {'answer': 'RAG系统未启用', 'relevant_docs': [], 'diagnosis_info': {}}

        # 如果提供了舌象信息，将其作为上下文附加到问题前
        if tongue_info and 'primary' in tongue_info:
            tongue_context = f"患者舌象为：{tongue_info['primary']['class_name']}（置信度{tongue_info['confidence']:.2f}）。"
            enhanced_question = f"{tongue_context}\n用户问题：{question}"
        else:
            enhanced_question = question

        try:
            result = self.rag_system.query(enhanced_question)
            return result
        except Exception as e:
            print(f"RAG咨询失败: {e}")
            return {'answer': f'咨询出错: {str(e)}', 'relevant_docs': [], 'diagnosis_info': {}}