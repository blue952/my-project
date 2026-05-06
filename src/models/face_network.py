# src/models/face_network.py

import cv2
import numpy as np
from src.data_preprocessing.face_detector import FaceAcupointDetector

class FaceFeatureExtractor:
    """面部特征提取器，基于 MediaPipe，用于多模态融合前的特征提取"""

    def __init__(self):
        self.detector = FaceAcupointDetector(use_mediapipe=True)

    def extract(self, image):
        """
        输入: image (np.ndarray), BGR 或 RGB 格式
        输出:
            feature_vector: 形状为 (256,) 的 numpy 数组
            result: 包含检测结果的字典（如关键点、特征等）
        """
        result = self.detector.detect_face(image)
        if result is None:
            return np.zeros(256), {'error': 'no face detected'}

        features = result.get('features', {})
        # 将特征字典转换为固定长度的向量
        vec = np.array(list(features.values())).flatten()
        if len(vec) > 256:
            vec = vec[:256]
        elif len(vec) < 256:
            vec = np.pad(vec, (0, 256 - len(vec)))

        return vec, result

    def __call__(self, image):
        """使实例可调用，方便与 torch 的 DataLoader 等配合"""
        return self.extract(image)