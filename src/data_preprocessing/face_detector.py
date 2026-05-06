import cv2
import numpy as np
from mtcnn import MTCNN
from typing import Dict, List, Optional, Tuple
import mediapipe as mp

class FaceAcupointDetector:
    """人脸穴位检测器"""
    
    # 面部穴位定义（简化版，实际需要更精确）
    ACUPOINT_LANDMARKS = {
        'yintang': '印堂',      # 眉心
        'chengqi': '承泣',      # 眼下
        'sibai': '四白',        # 颧骨下
        'jiache': '颊车',       # 下颌角
        'dicang': '地仓',       # 口角旁
        'renzhong': '人中',     # 人中沟
        'chengjiang': '承浆',   # 下唇下
        'quanliao': '颧髎',     # 颧骨下缘
        'taiyang': '太阳'       # 太阳穴
    }
    
    def __init__(self, use_mediapipe: bool = True):
        self.use_mediapipe = use_mediapipe
        
        if use_mediapipe:
            # 使用MediaPipe进行人脸网格检测（更精确）
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
        else:
            # 使用MTCNN
            self.mtcnn_detector = MTCNN()
        
        # 穴位索引映射（根据MediaPipe的面部网格索引）
        self.acupoint_indices = {
            'yintang': 168,     # 眉心
            'chengqi': [33, 133],  # 眼下区域
            'sibai': [116, 117],
            'jiache': [172, 136],
            'dicang': [61, 291],
            'renzhong': 0,      # 简化
            'chengjiang': 152,
            'quanliao': [50, 280],
            'taiyang': [162, 389]
        }
    
    def detect_face(self, image: np.ndarray) -> Optional[Dict]:
        """检测人脸和关键点"""
        if self.use_mediapipe:
            return self._detect_with_mediapipe(image)
        else:
            return self._detect_with_mtcnn(image)
    
    def _detect_with_mediapipe(self, image: np.ndarray) -> Optional[Dict]:
        """使用MediaPipe检测"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return None
        
        face_landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]
        
        # 提取所有关键点坐标
        landmarks = []
        for lm in face_landmarks.landmark:
            x, y = int(lm.x * w), int(lm.y * h)
            landmarks.append((x, y))
        
        # 提取特定穴位点
        acupoints = {}
        for name, indices in self.acupoint_indices.items():
            if isinstance(indices, list):
                # 多个点的平均位置
                points = [landmarks[i] for i in indices if i < len(landmarks)]
                if points:
                    avg_x = int(np.mean([p[0] for p in points]))
                    avg_y = int(np.mean([p[1] for p in points]))
                    acupoints[name] = (avg_x, avg_y)
            else:
                if indices < len(landmarks):
                    acupoints[name] = landmarks[indices]
        
        # 计算面部区域特征
        features = self._extract_face_features(image, landmarks)
        
        return {
            'landmarks': landmarks,
            'acupoints': acupoints,
            'features': features,
            'bounding_box': self._get_face_bbox(landmarks)
        }
    
    def _detect_with_mtcnn(self, image: np.ndarray) -> Optional[Dict]:
        """使用MTCNN检测"""
        result = self.mtcnn_detector.detect_faces(image)
        
        if not result:
            return None
        
        # 取最大的人脸
        face_data = max(result, key=lambda x: x['box'][2] * x['box'][3])
        
        # 获取MTCNN的5个关键点
        keypoints = face_data['keypoints']
        
        # 映射到穴位点（简化映射）
        acupoints = {
            'yintang': self._interpolate_point(keypoints['left_eye'], keypoints['right_eye'], 0.5),
            'chengqi': keypoints['left_eye'],  # 简化
            'sibai': (keypoints['nose'][0], keypoints['nose'][1] - 20),
            'jiache': keypoints['mouth_left'],
            'dicang': keypoints['mouth_right'],
            'renzhong': keypoints['nose'],
            'chengjiang': (keypoints['mouth_left'][0] + keypoints['mouth_right'][0]) // 2,
            'taiyang': (keypoints['left_eye'][0] - 30, keypoints['left_eye'][1])
        }
        
        return {
            'landmarks': list(keypoints.values()),
            'acupoints': acupoints,
            'bounding_box': face_data['box']
        }
    
    def _extract_face_features(self, image: np.ndarray, landmarks: List) -> Dict:
        """提取面部特征"""
        features = {}
        
        # 1. 面色分析（使用Lab颜色空间）
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # 分析前额区域（假设前额区域索引）
        forehead_points = landmarks[10:30] if len(landmarks) > 30 else []
        if forehead_points:
            # 创建前额掩码
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            pts = np.array(forehead_points, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
            
            # 提取前额颜色特征
            forehead_l = l_channel[mask > 0]
            forehead_a = a_channel[mask > 0]
            forehead_b = b_channel[mask > 0]
            
            features['forehead_l_mean'] = float(np.mean(forehead_l))
            features['forehead_a_mean'] = float(np.mean(forehead_a))
            features['forehead_b_mean'] = float(np.mean(forehead_b))
        
        # 2. 光泽度分析（通过L通道的方差）
        features['skin_gloss'] = float(np.std(l_channel))
        
        # 3. 面部对称性（左右关键点距离比）
        if len(landmarks) > 100:  # MediaPipe提供足够多的点
            # 计算左右对称点
            left_points = landmarks[0:50]  # 简化
            right_points = landmarks[50:100]
            
            if len(left_points) == len(right_points):
                # 计算对称性得分
                symmetry_scores = []
                for lp, rp in zip(left_points, right_points):
                    # 水平对称
                    symmetry_scores.append(abs(lp[0] - (image.shape[1] - rp[0])))
                
                features['face_symmetry'] = float(np.mean(symmetry_scores))
        
        return features
    
    def _get_face_bbox(self, landmarks: List) -> List:
        """从关键点计算人脸边界框"""
        if not landmarks:
            return [0, 0, 0, 0]
        
        xs = [p[0] for p in landmarks]
        ys = [p[1] for p in landmarks]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # 添加一些边界
        margin = 20
        return [
            max(0, x_min - margin),
            max(0, y_min - margin),
            min(x_max + margin, 10000),  # 假设图像宽度
            min(y_max + margin, 10000)   # 假设图像高度
        ]
    
    def _interpolate_point(self, p1: Tuple, p2: Tuple, ratio: float) -> Tuple:
        """两点间插值"""
        x = int(p1[0] * (1 - ratio) + p2[0] * ratio)
        y = int(p1[1] * (1 - ratio) + p2[1] * ratio)
        return (x, y)