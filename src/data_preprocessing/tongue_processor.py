import cv2
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2

class TongueImageProcessor:
    """舌象图像处理器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.class_map = self._load_class_map()
        
    def _load_class_map(self) -> Dict:
        """加载类别映射"""
        class_map = {
            0: "jiankangshe", 1: "botaishe", 2: "hongshe", 3: "zishe",
            4: "pangdashe", 5: "shoushe", 6: "hongdianshe", 7: "liewenshe",
            8: "chihenshe", 9: "baitaishe", 10: "huangtaishe",
            11: "heitaishe", 12: "huataishe", 13: "shenquao",
            14: "shenqutu", 15: "gandanao", 16: "gandantu",
            17: "piweiao", 18: "xinfeiao", 19: "xinfeitu"
        }
        return class_map
    
    def parse_txt_label(self, label_path: Path) -> List[Dict]:
        """解析TXT格式的标签文件"""
        labels = []
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    # YOLO格式: class x_center y_center width height (归一化)
                    x_center, y_center, width, height = map(float, parts[1:])
                    
                    labels.append({
                        "class_id": class_id,
                        "class_name": self.class_map.get(class_id, "unknown"),
                        "bbox": [x_center, y_center, width, height],
                        "bbox_format": "yolo_normalized"
                    })
        except Exception as e:
            print(f"解析标签文件失败 {label_path}: {e}")
        
        return labels
    
    def load_image(self, image_path: Path) -> np.ndarray:
        """加载图像并做基本预处理"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        # 转换BGR到RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 颜色矫正（可选）
        image = self._color_correction(image)
        
        return image
    
    def _color_correction(self, image: np.ndarray) -> np.ndarray:
        """颜色矫正"""
        # 直方图均衡化
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE对比度限制自适应直方图均衡化
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return image
    
    def segment_tongue(self, image: np.ndarray) -> np.ndarray:
        """舌体分割（简化版，实际可用U-Net等）"""
        # 转换为HSV空间
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # 舌体颜色范围（需要根据实际调整）
        lower_tongue = np.array([0, 30, 60])
        upper_tongue = np.array([20, 150, 255])
        
        # 创建掩码
        mask = cv2.inRange(hsv, lower_tongue, upper_tongue)
        
        # 形态学操作
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 找到最大轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        return mask
    
    def extract_features(self, image: np.ndarray, mask: np.ndarray = None) -> Dict:
        """提取舌象特征"""
        features = {}
        
        # 如果提供了掩码，只分析舌体区域
        if mask is not None:
            tongue_region = cv2.bitwise_and(image, image, mask=mask)
        else:
            tongue_region = image
        
        # 1. 颜色特征
        features['color_features'] = self._extract_color_features(tongue_region)
        
        # 2. 纹理特征
        features['texture_features'] = self._extract_texture_features(tongue_region)
        
        # 3. 形态特征
        if mask is not None:
            features['shape_features'] = self._extract_shape_features(mask)
        
        # 4. 舌苔特征
        features['coating_features'] = self._extract_coating_features(tongue_region, mask)
        
        return features
    
    def _extract_color_features(self, image: np.ndarray) -> Dict:
        """提取颜色特征"""
        # 转换为不同颜色空间
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # 计算各通道统计量
        features = {}
        for name, img in [('RGB', image), ('HSV', hsv), ('LAB', lab)]:
            for i, channel in enumerate(cv2.split(img)):
                features[f'{name}_ch{i}_mean'] = float(np.mean(channel))
                features[f'{name}_ch{i}_std'] = float(np.std(channel))
                features[f'{name}_ch{i}_skew'] = float(self._skewness(channel))
        
        return features
    
    def _extract_texture_features(self, image: np.ndarray) -> Dict:
        """提取纹理特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # GLCM特征
        features = {}
        
        # 计算灰度共生矩阵
        distances = [1]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        # 简化实现，实际可使用skimage.feature.greycomatrix
        return features
    
    def create_augmentations(self, is_training: bool = True) -> A.Compose:
        """创建数据增强管道"""
        if is_training:
            return A.Compose([
                A.Resize(256, 256),
                A.RandomCrop(224, 224),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.HueSaturationValue(p=0.2),
                A.Rotate(limit=15, p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(224, 224),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])