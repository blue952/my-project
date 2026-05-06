#!/usr/bin/env python3
"""
系统测试脚本（修正版，仅测试舌象模型、处理器和RAG系统）
"""
import unittest
import torch
import numpy as np
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.tongue_cnn import TongueCNN, MultiTaskLoss
from src.data_preprocessing.tongue_processor import TongueImageProcessor
from src.data_preprocessing.dataset_builder import TCMTongueDataset
from config.model_config import TONGUE_MODEL_CONFIG, FUSION_CONFIG  # FUSION_CONFIG 仍保留以防其他地方引用，但不使用融合模型测试

# 可选：尝试导入 RAG 系统进行测试（如果可用）
try:
    from src.models.rag_system import TCMRAGSystem
    from config.paths import PROCESSED_DATA_DIR
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False

class TestTongueCNN(unittest.TestCase):
    """测试舌象CNN模型"""
    
    def setUp(self):
        self.config = TONGUE_MODEL_CONFIG
        self.model = TongueCNN(self.config)
        self.batch_size = 4
        self.input_size = (3, 224, 224)
    
    def test_model_creation(self):
        """测试模型创建"""
        self.assertIsNotNone(self.model)
        print(f"舌象CNN模型创建成功，参数量: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def test_forward_pass(self):
        """测试前向传播"""
        x = torch.randn(self.batch_size, *self.input_size)
        # 测试特征提取模式
        features = self.model(x, extract_features=True)
        self.assertEqual(features.shape, (self.batch_size, 512))
        
        # 测试完整输出模式
        outputs = self.model(x, extract_features=False)
        self.assertIn('main', outputs)
        self.assertIn('features', outputs)
        self.assertIn('coating', outputs)
        self.assertIn('crack', outputs)
        self.assertEqual(outputs['main'].shape, (self.batch_size, self.config['num_classes']))
    
    def test_multi_task_loss(self):
        """测试多任务损失函数"""
        criterion = MultiTaskLoss()
        batch_size = 4
        outputs = {
            'main': torch.randn(batch_size, self.config['num_classes']),
            'coating': torch.randn(batch_size, 5),
            'crack': torch.randn(batch_size, 2)  # 裂纹检测输出为2类
        }
        targets = {
            'main_target': torch.randint(0, self.config['num_classes'], (batch_size,)),
            'coating_target': torch.randint(0, 5, (batch_size,)),
            'crack_target': torch.randint(0, 2, (batch_size,))  # 整数标签
        }
        loss = criterion(outputs, targets)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertGreater(loss.item(), 0)

class TestTongueProcessor(unittest.TestCase):
    """测试舌象处理器"""
    
    def setUp(self):
        self.processor = TongueImageProcessor(TONGUE_MODEL_CONFIG)
        self.test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    def test_color_correction(self):
        """测试颜色矫正"""
        corrected = self.processor._color_correction(self.test_image)
        self.assertEqual(corrected.shape, self.test_image.shape)
    
    def test_segmentation(self):
        """测试舌体分割"""
        mask = self.processor.segment_tongue(self.test_image)
        self.assertEqual(mask.shape, self.test_image.shape[:2])
    
    def test_feature_extraction(self):
        """测试特征提取"""
        features = self.processor.extract_features(self.test_image)
        self.assertIsInstance(features, dict)
        self.assertIn('color_features', features)
        print(f"特征提取完成，提取到 {len(features)} 类特征")

class TestDataset(unittest.TestCase):
    """测试数据集加载"""
    
    def test_load_train(self):
        """测试加载训练集"""
        try:
            dataset = TCMTongueDataset(split='train')
            print(f"训练集样本数: {len(dataset)}")
            self.assertGreater(len(dataset), 0)
        except Exception as e:
            self.fail(f"训练集加载失败: {e}")
    
    def test_load_val(self):
        """测试加载验证集"""
        try:
            dataset = TCMTongueDataset(split='val')
            print(f"验证集样本数: {len(dataset)}")
            self.assertGreater(len(dataset), 0)
        except Exception as e:
            self.fail(f"验证集加载失败: {e}")
    
    def test_load_test(self):
        """测试加载测试集"""
        try:
            dataset = TCMTongueDataset(split='test')
            print(f"测试集样本数: {len(dataset)}")
            self.assertGreater(len(dataset), 0)
        except Exception as e:
            self.fail(f"测试集加载失败: {e}")

class TestRAGSystem(unittest.TestCase):
    """测试RAG系统（如果可用）"""
    
    @unittest.skipIf(not RAG_AVAILABLE, "RAG系统未导入或不可用")
    def test_rag_initialization(self):
        """测试RAG系统初始化"""
        try:
            vector_path = PROCESSED_DATA_DIR / "vector_db" / "tcm_rag_index.bin"
            metadata_path = vector_path.with_suffix('.json')
            if not vector_path.exists() or not metadata_path.exists():
                self.skipTest("RAG向量库文件不存在")
            rag = TCMRAGSystem(
                vector_path,
                metadata_path,
                ollama_model="qwen3:8b",          # 请根据实际修改
                embedding_model_name_or_path="D:/models/BAAI/bge-m3"  # 请根据实际修改
            )
            self.assertIsNotNone(rag)
            print("RAG系统初始化成功")
        except Exception as e:
            self.fail(f"RAG系统初始化失败: {e}")
    
    @unittest.skipIf(not RAG_AVAILABLE, "RAG系统未导入或不可用")
    def test_rag_query(self):
        """测试RAG查询（简单示例）"""
        try:
            vector_path = PROCESSED_DATA_DIR / "vector_db" / "tcm_rag_index.bin"
            metadata_path = vector_path.with_suffix('.json')
            if not vector_path.exists() or not metadata_path.exists():
                self.skipTest("RAG向量库文件不存在")
            rag = TCMRAGSystem(
                vector_path,
                metadata_path,
                ollama_model="qwen3:8b",
                embedding_model_name_or_path="D:/models/BAAI/bge-m3"
            )
            result = rag.query("气虚证有什么症状？")
            self.assertIn('answer', result)
            self.assertIsInstance(result['answer'], str)
            print("RAG查询测试通过")
        except Exception as e:
            self.fail(f"RAG查询失败: {e}")

def run_performance_test():
    """性能测试（仅舌象模型）"""
    print("=" * 60)
    print("性能测试")
    print("=" * 60)
    
    import time
    
    # 测试舌象模型推理速度
    print("\n1. 舌象模型推理速度测试")
    model = TongueCNN(TONGUE_MODEL_CONFIG).eval()
    test_batch = torch.randn(1, 3, 224, 224)
    
    if torch.cuda.is_available():
        model = model.cuda()
        test_batch = test_batch.cuda()
    
    # 预热
    for _ in range(10):
        _ = model(test_batch, extract_features=True)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()
    n_iterations = 100
    for _ in range(n_iterations):
        _ = model(test_batch, extract_features=True)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.time() - start_time
    
    fps = n_iterations / elapsed
    print(f"推理速度: {fps:.2f} FPS")
    print(f"单次推理时间: {1000 * elapsed / n_iterations:.2f} ms")
    
    # 内存使用测试
    print("\n2. 内存使用测试")
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**2
        memory_cached = torch.cuda.memory_reserved() / 1024**2
        print(f"GPU内存使用: {memory_allocated:.2f} MB (已分配) / {memory_cached:.2f} MB (缓存)")
    
    print("\n性能测试完成！")

def main():
    print("=" * 60)
    print("中医诊断系统测试套件（仅核心模块）")
    print("=" * 60)
    
    # 运行单元测试
    print("\n运行单元测试...")
    suite = unittest.TestLoader().loadTestsFromTestCase(TestTongueCNN)
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestTongueProcessor))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDataset))
    if RAG_AVAILABLE:
        suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestRAGSystem))
    else:
        print("注意：RAG系统未导入，跳过相关测试")
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 运行性能测试
    print("\n" + "=" * 60)
    run_performance_test()
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    
    return result.wasSuccessful()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)