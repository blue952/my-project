# scripts/run_training.sh
#!/bin/bash
# 训练舌象模型
python src/training/train_tongue.py --epochs 50 --batch_size 32 --output_dir models/tongue_cnn
# 训练融合模型
python src/training/train_fusion.py --epochs 100 --batch_size 16 --output_dir models/fusion