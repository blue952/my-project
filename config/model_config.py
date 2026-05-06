# 舌象CNN配置
TONGUE_MODEL_CONFIG = {
    "input_size": (224, 224),
    "num_classes": 20,  # tcm-tongue的21个类别
    "backbone": "resnet50",
    # "backbone": "efficientnet", 
    "pretrained": True,
    "dropout_rate": 0.3,
}

# 人脸穴位网络配置
FACE_MODEL_CONFIG = {
    "num_landmarks": 9,  # 9个面部穴位关键点
    "input_channels": 3,  # RGB图像
    "use_depth": False,   # 是否使用深度信息
}

# 多模态融合配置
FUSION_CONFIG = {
    "tongue_feat_dim": 512,
    "face_feat_dim": 256,
    "text_feat_dim": 768,
    "hidden_dim": 512,
    "num_diagnosis_classes": 50,  # 中医证型数量
    "attention_heads": 8,
}

# RAG配置
RAG_CONFIG = {
    "embedding_model": "D:/models/BAAI/bge-m3",  # 本地路径
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k": 5,
    "similarity_threshold": 0.7,
}