import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import math

class DynamicAttentionFusion(nn.Module):
    """动态注意力融合模块"""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        
        # 模态特征维度
        self.tongue_dim = config["tongue_feat_dim"]
        self.face_dim = config["face_feat_dim"]
        self.text_dim = config["text_feat_dim"]
        
        # 投影到统一维度
        self.tongue_proj = nn.Linear(self.tongue_dim, config["hidden_dim"])
        self.face_proj = nn.Linear(self.face_dim, config["hidden_dim"])
        self.text_proj = nn.Linear(self.text_dim, config["hidden_dim"])
        
        # 多头注意力
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=config["hidden_dim"],
            num_heads=config["attention_heads"],
            batch_first=True
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(config["hidden_dim"])
        self.norm2 = nn.LayerNorm(config["hidden_dim"])
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(config["hidden_dim"], config["hidden_dim"] * 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config["hidden_dim"] * 4, config["hidden_dim"])
        )
        
        # 模态门控机制
        self.modal_gate = nn.Sequential(
            nn.Linear(config["hidden_dim"] * 3, config["hidden_dim"]),
            nn.Sigmoid()
        )
        
        # 最终分类器
        self.classifier = nn.Sequential(
            nn.Linear(config["hidden_dim"], 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, config["num_diagnosis_classes"])
        )
        
        # 注意力权重可视化
        self.attention_weights = None
    
    def forward(self, tongue_feat: torch.Tensor, 
                face_feat: torch.Tensor, 
                text_feat: torch.Tensor) -> Dict:
        """
        前向传播
        
        Args:
            tongue_feat: 舌象特征 [batch_size, tongue_dim]
            face_feat: 面诊特征 [batch_size, face_dim]
            text_feat: 问诊特征 [batch_size, text_dim]
            
        Returns:
            包含分类结果和融合特征的字典
        """
        batch_size = tongue_feat.size(0)
        
        # 1. 特征投影
        tongue_proj = self.tongue_proj(tongue_feat)  # [B, H]
        face_proj = self.face_proj(face_feat)        # [B, H]
        text_proj = self.text_proj(text_feat)        # [B, H]
        
        # 2. 模态门控（自适应权重）
        combined = torch.cat([tongue_proj, face_proj, text_proj], dim=-1)
        gate_weights = self.modal_gate(combined)  # [B, H]
        
        # 应用门控
        tongue_proj = tongue_proj * gate_weights
        face_proj = face_proj * gate_weights
        text_proj = text_proj * gate_weights
        
        # 3. 构建多模态序列
        multimodal_seq = torch.stack([tongue_proj, face_proj, text_proj], dim=1)  # [B, 3, H]
        
        # 4. 多头注意力融合
        attn_output, attn_weights = self.multihead_attn(
            multimodal_seq, multimodal_seq, multimodal_seq
        )
        self.attention_weights = attn_weights
        
        # 残差连接和归一化
        multimodal_seq = self.norm1(multimodal_seq + attn_output)
        
        # 5. 前馈网络
        ffn_output = self.ffn(multimodal_seq)
        multimodal_seq = self.norm2(multimodal_seq + ffn_output)
        
        # 6. 池化得到融合特征
        fused_feature = torch.mean(multimodal_seq, dim=1)  # [B, H]
        
        # 7. 分类
        logits = self.classifier(fused_feature)
        
        return {
            "logits": logits,
            "fused_feature": fused_feature,
            "attention_weights": attn_weights,
            "gate_weights": gate_weights,
            "modal_features": {
                "tongue": tongue_proj,
                "face": face_proj,
                "text": text_proj
            }
        }

class TCMKnowledgeEnhancedFusion(DynamicAttentionFusion):
    """中医知识增强的融合模型"""
    
    def __init__(self, config: Dict, knowledge_graph: Dict = None):
        super().__init__(config)
        
        self.knowledge_graph = knowledge_graph
        
        # 知识感知投影
        if knowledge_graph:
            # 症状-证型关系编码器
            self.symptom_encoder = nn.Embedding(
                num_embeddings=len(knowledge_graph.get("symptoms", [])),
                embedding_dim=64
            )
            
            # 证型编码器
            self.syndrome_encoder = nn.Embedding(
                num_embeddings=config["num_diagnosis_classes"],
                embedding_dim=64
            )
            
            # 知识融合层
            self.knowledge_fusion = nn.Sequential(
                nn.Linear(config["hidden_dim"] + 64, config["hidden_dim"]),
                nn.ReLU(),
                nn.LayerNorm(config["hidden_dim"])
            )
    
    def incorporate_knowledge(self, fused_feature: torch.Tensor, 
                             symptoms: List[List[int]]) -> torch.Tensor:
        """融合中医知识"""
        if not self.knowledge_graph:
            return fused_feature
        
        batch_size = fused_feature.size(0)
        
        # 症状嵌入
        symptom_embeddings = []
        for symptom_list in symptoms:
            # 平均症状嵌入
            if symptom_list:
                embeds = self.symptom_encoder(torch.tensor(symptom_list))
                symptom_emb = torch.mean(embeds, dim=0)
            else:
                symptom_emb = torch.zeros(64)
            symptom_embeddings.append(symptom_emb)
        
        symptom_tensor = torch.stack(symptom_embeddings).to(fused_feature.device)
        
        # 特征与知识融合
        combined = torch.cat([fused_feature, symptom_tensor], dim=-1)
        enhanced_feature = self.knowledge_fusion(combined)
        
        return enhanced_feature
    
    def forward(self, tongue_feat: torch.Tensor, 
                face_feat: torch.Tensor, 
                text_feat: torch.Tensor,
                symptoms: List[List[int]] = None) -> Dict:
        
        # 基础融合
        outputs = super().forward(tongue_feat, face_feat, text_feat)
        
        # 知识增强
        if symptoms is not None and self.knowledge_graph:
            enhanced_feature = self.incorporate_knowledge(
                outputs["fused_feature"], symptoms
            )
            
            # 重新分类
            outputs["logits"] = self.classifier(enhanced_feature)
            outputs["enhanced_feature"] = enhanced_feature
        
        return outputs

class MultimodalDiagnosisSystem(nn.Module):
    """完整的多模态诊断系统"""
    
    def __init__(self, tongue_model: nn.Module, face_model: nn.Module,
                 text_model: nn.Module, fusion_model: nn.Module):
        super().__init__()
        
        self.tongue_model = tongue_model
        self.face_model = face_model
        self.text_model = text_model
        self.fusion_model = fusion_model
        
        # 冻结部分模型（可选）
        self._freeze_models()
    
    def _freeze_models(self):
        """冻结预训练模型的部分层"""
        # 冻结舌象模型的部分层
        for param in self.tongue_model.features.parameters():
            param.requires_grad = False
        
        # 冻结文本模型
        for param in self.text_model.parameters():
            param.requires_grad = False
    
    def forward(self, tongue_images: torch.Tensor,
                face_images: torch.Tensor,
                text_inputs: Dict,
                symptoms: List[List[int]] = None) -> Dict:
        """
        完整的前向传播
        
        Args:
            tongue_images: 舌象图像 [B, 3, H, W]
            face_images: 面部图像 [B, 3, H, W]
            text_inputs: 文本输入字典
            symptoms: 症状列表
            
        Returns:
            包含所有中间结果和最终诊断的字典
        """
        # 1. 舌象特征提取
        tongue_outputs = self.tongue_model(tongue_images, extract_features=True)
        
        # 2. 面诊特征提取
        face_outputs = self.face_model(face_images)
        
        # 3. 问诊特征提取
        text_outputs = self.text_model(**text_inputs)
        text_features = text_outputs.last_hidden_state[:, 0, :]  # CLS token
        
        # 4. 多模态融合
        fusion_outputs = self.fusion_model(
            tongue_outputs, 
            face_outputs["features"], 
            text_features,
            symptoms
        )
        
        # 5. 生成诊断报告
        diagnosis_report = self._generate_report(fusion_outputs, tongue_outputs, face_outputs)
        
        return {
            "tongue_features": tongue_outputs,
            "face_features": face_outputs,
            "text_features": text_features,
            "fusion_outputs": fusion_outputs,
            "diagnosis": fusion_outputs["logits"],
            "report": diagnosis_report
        }
    
    def _generate_report(self, fusion_outputs: Dict, 
                        tongue_outputs: Dict,
                        face_outputs: Dict) -> Dict:
        """生成诊断报告"""
        
        # 获取预测证型
        diagnosis_probs = F.softmax(fusion_outputs["logits"], dim=-1)
        top_k_probs, top_k_indices = torch.topk(diagnosis_probs, k=3, dim=-1)
        
        # 各模态贡献度
        modal_contributions = {
            "tongue": torch.mean(fusion_outputs["gate_weights"][:, 0]).item(),
            "face": torch.mean(fusion_outputs["gate_weights"][:, 1]).item(),
            "text": torch.mean(fusion_outputs["gate_weights"][:, 2]).item()
        }
        
        # 关键特征
        key_features = {
            "tongue_color": self._extract_tongue_color(tongue_outputs),
            "face_complexion": self._extract_face_complexion(face_outputs),
            "main_symptoms": self._extract_main_symptoms(fusion_outputs)
        }
        
        report = {
            "diagnosis_ranking": [
                {"syndrome_idx": idx.item(), "confidence": prob.item()}
                for prob, idx in zip(top_k_probs[0], top_k_indices[0])
            ],
            "modal_contributions": modal_contributions,
            "key_features": key_features,
            "attention_pattern": fusion_outputs["attention_weights"].cpu().numpy(),
            "overall_confidence": top_k_probs[0][0].item()
        }
        
        return report
    
    def _extract_tongue_color(self, tongue_outputs: Dict) -> str:
        """提取舌色特征"""
        # 这里简化处理，实际应从模型输出中提取
        return "淡红舌"  # 示例
    
    def _extract_face_complexion(self, face_outputs: Dict) -> str:
        """提取面色特征"""
        return "面色红润"  # 示例
    
    def _extract_main_symptoms(self, fusion_outputs: Dict) -> List[str]:
        """提取主要症状"""
        return ["乏力", "食欲不振", "舌淡苔白"]  # 示例