import faiss
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.prompts import PromptTemplate
import json
from pathlib import Path

class TCMEmbeddings(Embeddings):
    """中医专用嵌入模型"""
    
    def __init__(self, model_name_or_path: str = "BAAI/bge-m3"):
        self.model = SentenceTransformer(model_name_or_path)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """嵌入文档"""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """嵌入查询"""
        embedding = self.model.encode([text], show_progress_bar=False)[0]
        return embedding.tolist()

class TCMRAGSystem:
    """中医RAG系统"""
    
    def __init__(self, vector_store_path: Path, metadata_path: Path,
            #  ollama_model: str = "qwen2.5:7b",
            ollama_model: str = "qwen3:8b",
             embedding_model_name_or_path: str = "BAAI/bge-m3"):
        """
        初始化RAG系统
        
        Args:
            vector_store_path: FAISS索引路径
            metadata_path: 元数据路径
            ollama_model: Ollama模型名称
        """
        # 加载向量存储
        self.index = faiss.read_index(str(vector_store_path))
        
        # 加载元数据
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        # 初始化嵌入模型
        self.embeddings = TCMEmbeddings(model_name_or_path=embedding_model_name_or_path)
        
        # 初始化Ollama
        self.llm = Ollama(
            model=ollama_model,
            temperature=0.3,
            # num_predict=500
        )
        
        # 中医专用提示模板
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""你是一位经验丰富的中医专家，请根据以下中医知识和病例资料回答患者的问题。
            
            相关中医知识：
            {context}
            
            患者问题：
            {question}
            
            请按照以下格式回答：
            1. 辨证分析：根据症状进行中医辨证
            2. 证型判断：给出具体证型
            3. 治疗建议：包括中药方剂、针灸穴位等
            4. 生活调理：饮食、作息建议
            
            注意：回答要专业、准确，符合中医理论。"""
        )
        
        # 创建检索链
        self.retriever = self._create_retriever()
        self.qa_chain = self._create_qa_chain()
    
    def _create_retriever(self):
        """创建检索器"""
        # 创建FAISS向量存储
        vector_store = FAISS(
            embedding_function=self.embeddings,
            index=self.index,
            docstore=None,  # 需要自定义docstore
            index_to_docstore_id={}
        )
        
        # 自定义相似度搜索
        def similarity_search(query: str, k: int = 5):
            query_embedding = self.embeddings.embed_query(query)
            query_embedding = np.array([query_embedding]).astype('float32')
            
            # 归一化（如果使用内积相似度）
            faiss.normalize_L2(query_embedding)
            
            # 搜索
            distances, indices = self.index.search(query_embedding, k)
            
            # 获取文档
            docs = []
            for idx, dist in zip(indices[0], distances[0]):
                if idx != -1 and idx < len(self.metadata):
                    doc_metadata = self.metadata[idx]
                    # 创建Document对象
                    doc = type('Document', (), {
                        'page_content': doc_metadata.get('content', ''),
                        'metadata': {k: v for k, v in doc_metadata.items() if k != 'content'}
                    })()
                    doc.metadata['similarity_score'] = float(dist)
                    docs.append(doc)
            
            return docs
        
        return similarity_search
    
    def _create_qa_chain(self):
        """创建问答链"""
        def answer_question(question: str) -> Dict:
            # 检索相关文档
            relevant_docs = self.retriever(question, k=5)
            
            # 构建上下文
            context = "\n\n".join([
                f"来源：{doc.metadata.get('source', '未知')}\n内容：{doc.page_content}"
                for doc in relevant_docs
            ])
            
            # 生成回答
            prompt = self.prompt_template.format(
                context=context,
                question=question
            )
            
            answer = self.llm(prompt)
            
            # 提取相关信息
            diagnosis_info = self._extract_diagnosis_info(answer, relevant_docs)
            
            return {
                "answer": answer,
                "relevant_docs": [
                    {
                        "content": doc.page_content[:200] + "...",
                        "source": doc.metadata.get("source", "unknown"),
                        "similarity": doc.metadata.get("similarity_score", 0)
                    }
                    for doc in relevant_docs
                ],
                "diagnosis_info": diagnosis_info
            }
        
        return answer_question
    
    def _extract_diagnosis_info(self, answer: str, docs: List) -> Dict:
        """从回答中提取诊断信息"""
        # 这里可以添加更复杂的提取逻辑
        diagnosis_info = {
            "syndrome": None,
            "prescription": None,
            "acupoints": None,
            "confidence": 0.8  # 示例
        }
        
        # 简单的关键词提取
        syndrome_keywords = ["气虚", "血虚", "阴虚", "阳虚", "痰湿", "湿热"]
        prescription_keywords = ["汤", "丸", "散", "饮"]
        acupoint_keywords = ["穴", "点", "位"]
        
        for keyword in syndrome_keywords:
            if keyword in answer:
                diagnosis_info["syndrome"] = keyword
                break
        
        return diagnosis_info
    
    def query(self, question: str) -> Dict:
        """查询RAG系统"""
        return self.qa_chain(question)
    
    def add_document(self, text: str, metadata: Dict):
        """添加新文档到知识库"""
        # 生成嵌入
        embedding = self.embeddings.embed_documents([text])[0]
        embedding_np = np.array([embedding]).astype('float32')
        
        # 添加到索引
        faiss.normalize_L2(embedding_np)
        self.index.add(embedding_np)
        
        # 添加元数据
        metadata['content'] = text
        self.metadata.append(metadata)
        
        print(f"已添加新文档: {metadata.get('source', '未知')}")
    
    def save(self, vector_store_path: Path, metadata_path: Path):
        """保存系统"""
        # 保存FAISS索引
        faiss.write_index(self.index, str(vector_store_path))
        
        # 保存元数据
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        
        print(f"系统已保存到: {vector_store_path}")

# 示例使用
def create_rag_system():
    """创建RAG系统示例"""
    vector_store_path = Path("data/processed/vector_db/tcm_rag_index.bin")
    metadata_path = Path("data/processed/vector_db/tcm_rag_index.json")
    
    if vector_store_path.exists() and metadata_path.exists():
        rag_system = TCMRAGSystem(vector_store_path, metadata_path)
        
        # 测试查询
        question = "我最近总是乏力，食欲不振，舌苔发白，这是什么证型？怎么调理？"
        result = rag_system.query(question)
        
        print("问题:", question)
        print("\n回答:")
        print(result["answer"])
        print("\n参考来源:")
        for i, doc in enumerate(result["relevant_docs"]):
            print(f"{i+1}. {doc['source']} (相似度: {doc['similarity']:.3f})")
            print(f"   内容: {doc['content']}")
        
        return rag_system
    else:
        print("向量存储不存在，请先运行数据准备脚本。")
        return None