import json
import re
from pathlib import Path
from typing import List, Dict, Any
import jieba
import jieba.posseg as pseg
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

class TCMTextProcessor:
    """中医文本处理器（支持GPU加速）"""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda"):
        """
        Args:
            model_name: 模型名称或本地路径
            device: 运行设备，如 'cuda', 'cpu'。若为 None 则自动检测。
        """
        self.model_name = model_name
        self.device = device
        self.embedding_model = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""]
        )

        # 初始化jieba分词
        jieba.initialize()

        # 中医专业词典（可扩展）
        self.tcm_terms = self._load_tcm_terms()

    def _load_tcm_terms(self) -> List[str]:
        """加载中医术语"""
        terms = [
            "气虚", "血虚", "阴虚", "阳虚", "痰湿", "湿热",
            "血瘀", "气滞", "风寒", "风热", "肝火", "心火",
            "脾虚", "肾虚", "肺热", "胃寒", "经络", "穴位",
            "望闻问切", "四诊合参", "辨证论治", "阴阳五行",
            "舌象", "脉象", "面色", "问诊", "切诊"
        ]
        # 添加自定义词典
        for term in terms:
            jieba.add_word(term)

        return terms

    # def load_qa_data(self, file_path: Path) -> List[Dict]:
    #     """加载问诊QA数据"""
    #     print(f"加载问诊数据: {file_path}")
    #     with open(file_path, 'r', encoding='utf-8') as f:
    #         data = json.load(f)

    #     processed_data = []
    #     for item in data:
    #         processed_item = {
    #             "instruction": item.get("instruction", ""),
    #             "symptoms": self._extract_symptoms(item.get("input", "")),
    #             "diagnosis": item.get("output", ""),
    #             "keywords": self._extract_keywords(item.get("input", "") + " " + item.get("output", "")),
    #             "raw_text": f"{item.get('input', '')} {item.get('output', '')}"
    #         }
    #         processed_data.append(processed_item)

    #     print(f"问诊数据加载完成，共 {len(processed_data)} 条")
    #     return processed_data
    
    def load_qa_data(self, file_path: Path) -> List[Dict]:
        print(f"加载问诊数据: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"JSON 解析完成，共 {len(data)} 条记录")

        processed_data = []
        for idx, item in enumerate(data):
            if idx % 10000 == 0:  # 每100条打印一次进度
                print(f"处理第 {idx}/{len(data)} 条...")
            processed_item = {
                "instruction": item.get("instruction", ""),
                "symptoms": self._extract_symptoms(item.get("input", "")),
                "diagnosis": item.get("output", ""),
                "keywords": self._extract_keywords(item.get("input", "") + " " + item.get("output", "")),
                "raw_text": f"{item.get('input', '')} {item.get('output', '')}"
            }
            processed_data.append(processed_item)

        print(f"问诊数据加载完成，共 {len(processed_data)} 条")
        return processed_data

    def load_classics(self, directory: Path) -> List[Dict]:
        """加载中医经典文本"""
        print(f"加载中医经典文本，目录: {directory}")
        classics_data = []

        for file_path in directory.glob("*.txt"):
            print(f"正在处理: {file_path.name}")
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 清理文本
            content = self._clean_text(content)

            # 分块
            chunks = self.text_splitter.split_text(content)
            print(f"  - 分块数量: {len(chunks)}")

            for i, chunk in enumerate(chunks):
                classics_data.append({
                    "source": file_path.stem,
                    "chunk_id": i,
                    "content": chunk,
                    "keywords": self._extract_keywords(chunk),
                    "type": "classic"
                })

        print(f"经典文本加载完成，总片段数: {len(classics_data)}")
        return classics_data

    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 去除特殊字符
        text = re.sub(r'[^\u4e00-\u9fff\w\s，。；！？：、]', '', text)
        # 合并多个空格
        text = re.sub(r'\s+', ' ', text)
        # 合并多个标点
        text = re.sub(r'([，。；！？：、])\1+', r'\1', text)
        return text.strip()

    def _extract_symptoms(self, text: str) -> List[str]:
        """提取症状"""
        symptoms = []
        patterns = [
            r'症状[：:]\s*(.*?)(?=(诊断|药方|$))',
            r'主要症状[：:]\s*(.*?)(?=(诊断|$))',
            r'临床表现[：:]\s*(.*?)(?=(诊断|$))'
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                symptoms.extend(self._split_symptoms(match))
        return list(set(symptoms))

    def _split_symptoms(self, symptom_text: str) -> List[str]:
        """分割症状文本"""
        delimiters = ['，', '、', ',', ';', '；', '以及', '伴有', '兼见']
        pattern = '|'.join(map(re.escape, delimiters))
        symptoms = re.split(pattern, symptom_text)
        cleaned = [s.strip() for s in symptoms if s.strip() and len(s.strip()) > 1]
        return cleaned

    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        words = pseg.cut(text)
        keywords = []
        for word, flag in words:
            if flag.startswith('n') or flag.startswith('v') or flag.startswith('a'):
                if len(word) > 1:
                    keywords.append(word)
            elif word in self.tcm_terms:
                keywords.append(word)
        return list(set(keywords))

    def build_rag_corpus(self, qa_data: List[Dict], classics_data: List[Dict]) -> List[Document]:
        """构建RAG语料库"""
        print("开始构建RAG语料库...")
        documents = []

        # 添加QA数据
        for item in qa_data:
            doc = Document(
                page_content=item["raw_text"],
                metadata={
                    "type": "qa",
                    "symptoms": item["symptoms"],
                    "keywords": item["keywords"],
                    "source": "tcm_qa"
                }
            )
            documents.append(doc)

        # 添加经典数据
        for item in classics_data:
            doc = Document(
                page_content=item["content"],
                metadata={
                    "type": "classic",
                    "keywords": item["keywords"],
                    "source": item["source"],
                    "chunk_id": item["chunk_id"]
                }
            )
            documents.append(doc)

        print(f"语料库构建完成，总文档数: {len(documents)}")
        return documents

    def create_vector_store(self, documents: List[Document], save_path: Path):
        """创建向量存储（GPU加速版）"""
        if not self.embedding_model:
            print(f"正在加载嵌入模型: {self.model_name}")

            # 自动选择设备
            if self.device is None:
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
                print(f"自动选择设备: {self.device}")

            # 加载模型到指定设备
            self.embedding_model = SentenceTransformer(self.model_name, device=self.device)
            print("模型加载完成")

        # 提取文本
        texts = [doc.page_content for doc in documents]
        print(f"开始生成嵌入向量，共 {len(texts)} 个文本块，使用设备: {self.device}...")

        # 生成嵌入（显示进度条，内部运算在GPU上）
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,  # 可根据显存调整
            convert_to_numpy=True  # 确保返回numpy数组供FAISS使用
        )

        print("嵌入生成完成，开始创建FAISS索引...")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # 使用内积相似度

        # 归一化向量（用于内积相似度）
        faiss.normalize_L2(embeddings)
        index.add(embeddings)

        # 保存索引
        save_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(save_path))

        # 保存元数据
        metadata = [doc.metadata for doc in documents]
        metadata_path = save_path.with_suffix('.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"向量存储已保存到: {save_path}")
        print(f"总文档数: {len(documents)}")
        print(f"嵌入维度: {dimension}")

        return index, metadata