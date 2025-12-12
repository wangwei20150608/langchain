import os
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
import json
import sys
from .embedding_manager import EmbeddingManager

# 加载环境变量
load_dotenv()

class LegalVectorStore:
    """
    法律文档向量数据库，使用ChromaDB存储和检索法律文档嵌入
    """
    
    def __init__(self, persist_directory=None, collection_name="legal_documents"):
        """
        初始化向量数据库
        
        Args:
            persist_directory: 向量数据库持久化目录
            collection_name: 集合名称
        """
        # 从环境变量获取配置
        self.persist_directory = persist_directory or os.getenv("VECTOR_DB_PATH", "./vector_db")
        self.collection_name = collection_name
        
        # 检查并创建chromadb目录
        if not os.path.exists(self.persist_directory):
            os.makedirs(self.persist_directory)
            print(f"📁 创建chromadb目录: {self.persist_directory}")
        
        # 初始化ChromaDB客户端
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # 初始化嵌入管理器（优先使用本地方法避免网络问题）
        self.embedding_manager = EmbeddingManager(use_local=True)
        
        # 创建自定义嵌入函数
        class CustomEmbeddingFunction:
            def __init__(self, embedding_manager):
                self.embedding_manager = embedding_manager
            
            def __call__(self, input):
                return self.embedding_manager.get_embeddings(input)
        
        # 使用自定义嵌入函数
        self.embedding_function = CustomEmbeddingFunction(self.embedding_manager)
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
        
        print("✅ 向量数据库初始化完成")
    
    def add_documents(self, documents):
        """
        将文档添加到向量数据库中
        
        Args:
            documents: 文档块列表，每个文档块应包含'page_content'和'metadata'字段
            
        Returns:
            添加的文档ID列表
        """
        if not documents:
            return []
        
        # 准备数据
        ids = []
        texts = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            doc_id = f"doc_{i}_{hash(doc['page_content'])}"
            ids.append(doc_id)
            texts.append(doc['page_content'])
            metadatas.append(doc['metadata'])
        
        # 添加到集合中
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"成功将 {len(documents)} 个文档块添加到向量数据库")
        return ids
    
    def query(self, query_text, n_results=3):
        """
        查询与输入文本相关的文档
        
        Args:
            query_text: 查询文本
            n_results: 返回结果数量
            
        Returns:
            相关文档列表，每个文档包含'page_content'、'metadata'和'distance'字段
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # 处理结果
        matched_docs = []
        for i in range(len(results["documents"][0])):
            matched_docs.append({
                "page_content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })
        
        return matched_docs
    
    def get_collection_info(self):
        """
        获取集合信息
        
        Returns:
            集合信息字典
        """
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }
    
    def clear_collection(self):
        """
        清空集合中的所有文档
        """
        self.collection.delete(ids=self.collection.get(include=[])["ids"])
        print(f"成功清空集合 {self.collection_name}")
