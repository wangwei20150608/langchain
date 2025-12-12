from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingManager:
    """
    嵌入模型管理器，支持多种嵌入模型
    """
    
    def __init__(self, model_name="all-MiniLM-L6-v2", use_local=False):
        """
        初始化嵌入模型
        
        Args:
            model_name: 嵌入模型名称
            use_local: 是否只使用本地嵌入方法，不尝试加载SentenceTransformer模型
        """
        self.use_local = use_local
        
        if not use_local:
            try:
                self.model = SentenceTransformer(model_name)
                print(f"✅ 成功加载嵌入模型: {model_name}")
                self.model_name = model_name
                self.use_simple_embedding = False
            except Exception as e:
                print(f"加载嵌入模型失败: {e}")
                # 回退到简单嵌入方法
                self.use_simple_embedding = True
                print("📌 使用简单本地嵌入方法作为回退")
        else:
            self.use_simple_embedding = True
            print("📌 使用简单本地嵌入方法")
    
    def get_embedding(self, text):
        """
        获取文本的嵌入向量
        
        Args:
            text: 要嵌入的文本
            
        Returns:
            嵌入向量
        """
        if self.use_simple_embedding:
            return self._simple_embedding(text)
        
        try:
            return self.model.encode(text).tolist()
        except Exception as e:
            print(f"嵌入计算失败: {e}")
            return self._simple_embedding(text)
    
    def get_embeddings(self, texts):
        """
        批量获取文本的嵌入向量
        
        Args:
            texts: 要嵌入的文本列表
            
        Returns:
            嵌入向量列表
        """
        if self.use_simple_embedding:
            return [self._simple_embedding(text) for text in texts]
        
        try:
            return self.model.encode(texts).tolist()
        except Exception as e:
            print(f"批量嵌入计算失败: {e}")
            return [self._simple_embedding(text) for text in texts]
    
    def _simple_embedding(self, text):
        """
        简单的哈希嵌入方法，作为回退
        
        Args:
            text: 要嵌入的文本
            
        Returns:
            32维嵌入向量
        """
        import hashlib
        hash_value = hashlib.sha256(text.encode('utf-8')).hexdigest()
        vector = np.array([int(hash_value[i:i+2], 16) for i in range(0, 64, 2)], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()
