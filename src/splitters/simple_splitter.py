class SimpleTextSplitter:
    """
    简单文本分割器，将长文档分割为适合嵌入的小块
    """
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        初始化文本分割器
        
        Args:
            chunk_size: 每个块的最大大小
            chunk_overlap: 块之间的重叠大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text):
        """
        分割单段文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            # 如果不是最后一个块，尝试在句子边界分割
            if end < text_length:
                # 找到最后一个句号、问号或感叹号
                last_punctuation = max(
                    text.rfind('.', start, end),
                    text.rfind('?', start, end),
                    text.rfind('!', start, end),
                    text.rfind('。', start, end),
                    text.rfind('？', start, end),
                    text.rfind('！', start, end)
                )
                
                if last_punctuation != -1 and last_punctuation > start + self.chunk_overlap:
                    end = last_punctuation + 1
            
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        
        return chunks
    
    def split_documents(self, documents):
        """
        分割文档列表
        
        Args:
            documents: 文档对象列表，每个文档应包含'page_content'和'metadata'字段
            
        Returns:
            分割后的文档块列表
        """
        if not documents:
            return []
        
        chunks = []
        
        for doc in documents:
            content = doc['page_content']
            metadata = doc['metadata']
            
            text_chunks = self.split_text(content)
            
            for i, chunk in enumerate(text_chunks):
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunk_metadata['chunk_size'] = len(chunk)
                
                chunks.append({
                    'page_content': chunk,
                    'metadata': chunk_metadata
                })
        
        return chunks
