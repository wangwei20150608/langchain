from langchain.text_splitter import RecursiveCharacterTextSplitter

class LegalTextSplitter:
    """
    法律文本分割器，将长文档分割为适合嵌入的小块
    """
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        初始化文本分割器
        
        Args:
            chunk_size: 每个块的最大大小
            chunk_overlap: 块之间的重叠大小
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
        )
    
    def split_documents(self, documents):
        """
        分割文档列表
        
        Args:
            documents: 文档对象列表
            
        Returns:
            分割后的文档块列表
        """
        return self.splitter.split_documents(documents)
    
    def split_text(self, text):
        """
        分割单段文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        return self.splitter.split_text(text)
