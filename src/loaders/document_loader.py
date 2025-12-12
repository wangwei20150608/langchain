from langchain.document_loaders import TextLoader, PyPDFLoader
import os

class LegalDocumentLoader:
    """
    法律文档加载器，支持TXT和PDF格式
    """
    
    def __init__(self):
        self.supported_extensions = ['.txt', '.pdf']
    
    def load_document(self, file_path):
        """
        根据文件扩展名选择合适的加载器加载文档
        
        Args:
            file_path: 文件路径
            
        Returns:
            加载后的文档对象列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        if ext not in self.supported_extensions:
            raise ValueError(f"不支持的文件格式: {ext}。支持的格式: {', '.join(self.supported_extensions)}")
        
        if ext == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif ext == '.pdf':
            loader = PyPDFLoader(file_path)
        
        return loader.load()
    
    def load_documents_from_directory(self, directory_path):
        """
        加载目录下所有支持格式的文档
        
        Args:
            directory_path: 目录路径
            
        Returns:
            所有加载后的文档对象列表
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"目录不存在: {directory_path}")
        
        documents = []
        
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            if os.path.isfile(file_path):
                try:
                    docs = self.load_document(file_path)
                    documents.extend(docs)
                    print(f"成功加载文档: {filename}")
                except Exception as e:
                    print(f"加载文档失败 {filename}: {e}")
        
        return documents
