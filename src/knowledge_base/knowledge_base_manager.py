import os
import shutil
from typing import List, Dict, Any
import uuid
import time

class KnowledgeBaseManager:
    """
    知识库管理器，负责文档的上传、删除、查询和管理
    """
    
    def __init__(self, base_dir: str = "./knowledge_base"):
        """
        初始化知识库管理器
        
        Args:
            base_dir: 知识库的基础目录
        """
        self.base_dir = base_dir
        self.documents_dir = os.path.join(base_dir, "documents")
        self.metadata_path = os.path.join(base_dir, "metadata.json")
        
        # 确保目录存在
        os.makedirs(self.documents_dir, exist_ok=True)
        
        # 加载文档元数据
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Dict[str, Any]]:
        """
        加载文档元数据
        
        Returns:
            文档元数据字典，键为文档ID，值为文档元数据
        """
        if os.path.exists(self.metadata_path):
            import json
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """
        保存文档元数据到文件
        """
        import json
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
    
    def upload_document(self, file_path: str, file_content: bytes = None, original_filename: str = None) -> Dict[str, Any]:
        """
        上传文档到知识库
        
        Args:
            file_path: 文档文件路径或文件名
            file_content: 文档内容（可选，如提供则直接使用）
            original_filename: 用户上传的原始文件名（可选，如提供则优先使用）
            
        Returns:
            文档元数据
        """
        # 生成唯一文档ID
        doc_id = str(uuid.uuid4())
        
        # 获取原始文件名和扩展名
        if original_filename:
            # 使用提供的原始文件名
            file_ext = os.path.splitext(original_filename)[1].lower()
        else:
            # 从文件路径获取文件名
            original_filename = os.path.basename(file_path)
            file_ext = os.path.splitext(original_filename)[1].lower()
        
        # 创建保存文件名
        saved_filename = f"{doc_id}{file_ext}"
        saved_path = os.path.join(self.documents_dir, saved_filename)
        
        # 保存文件
        if file_content:
            # 直接写入内容
            with open(saved_path, 'wb') as f:
                f.write(file_content)
        else:
            # 复制文件
            shutil.copy2(file_path, saved_path)
        
        # 创建文档元数据
        doc_metadata = {
            "id": doc_id,
            "original_filename": original_filename,
            "saved_filename": saved_filename,
            "file_path": saved_path,
            "file_extension": file_ext,
            "upload_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "last_modified": time.strftime("%Y-%m-%d %H:%M:%S"),
            "size": os.path.getsize(saved_path),
            "status": "active"
        }
        
        # 添加到元数据
        self.metadata[doc_id] = doc_metadata
        self._save_metadata()
        
        return doc_metadata
    
    def delete_document(self, doc_id: str) -> bool:
        """
        删除知识库中的文档
        
        Args:
            doc_id: 文档ID
            
        Returns:
            bool: 删除成功返回True，否则返回False
        """
        if doc_id not in self.metadata:
            return False
        
        # 删除文件
        doc_path = self.metadata[doc_id]["file_path"]
        if os.path.exists(doc_path):
            os.remove(doc_path)
        
        # 从元数据中删除
        del self.metadata[doc_id]
        self._save_metadata()
        
        return True
    
    def get_document(self, doc_id: str) -> Dict[str, Any]:
        """
        获取文档元数据
        
        Args:
            doc_id: 文档ID
            
        Returns:
            Dict[str, Any]: 文档元数据，不存在则返回None
        """
        return self.metadata.get(doc_id)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """
        列出知识库中的所有文档
        
        Returns:
            List[Dict[str, Any]]: 文档元数据列表
        """
        return list(self.metadata.values())
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取知识库统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        total_docs = len(self.metadata)
        available_docs = sum(1 for doc in self.metadata.values() if doc.get('status') == 'active')
        total_size = sum(doc.get('size', 0) for doc in self.metadata.values())
        
        return {
            "total_documents": total_docs,
            "available_documents": available_docs,
            "total_size": total_size,
            "indexed": total_docs > 0  # 简单判断：有文档即为已索引
        }
    
    def update_document(self, doc_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        更新文档元数据
        
        Args:
            doc_id: 文档ID
            metadata: 要更新的元数据
            
        Returns:
            Dict[str, Any]: 更新后的文档元数据，不存在则返回None
        """
        if doc_id not in self.metadata:
            return None
        
        # 更新元数据
        self.metadata[doc_id].update(metadata)
        self.metadata[doc_id]["last_modified"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save_metadata()
        
        return self.metadata[doc_id]
    
    def add_document(self, uploaded_file):
        """
        处理Streamlit上传的文件并添加到知识库
        
        Args:
            uploaded_file: Streamlit UploadedFile对象
            
        Returns:
            Dict[str, Any]: 文档元数据
        """
        # 读取文件内容
        file_content = uploaded_file.getvalue()
        original_filename = uploaded_file.name
        
        # 使用upload_document方法处理
        return self.upload_document(
            file_path=original_filename,  # 这里只用文件名，实际内容从file_content获取
            file_content=file_content,
            original_filename=original_filename
        )
    
    def load_all_documents(self) -> List[Dict[str, Any]]:
        """
        加载知识库中的所有文档内容
        
        Returns:
            List[Dict[str, Any]]: 包含文档内容的列表
        """
        documents = []
        
        for doc_id, doc_meta in self.metadata.items():
            if doc_meta["status"] != "active":
                continue
                
            try:
                with open(doc_meta["file_path"], 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                documents.append({
                    "filename": doc_meta["original_filename"],
                    "content": content,
                    "page_content": content,
                    "metadata": {
                        "source": doc_meta["original_filename"],
                        "doc_id": doc_id,
                        "upload_time": doc_meta["upload_time"]
                    }
                })
            except Exception as e:
                print(f"加载文档失败 {doc_meta['original_filename']}: {e}")
        
        return documents
