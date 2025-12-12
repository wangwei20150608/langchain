import os

def load_text_file(file_path):
    """
    加载文本文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        文档内容字符串
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    return content

def load_documents_from_directory(directory_path):
    """
    加载目录下的所有文本文件
    
    Args:
        directory_path: 目录路径
        
    Returns:
        文档内容列表，每个元素包含文件名和内容
    """
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"目录不存在: {directory_path}")
    
    documents = []
    
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isfile(file_path) and filename.endswith('.txt'):
            try:
                content = load_text_file(file_path)
                documents.append({
                    'filename': filename,
                    'content': content,
                    'page_content': content,
                    'metadata': {'source': filename}
                })
                print(f"成功加载文档: {filename}")
            except Exception as e:
                print(f"加载文档失败 {filename}: {e}")
    
    return documents
