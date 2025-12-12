import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter

def test_simple_loader():
    """
    测试简化版文档加载器功能
    """
    print("=== 测试简化版文档加载器 ===")
    
    data_dir = "data"
    try:
        all_docs = load_documents_from_directory(data_dir)
        print(f"成功加载目录下的所有文档: {data_dir}")
        print(f"总文档数量: {len(all_docs)}")
        
        for doc in all_docs:
            print(f"文档名称: {doc['filename']}")
            print(f"文档长度: {len(doc['content'])} 字符")
            print(f"文档内容预览: {doc['content'][:100]}...")
            print()
            
    except Exception as e:
        print(f"加载目录文档失败: {e}")

def test_simple_splitter():
    """
    测试简化版文本分割器功能
    """
    print("\n=== 测试简化版文本分割器 ===")
    
    # 先加载文档
    all_docs = load_documents_from_directory("data")
    
    # 测试分割文档
    splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
    
    try:
        splits = splitter.split_documents(all_docs)
        print(f"成功分割所有文档")
        print(f"分割前文档数量: {len(all_docs)}")
        print(f"分割后块数量: {len(splits)}")
        
        for i, split in enumerate(splits[:3]):  # 只显示前3个块
            print(f"\n块 {i+1}:")
            print(f"内容: {split['page_content'][:200]}...")
            print(f"元数据: {split['metadata']}")
            print(f"块长度: {len(split['page_content'])} 字符")
            
    except Exception as e:
        print(f"分割文档失败: {e}")

if __name__ == "__main__":
    test_simple_loader()
    test_simple_splitter()
