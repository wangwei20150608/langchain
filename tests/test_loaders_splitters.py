import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.loaders.document_loader import LegalDocumentLoader
from src.splitters.text_splitter import LegalTextSplitter

def test_document_loader():
    """
    测试文档加载器功能
    """
    print("=== 测试文档加载器 ===")
    
    loader = LegalDocumentLoader()
    
    # 测试加载单个TXT文档
    txt_file = "data/constitution.txt"
    try:
        docs = loader.load_document(txt_file)
        print(f"成功加载TXT文档: {txt_file}")
        print(f"文档数量: {len(docs)}")
        print(f"第一个文档内容预览: {docs[0].page_content[:100]}...")
    except Exception as e:
        print(f"加载TXT文档失败: {e}")
    
    # 测试加载目录下的所有文档
    data_dir = "data"
    try:
        all_docs = loader.load_documents_from_directory(data_dir)
        print(f"\n成功加载目录下的所有文档: {data_dir}")
        print(f"总文档数量: {len(all_docs)}")
    except Exception as e:
        print(f"加载目录文档失败: {e}")

def test_text_splitter():
    """
    测试文本分割器功能
    """
    print("\n=== 测试文本分割器 ===")
    
    # 先加载文档
    loader = LegalDocumentLoader()
    docs = loader.load_document("data/constitution.txt")
    
    # 测试分割文档
    splitter = LegalTextSplitter(chunk_size=500, chunk_overlap=100)
    
    try:
        splits = splitter.split_documents(docs)
        print(f"成功分割文档")
        print(f"分割前文档数量: {len(docs)}")
        print(f"分割后块数量: {len(splits)}")
        print(f"第一个块内容预览: {splits[0].page_content[:100]}...")
        print(f"块元数据示例: {splits[0].metadata}")
    except Exception as e:
        print(f"分割文档失败: {e}")
    
    # 测试分割单段文本
    test_text = "这是一段测试文本，用于测试文本分割器的功能。" * 20
    try:
        text_splits = splitter.split_text(test_text)
        print(f"\n成功分割单段文本")
        print(f"分割前文本长度: {len(test_text)}")
        print(f"分割后块数量: {len(text_splits)}")
        print(f"第一个块内容: {text_splits[0]}")
    except Exception as e:
        print(f"分割文本失败: {e}")

if __name__ == "__main__":
    test_document_loader()
    test_text_splitter()
