import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore

def test_vector_store():
    """
    测试向量数据库功能
    """
    print("=== 测试向量数据库 ===")
    
    # 检查OpenAI API密钥是否设置
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here":
        print("⚠️  警告：OpenAI API密钥未设置或使用默认值")
        print("请在config/.env文件中设置有效的OPENAI_API_KEY")
        return
    
    try:
        # 1. 加载文档
        print("\n1. 加载法律文档...")
        documents = load_documents_from_directory("data")
        print(f"成功加载 {len(documents)} 个文档")
        
        # 2. 分割文档
        print("\n2. 分割法律文档...")
        splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
        doc_chunks = splitter.split_documents(documents)
        print(f"成功分割为 {len(doc_chunks)} 个文档块")
        
        # 3. 创建向量数据库
        print("\n3. 创建向量数据库...")
        vector_store = LegalVectorStore()
        print("向量数据库创建成功")
        
        # 4. 添加文档到向量数据库
        print("\n4. 将文档添加到向量数据库...")
        added_ids = vector_store.add_documents(doc_chunks)
        print(f"成功添加 {len(added_ids)} 个文档块到向量数据库")
        
        # 5. 查询向量数据库
        print("\n5. 测试向量数据库查询...")
        test_queries = [
            "什么是合同？",
            "中华人民共和国的根本制度是什么？",
            "依法成立的合同有什么法律效力？"
        ]
        
        for query in test_queries:
            print(f"\n查询：{query}")
            results = vector_store.query(query, n_results=2)
            
            for i, result in enumerate(results):
                print(f"\n结果 {i+1} (相关性: {1 - result['distance']:.3f}):")
                print(f"来源: {result['metadata']['source']}")
                print(f"内容: {result['page_content'][:150]}...")
        
        # 6. 获取集合信息
        print("\n6. 向量数据库集合信息:")
        collection_info = vector_store.get_collection_info()
        print(f"集合名称: {collection_info['name']}")
        print(f"文档数量: {collection_info['count']}")
        print(f"集合描述: {collection_info['metadata']['description']}")
        
        print("\n✅ 向量数据库测试成功完成")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_vector_store()
