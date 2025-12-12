import time
import sys
import os

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from rag.legal_rag import LegalRAG
from vectorstores.chroma_db import LegalVectorStore

def test_simple_performance():
    """
    简单性能测试
    """
    print("=== 简单性能测试 ===")
    
    try:
        # 初始化向量数据库
        vector_store = LegalVectorStore()
        print("向量数据库初始化完成")
        
        # 初始化RAG系统
        rag_system = LegalRAG(vector_store)
        print("RAG系统初始化完成")
        
        # 测试查询
        query = "什么是合同？"
        print(f"\n测试查询: {query}")
        
        # 记录时间
        start_time = time.time()
        
        # 执行查询
        answer = rag_system.generate_answer(query)
        
        # 计算耗时
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"响应时间: {elapsed_time:.4f}秒")
        print(f"回答: {answer[:200]}...")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simple_performance()