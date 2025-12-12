import time
import sys
import os

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from rag.legal_rag import LegalRAG
from vectorstores.chroma_db import LegalVectorStore
from knowledge_base.knowledge_base_manager import KnowledgeBaseManager

def test_performance():
    """
    测试优化后的RAG系统性能
    """
    print("=== 性能测试开始 ===")
    
    try:
        # 1. 初始化知识库管理器
        kb_manager = KnowledgeBaseManager()
        
        # 2. 初始化向量数据库
        vector_store = LegalVectorStore()
        
        # 3. 初始化RAG系统
        rag_system = LegalRAG(vector_store)
        
        # 4. 准备测试查询
        test_queries = [
            "什么是合同？",
            "合同的成立条件是什么？",
            "合同违约有哪些救济方式？",
            "如何解除合同？",
            "合同纠纷的诉讼时效是多久？"
        ]
        
        total_time = 0
        query_count = len(test_queries)
        
        # 5. 执行性能测试
        for i, query in enumerate(test_queries):
            print(f"\n测试查询 {i+1}/{query_count}: {query}")
            
            # 记录开始时间
            start_time = time.time()
            
            try:
                # 执行查询
                answer = rag_system.generate_answer(query)
                
                # 记录结束时间
                end_time = time.time()
                query_time = end_time - start_time
                total_time += query_time
                
                print(f"  响应时间: {query_time:.4f}秒")
                print(f"  回答长度: {len(answer)}字符")
                print(f"  回答: {answer[:100]}...")
            except Exception as e:
                print(f"  错误: {e}")
                continue
        
        # 6. 计算平均响应时间
        if query_count > 0:
            average_time = total_time / query_count
            print(f"\n=== 性能测试结果 ===")
            print(f"总查询数: {query_count}")
            print(f"总耗时: {total_time:.4f}秒")
            print(f"平均响应时间: {average_time:.4f}秒")
            
            if average_time < 0.5:
                print("✅ 性能优化目标达成！平均响应时间低于500ms")
            else:
                print("⚠️  性能优化目标未达成，平均响应时间高于500ms")
        
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_performance()