import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG

def test_rag_system():
    """
    测试完整的RAG系统功能
    """
    print("=== 测试法律RAG系统 ===")
    
    # 检查OpenAI API密钥是否设置
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here":
        print("⚠️  警告：OpenAI API密钥未设置或使用默认值")
        print("请在config/.env文件中设置有效的OPENAI_API_KEY")
        return
    
    try:
        # 1. 加载法律文档
        print("\n1. 加载法律文档...")
        documents = load_documents_from_directory("data")
        print(f"成功加载 {len(documents)} 个文档")
        
        # 2. 分割文档
        print("\n2. 分割法律文档...")
        splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
        doc_chunks = splitter.split_documents(documents)
        print(f"成功分割为 {len(doc_chunks)} 个文档块")
        
        # 3. 创建向量数据库并添加文档
        print("\n3. 创建向量数据库并添加文档...")
        vector_store = LegalVectorStore()
        added_ids = vector_store.add_documents(doc_chunks)
        print(f"成功将 {len(added_ids)} 个文档块添加到向量数据库")
        
        # 4. 初始化RAG系统
        print("\n4. 初始化RAG系统...")
        rag_system = LegalRAG(vector_store)
        print("RAG系统初始化成功")
        
        # 5. 测试法律问答
        print("\n5. 测试法律问答...")
        
        test_questions = [
            "中华人民共和国的根本制度是什么？",
            "什么是合同？",
            "依法成立的合同有什么法律效力？",
            "各民族在法律上的地位是怎样的？"
        ]
        
        for i, question in enumerate(test_questions):
            print(f"\n{'='*50}")
            print(f"问题 {i+1}: {question}")
            print("\n思考中...")
            
            # 生成回答
            result = rag_system.generate_answer(question)
            
            # 输出回答
            print(f"\n回答:\n{result['answer']}")
            
            # 输出相关来源
            print(f"\n相关法律依据:")
            for j, source in enumerate(result['sources']):
                print(f"\n来源 {j+1} ({source['source']}，相关性: {source['relevance']:.3f}):")
                print(f"内容: {source['content']}")
        
        print(f"\n{'='*50}")
        print("✅ RAG系统测试完成")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_rag_system()
