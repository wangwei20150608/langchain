#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整初始化流程测试脚本
模拟网页界面的完整初始化流程，包括文档加载、分割、向量数据库创建和添加文档
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_full_initialization():
    """测试完整初始化流程"""
    print("开始测试完整初始化流程...")
    
    try:
        # 1. 加载法律文档
        print("\n📚 加载法律文档...")
        from src.loaders.simple_loader import load_documents_from_directory
        documents = load_documents_from_directory("data")
        print(f"✅ 成功加载 {len(documents)} 个文档")
        
        # 2. 分割文档
        print("\n✂️  分割法律文档...")
        from src.splitters.simple_splitter import SimpleTextSplitter
        splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
        doc_chunks = splitter.split_documents(documents)
        print(f"✅ 成功分割为 {len(doc_chunks)} 个文档块")
        
        # 3. 创建向量数据库并添加文档
        print("\n💾 创建向量数据库并添加文档...")
        from src.vectorstores.chroma_db import LegalVectorStore
        vector_store = LegalVectorStore()
        
        # 测试添加文档
        print("尝试添加文档块到向量数据库...")
        added_ids = vector_store.add_documents(doc_chunks)
        print(f"✅ 成功添加 {len(added_ids)} 个文档块")
        
        # 4. 初始化RAG系统
        print("\n🤖 初始化RAG系统...")
        from src.rag.legal_rag import LegalRAG
        rag_system = LegalRAG(vector_store, provider="ollama")
        print(f"✅ RAG系统初始化成功，使用提供商: {rag_system.provider}")
        
        # 5. 测试查询功能
        print("\n🔍 测试查询功能...")
        query = "中华人民共和国的根本制度是什么？"
        result = rag_system.generate_answer(query)
        print(f"✅ 查询成功！")
        print(f"   回答: {result['answer'][:100]}...")
        print(f"   引用文档: {len(result['sources'])}")
        
        print("\n🎉 所有测试通过！完整初始化流程正常工作！")
        return True
        
    except Exception as e:
        print(f"\n❌ 初始化流程失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # 设置离线模式环境变量
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HUGGINGFACE_HUB_OFFLINE"] = "1"
    
    test_full_initialization()
