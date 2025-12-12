#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试优化后的RAG系统
"""

import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG

def test_embedding_manager():
    """
    测试嵌入管理器
    """
    print("\n=== 测试嵌入管理器 ===")
    from src.vectorstores.embedding_manager import EmbeddingManager
    
    # 直接使用本地嵌入方法，避免网络连接问题
    embedding_manager = EmbeddingManager(use_local=True)
    
    # 测试单文本嵌入
    text = "这是一个测试文本，用于测试嵌入管理器。"
    embedding = embedding_manager.get_embedding(text)
    print(f"单文本嵌入成功，向量维度: {len(embedding)}")
    
    # 测试批量嵌入
    texts = [
        "这是第一个测试文本。",
        "这是第二个测试文本。",
        "这是第三个测试文本。"
    ]
    embeddings = embedding_manager.get_embeddings(texts)
    print(f"批量嵌入成功，嵌入数量: {len(embeddings)}")
    print(f"每个嵌入向量的维度: {len(embeddings[0])}")
    
    return True

def test_retrieval_strategy():
    """
    测试高级检索策略
    """
    print("\n=== 测试高级检索策略 ===")
    
    # 初始化向量数据库
    vector_store = LegalVectorStore()
    
    # 初始化高级检索策略
    from src.rag.retrieval_strategy import AdvancedRetrievalStrategy
    retrieval_strategy = AdvancedRetrievalStrategy(vector_store)
    
    # 测试检索功能
    query = "合同纠纷"
    results = retrieval_strategy.retrieve(query, n_results=3)
    
    print(f"检索到 {len(results)} 个相关文档")
    for i, result in enumerate(results):
        print(f"\n结果 {i+1}:")
        print(f"来源: {result['metadata'].get('source', '未知')}")
        print(f"内容: {result['page_content'][:100]}...")
        print(f"相似度: {1 - result['distance']:.4f}")
    
    return True

def test_prompt_templates():
    """
    测试提示词模板
    """
    print("\n=== 测试提示词模板 ===")
    
    # 初始化提示词模板
    from src.rag.prompt_templates import LegalPromptTemplates
    prompt_templates = LegalPromptTemplates()
    
    # 测试默认系统提示词
    default_prompt = prompt_templates.get_system_prompt()
    print(f"默认系统提示词长度: {len(default_prompt)}")
    
    # 测试合同领域提示词
    contract_prompt = prompt_templates.get_system_prompt("contract")
    print(f"合同领域系统提示词长度: {len(contract_prompt)}")
    
    # 测试构建完整提示词
    query = "合同违约怎么办？"
    relevant_docs = [
        {
            "metadata": {
                "source": "民法典",
                "clause": "第577条",
                "chapter": "第三编 合同"
            },
            "page_content": "当事人一方不履行合同义务或者履行合同义务不符合约定的，应当承担继续履行、采取补救措施或者赔偿损失等违约责任。"
        }
    ]
    
    full_prompt = prompt_templates.build_prompt(query, relevant_docs, "contract")
    print(f"完整提示词长度: {len(full_prompt)}")
    print(f"提示词前200字符: {full_prompt[:200]}...")
    
    return True

def test_optimized_rag():
    """
    测试优化后的RAG系统
    """
    print("\n=== 测试优化后的RAG系统 ===")
    
    # 初始化向量数据库
    vector_store = LegalVectorStore()
    
    # 初始化RAG系统
    rag = LegalRAG(vector_store, mock=True)
    
    # 测试文档检索
    query = "合同违约的责任是什么？"
    relevant_docs = rag.retrieve_relevant_docs(query, n_results=3)
    print(f"检索到 {len(relevant_docs)} 个相关文档")
    
    # 测试提示词构建
    prompt = rag.build_prompt(query, relevant_docs)
    print(f"构建的提示词长度: {len(prompt)}")
    
    # 测试回答生成
    if len(relevant_docs) > 0:
        result = rag.generate_answer(query)
        print(f"\n生成的回答:")
        print(f"问题: {result['query']}")
        print(f"回答: {result['answer'][:200]}...")
        print(f"来源数量: {len(result['sources'])}")
    
    return True

def main():
    """
    主函数
    """
    print("🚀 开始测试优化后的RAG系统")
    
    tests = [
        test_embedding_manager,
        test_prompt_templates,
        test_retrieval_strategy,
        test_optimized_rag
    ]
    
    success_count = 0
    total_tests = len(tests)
    
    for test in tests:
        try:
            if test():
                success_count += 1
                print(f"✅ {test.__name__} 测试通过")
            else:
                print(f"❌ {test.__name__} 测试失败")
        except Exception as e:
            print(f"❌ {test.__name__} 测试出错: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n📊 测试结果: {success_count}/{total_tests} 个测试通过")
    
    if success_count == total_tests:
        print("🎉 所有测试通过！优化后的RAG系统可以正常工作。")
        return 0
    else:
        print("⚠️  部分测试失败，请检查代码。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
