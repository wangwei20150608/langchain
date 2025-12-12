#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试国内云服务大模型集成

此脚本用于测试法律智能问答机器人与国内云服务大模型（千问、智谱AI、混元）的集成
"""

import os
import sys
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG

# 加载环境变量
load_dotenv()

def test_cloud_model(provider, query="中华人民共和国的根本制度是什么？"):
    """
    测试指定的云服务大模型
    
    Args:
        provider: 大模型提供商 (qwen, zhipu, hunyuan)
        query: 测试查询
    """
    print(f"\n=== 测试 {provider} 大模型 ===")
    
    try:
        # 1. 加载少量文档用于测试
        print("📚 加载法律文档...")
        documents = load_documents_from_directory("data")
        print(f"✅ 成功加载 {len(documents)} 个文档")
        
        # 2. 分割文档
        print("✂️  分割法律文档...")
        splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
        doc_chunks = splitter.split_documents(documents)
        print(f"✅ 成功分割为 {len(doc_chunks)} 个文档块")
        
        # 3. 创建向量数据库并添加文档
        print("💾 创建向量数据库并添加文档...")
        vector_store = LegalVectorStore()
        added_ids = vector_store.add_documents(doc_chunks[:10])  # 只添加前10个文档块用于测试
        print(f"✅ 成功添加 {len(added_ids)} 个文档块")
        
        # 4. 初始化RAG系统
        print(f"🤖 初始化RAG系统 (使用{provider})...")
        rag = LegalRAG(vector_store, provider=provider)
        print("✅ RAG系统初始化成功")
        
        # 5. 测试回答生成
        print(f"\n💬 测试查询: {query}")
        result = rag.generate_answer(query)
        print(f"\n📝 回答:")
        print(result["answer"])
        
        if result["sources"]:
            print(f"\n📚 相关法律依据 ({len(result['sources'])}个):")
            for i, source in enumerate(result["sources"]):
                print(f"\n来源 {i+1}:")
                print(f"文件: {source['source']}")
                print(f"内容摘要: {source['content']}")
                print(f"相关性: {source['relevance']:.2f}")
        
        print(f"\n✅ {provider} 大模型测试成功！")
        return True
        
    except Exception as e:
        print(f"❌ {provider} 大模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """
    主函数，运行所有测试
    """
    print("🚀 测试国内云服务大模型集成")
    print("=" * 50)
    
    # 测试的大模型列表
    providers_to_test = [
        "ollama",  # 本地模型作为对比
        "qwen",    # 千问
        "zhipu",   # 智谱AI
        "hunyuan"  # 混元
    ]
    
    # 测试查询
    test_query = "中华人民共和国的根本制度是什么？"
    
    # 运行测试
    results = {}
    for provider in providers_to_test:
        # 检查是否设置了必要的环境变量
        if provider == "qwen" and not os.getenv("QWEN_API_KEY"):
            print(f"\n⚠️  跳过 {provider} 测试: 未设置 QWEN_API_KEY")
            continue
        elif provider == "zhipu" and not os.getenv("ZHIPU_API_KEY"):
            print(f"\n⚠️  跳过 {provider} 测试: 未设置 ZHIPU_API_KEY")
            continue
        elif provider == "hunyuan" and not os.getenv("HUNYUAN_API_KEY"):
            print(f"\n⚠️  跳过 {provider} 测试: 未设置 HUNYUAN_API_KEY")
            continue
        
        results[provider] = test_cloud_model(provider, test_query)
    
    # 打印测试总结
    print("\n" + "=" * 50)
    print("📊 测试总结")
    print("=" * 50)
    
    for provider, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"{provider}: {status}")

if __name__ == "__main__":
    main()
