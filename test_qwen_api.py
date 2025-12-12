#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试阿里千问API连接
"""

import os
from dotenv import load_dotenv
from src.rag.legal_rag import LegalRAG
from src.vectorstores.chroma_db import LegalVectorStore

def main():
    """
    主函数
    """
    print("🚀 开始测试阿里千问API连接")
    
    # 加载环境变量
    load_dotenv(dotenv_path="./config/.env")
    
    # 检查配置
    llm_provider = os.getenv("LLM_PROVIDER")
    qwen_api_key = os.getenv("QWEN_API_KEY")
    qwen_model_name = os.getenv("QWEN_MODEL_NAME")
    
    print(f"\n当前配置:")
    print(f"LLM提供商: {llm_provider}")
    print(f"阿里千问API密钥: {'已配置' if qwen_api_key else '未配置'}")
    print(f"阿里千问模型名称: {qwen_model_name}")
    
    if llm_provider != "qwen":
        print(f"\n警告: 当前LLM提供商是{llm_provider}，不是qwen")
        return False
    
    if not qwen_api_key:
        print("\n错误: 阿里千问API密钥未配置")
        return False
    
    # 初始化向量数据库
    print("\n📊 初始化向量数据库...")
    try:
        vector_store = LegalVectorStore()
        print("✅ 向量数据库初始化成功")
    except Exception as e:
        print(f"❌ 向量数据库初始化失败: {e}")
        return False
    
    # 初始化RAG系统
    print("\n🤖 初始化RAG系统...")
    try:
        rag = LegalRAG(vector_store, provider="qwen", mock=False)
        print("✅ RAG系统初始化成功")
    except Exception as e:
        print(f"❌ RAG系统初始化失败: {e}")
        return False
    
    # 测试生成回答
    print("\n💬 测试生成回答...")
    try:
        query = "合同违约责任是什么？"
        result = rag.generate_answer(query)
        
        print(f"✅ 生成回答成功")
        print(f"\n问题: {result['query']}")
        print(f"\n回答: {result['answer']}")
        print(f"\n来源数量: {len(result['sources'])}")
        
        if len(result['sources']) > 0:
            print("\n相关来源:")
            for i, source in enumerate(result['sources'][:3]):  # 只显示前3个来源
                print(f"\n来源 {i+1}:")
                print(f"文档: {source['source']}")
                print(f"内容: {source['content'][:100]}...")
                print(f"相关性: {source['relevance']:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ 生成回答失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n🎉 阿里千问API连接测试成功！")
        print("项目现在已经默认使用阿里千问大模型。")
    else:
        print("\n⚠️ 阿里千问API连接测试失败，请检查配置。")
