#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专门测试法律智能问答机器人的初始化功能
"""

import os
import sys
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 加载环境变量
load_dotenv(dotenv_path="config/.env")

from src.rag.legal_rag import LegalRAG
from src.vectorstores.chroma_db import LegalVectorStore

print("开始测试法律智能问答机器人初始化功能...")
print("=" * 50)

# 测试1: 初始化向量数据库
print("\n1. 初始化向量数据库...")
try:
    vector_store = LegalVectorStore()
    print("✅ 向量数据库初始化成功")
    if vector_store.collection:
        print(f"   集合名称: {vector_store.collection.name}")
        print(f"   文档数量: {vector_store.collection.count()}")
    else:
        print("   注意: 向量数据库为空")
except Exception as e:
    print(f"❌ 向量数据库初始化失败: {e}")
    sys.exit(1)

# 测试2: 初始化RAG系统
print("\n2. 初始化RAG系统...")
try:
    rag_system = LegalRAG(vector_store=vector_store, provider="qwen")
    print("✅ RAG系统初始化成功")
    print(f"   提供商: {rag_system.provider}")
    print(f"   模型名称: {rag_system.model_name}")
    print(f"   API URL: {rag_system.api_url}")
    print(f"   API密钥: {'已配置' if hasattr(rag_system, 'api_key') and rag_system.api_key else '未配置'}")
except Exception as e:
    print(f"❌ RAG系统初始化失败: {e}")
    sys.exit(1)

# 测试3: 简单API调用测试
print("\n3. 简单API调用测试...")
try:
    test_query = "什么是合同？"
    response = rag_system.generate_answer(test_query)
    print("✅ API调用成功")
    print(f"   查询: {test_query}")
    print(f"   回答开头: {response['answer'][:100]}...")
    print(f"   相关文档数: {len(response['sources'])}")
except Exception as e:
    print(f"❌ API调用失败: {e}")
    sys.exit(1)

print("\n" + "=" * 50)
print("✅ 所有初始化功能测试通过！")
print("法律智能问答机器人已成功初始化并可正常使用。")
