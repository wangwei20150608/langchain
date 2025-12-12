#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单启动测试脚本
验证项目核心功能是否正常工作
"""

import sys
import os
import traceback
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 加载.env配置文件
load_dotenv(dotenv_path="config/.env")

print("开始验证法律智能问答机器人核心功能...")
print("=" * 50)

# 测试1: 检查配置文件
print("\n1. 检查配置文件...")
try:
    import yaml
    config_path = "config/config.yaml"
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print("✅ 配置文件存在并可读取")
        print(f"   LLM提供商: {config.get('llm', {}).get('provider', '未配置')}")
        print(f"   默认模型: {config.get('llm', {}).get('model', '未配置')}")
    else:
        print("⚠️  配置文件不存在，将使用默认配置")
except Exception as e:
    print(f"❌ 配置文件检查失败: {e}")

# 测试2: 检查环境变量
print("\n2. 检查环境变量...")
required_vars = ["QWEN_API_KEY"]
for var in required_vars:
    if var in os.environ:
        print(f"✅ {var}: 已配置")
    else:
        print(f"⚠️  {var}: 未配置")

# 测试3: 测试RAG系统初始化
print("\n3. 测试RAG系统初始化...")
try:
    from src.rag.legal_rag import LegalRAG
    # 创建一个简单的RAG系统实例，不使用向量数据库（减少初始化时间）
    rag_system = LegalRAG(vector_store=None, provider="qwen")
    print(f"✅ RAG系统初始化成功")
    print(f"   提供商: {rag_system.provider}")
    print(f"   默认模型: {rag_system.model_name}")
except Exception as e:
    print(f"❌ RAG系统初始化失败: {e}")
    traceback.print_exc()

# 测试4: 测试直接API调用（如果配置了API密钥）
print("\n4. 测试API调用功能...")
if "QWEN_API_KEY" in os.environ:
    try:
        from src.rag.legal_rag import LegalRAG
        rag_system = LegalRAG(vector_store=None, provider="qwen")
        print("测试阿里千问API连接...")
        # 直接调用call_qwen方法进行简单测试
        result = rag_system.call_qwen("你好，这是一个测试")
        if result:
            print(f"✅ API调用成功！")
            print(f"   响应内容: {result[:100]}...")
        else:
            print(f"⚠️  API调用返回空结果")
    except Exception as e:
        print(f"❌ API调用测试失败: {e}")
        traceback.print_exc()
else:
    print("⚠️  未配置API密钥，跳过API调用测试")

# 测试5: 检查向量数据库功能
print("\n5. 检查向量数据库功能...")
try:
    from src.vectorstores.chroma_db import LegalVectorStore
    # 尝试创建向量数据库实例
    vector_store = LegalVectorStore()
    print("✅ 向量数据库实例创建成功")
    # 检查向量数据库目录是否存在
    if os.path.exists(vector_store.db_path):
        print(f"✅ 向量数据库目录存在: {vector_store.db_path}")
    else:
        print(f"⚠️  向量数据库目录不存在，将在首次使用时创建")
except Exception as e:
    print(f"❌ 向量数据库功能测试失败: {e}")
    traceback.print_exc()

print("\n" + "=" * 50)
print("核心功能验证完成！")
print("\n您可以通过以下方式启动项目：")
print("1. 命令行界面: python src/cli/legal_bot_cli.py")
print("2. 完整功能测试: python test_full_init.py")
print("\n如果遇到问题，请检查：")
print("- 环境变量是否正确配置")
print("- 配置文件config/config.yaml是否正确设置")
print("- 网络连接是否正常（如使用在线模型）")