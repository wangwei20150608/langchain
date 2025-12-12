#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试法律智能问答机器人的初始化功能
"""

import sys
import os
import traceback
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 加载环境变量
load_dotenv(dotenv_path="config/.env")

print("开始测试法律智能问答机器人初始化功能...")
print("=" * 50)

# 测试1: 检查环境变量
print("\n1. 检查环境变量...")
required_vars = ["QWEN_API_KEY"]
all_vars_configured = True

for var in required_vars:
    if var in os.environ:
        print(f"✅ {var}: 已配置")
    else:
        print(f"❌ {var}: 未配置")
        all_vars_configured = False

if not all_vars_configured:
    print("\n❌ 缺少必要的环境变量，无法继续测试")
    sys.exit(1)

# 测试2: 初始化RAG系统（不使用向量数据库，减少初始化时间）
print("\n2. 初始化RAG系统...")
try:
    from src.rag.legal_rag import LegalRAG
    # 使用None作为vector_store参数，只测试RAG系统核心初始化
    rag_system = LegalRAG(vector_store=None, provider="qwen")
    print("✅ RAG系统初始化成功")
    print(f"   提供商: {rag_system.provider}")
    print(f"   模型名称: {rag_system.model_name}")
    print(f"   API URL: {rag_system.api_url}")
    print(f"   温度参数: {rag_system.temperature}")
except Exception as e:
    print(f"❌ RAG系统初始化失败: {e}")
    traceback.print_exc()
    sys.exit(1)

# 测试3: 验证API调用功能
print("\n3. 验证API调用功能...")
try:
    # 直接调用call_qwen方法进行简单测试
    test_prompt = "你好，这是一个初始化测试，请简单回答"
    response = rag_system.call_qwen(test_prompt)
    if response:
        print("✅ API调用成功！")
        print(f"   测试提示: {test_prompt}")
        print(f"   响应内容: {response[:150]}...")
    else:
        print("❌ API调用返回空结果")
        sys.exit(1)
except Exception as e:
    print(f"❌ API调用失败: {e}")
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 50)
print("✅ 机器人初始化功能测试通过！")
print("\n法律智能问答机器人已成功初始化并可正常使用。")
print("\n您可以通过以下方式启动：")
print("1. 命令行界面: python src/cli/legal_bot_cli.py")
print("2. Web界面: streamlit run src/web/legal_bot_web.py")
print("3. API服务: python src/api/legal_bot_api.py")
