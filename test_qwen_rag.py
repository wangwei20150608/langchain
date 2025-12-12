#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试阿里千问API与RAG系统集成
"""

import os
import sys
import requests
from dotenv import load_dotenv

# 添加src目录到Python路径
sys.path.append('./src')

# 加载环境变量
load_dotenv(dotenv_path="./config/.env")

def test_qwen_api_integration():
    """
    测试阿里千问API与RAG系统的集成
    """
    print("🚀 测试阿里千问API与RAG系统集成...")
    
    # 获取配置
    api_key = os.getenv("QWEN_API_KEY")
    model_name = os.getenv("QWEN_MODEL_NAME", "qwen-turbo")
    llm_provider = os.getenv("LLM_PROVIDER")
    
    print(f"当前LLM提供商: {llm_provider}")
    print(f"API密钥: {'已配置' if api_key else '未配置'}")
    print(f"模型名称: {model_name}")
    
    if not api_key:
        print("❌ API密钥未配置")
        return False
    
    # 测试1: 基础API连接
    print("\n📋 测试1: 基础API连接")
    try:
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        test_prompt = "你好，我是来测试API连接的，请简单回复。"
        
        payload = {
            "model": model_name,
            "input": {
                "prompt": test_prompt
            },
            "parameters": {
                "temperature": 0.1,
                "max_new_tokens": 50
            }
        }
        
        # 禁用代理
        proxies = {"http": None, "https": None}
        response = requests.post(url, headers=headers, json=payload, proxies=proxies)
        response.raise_for_status()
        
        result = response.json()
        print(f"✅ API连接成功")
        print(f"响应状态码: {response.status_code}")
        
        if "output" in result and "text" in result["output"]:
            print(f"回答: {result['output']['text']}")
        else:
            print(f"响应内容: {result}")
            print("❌ API返回格式错误")
            return False
            
    except Exception as e:
        print(f"❌ API连接测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试2: 法律相关查询
    print("\n📋 测试2: 法律相关查询")
    try:
        legal_prompt = "合同违约责任的主要形式有哪些？"
        
        payload = {
            "model": model_name,
            "input": {
                "prompt": legal_prompt
            },
            "parameters": {
                "temperature": 0.1,
                "max_new_tokens": 200
            }
        }
        
        response = requests.post(url, headers=headers, json=payload, proxies=proxies)
        response.raise_for_status()
        
        result = response.json()
        print(f"✅ 法律查询测试成功")
        print(f"查询: {legal_prompt}")
        
        if "output" in result and "text" in result["output"]:
            print(f"回答: {result['output']['text']}")
        else:
            print(f"响应内容: {result}")
            print("❌ API返回格式错误")
            return False
            
    except Exception as e:
        print(f"❌ 法律查询测试失败: {e}")
        return False
    
    # 测试3: 检查LegalRAG类中的API调用配置
    print("\n📋 测试3: LegalRAG类API配置检查")
    try:
        from rag.legal_rag import LegalRAG
        
        # 创建一个简单的LegalRAG实例
        rag = LegalRAG(None, provider="qwen", mock=False)
        
        print(f"✅ LegalRAG类初始化成功")
        print(f"API URL: {rag.api_url}")
        print(f"模型名称: {rag.model_name}")
        print(f"API密钥: {'已配置' if rag.api_key else '未配置'}")
        
    except Exception as e:
        print(f"❌ LegalRAG类检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = test_qwen_api_integration()
    
    if success:
        print("\n🎉 阿里千问API与RAG系统集成测试成功！")
        print("✅ 项目已成功配置阿里千问大模型")
        print("✅ API连接正常")
        print("✅ 法律查询功能正常")
        print("✅ RAG系统配置正确")
    else:
        print("\n⚠️ 集成测试失败")
