#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试阿里千问API连接
"""

import os
import requests
from dotenv import load_dotenv

def test_qwen_api():
    """
    测试阿里千问API连接
    """
    # 加载环境变量
    load_dotenv(dotenv_path="./config/.env")
    
    # 获取配置
    api_key = os.getenv("QWEN_API_KEY")
    model_name = os.getenv("QWEN_MODEL_NAME", "qwen-turbo")
    
    print("测试阿里千问API连接...")
    print(f"API密钥: {'已配置' if api_key else '未配置'}")
    print(f"模型名称: {model_name}")
    
    if not api_key:
        print("错误: 未找到阿里千问API密钥")
        return False
    
    # 构建请求
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model_name,
        "input": {
            "prompt": "你好，我想测试一下阿里千问API的连接。请简单回复。"
        },
        "parameters": {
            "temperature": 0.1,
            "max_new_tokens": 50
        }
    }
    
    # 发送请求，禁用代理
    print("\n发送请求到阿里千问API...")
    try:
        proxies = {"http": None, "https": None}  # 禁用代理
        response = requests.post(url, headers=headers, json=payload, proxies=proxies)
        response.raise_for_status()  # 检查HTTP错误
        
        result = response.json()
        print(f"\nAPI响应状态码: {response.status_code}")
        print(f"API响应内容: {result}")
        
        if "output" in result and "text" in result["output"]:
            print(f"\n✅ 阿里千问API连接成功！")
            print(f"回答: {result['output']['text']}")
            return True
        else:
            print(f"\n❌ API返回格式错误")
            return False
            
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ HTTP错误: {e}")
        print(f"响应内容: {e.response.text}")
        return False
    except requests.exceptions.RequestException as e:
        print(f"\n❌ 请求错误: {e}")
        return False
    except Exception as e:
        print(f"\n❌ 其他错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_qwen_api()
