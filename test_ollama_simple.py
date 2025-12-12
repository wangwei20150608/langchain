#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试Ollama集成
"""

import os
import sys
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.rag.legal_rag import LegalRAG

# 加载环境变量
load_dotenv()

def test_ollama_simple():
    """
    简单测试Ollama集成
    """
    print("🚀 测试Ollama集成")
    print("=" * 50)
    
    try:
        # 直接测试RAG系统的提示词构建功能
        rag = LegalRAG(None, provider="ollama")
        
        # 测试系统提示词
        print(f"\n📝 系统提示词:")
        print(rag.system_prompt[:200] + "...")
        
        # 测试构建提示词
        test_query = "中华人民共和国的根本制度是什么？"
        test_docs = [
            {
                "page_content": "中华人民共和国是工人阶级领导的、以工农联盟为基础的人民民主专政的社会主义国家。社会主义制度是中华人民共和国的根本制度。禁止任何组织或者个人破坏社会主义制度。",
                "metadata": {"source": "中华人民共和国宪法", "distance": 0.1}
            }
        ]
        
        prompt = rag.build_prompt(test_query, test_docs)
        print(f"\n💬 测试查询: {test_query}")
        print(f"\n📄 构建的提示词:")
        print(prompt[:300] + "...")
        
        print("\n✅ Ollama集成测试成功！")
        return True
        
    except Exception as e:
        print(f"\n❌ Ollama集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_ollama_simple()
