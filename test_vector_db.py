#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量数据库初始化测试脚本
用于测试向量数据库的初始化功能，验证网络连接和代理配置是否正常工作
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_vector_db_init():
    """测试向量数据库初始化"""
    print("开始测试向量数据库初始化...")
    
    try:
        from src.vectorstores.chroma_db import LegalVectorStore
        
        # 初始化向量数据库
        vector_store = LegalVectorStore()
        
        print("✅ 向量数据库初始化成功！")
        print(f"  - 持久化目录: {vector_store.persist_directory}")
        print(f"  - 集合名称: {vector_store.collection_name}")
        
        # 检查集合信息
        collection_info = vector_store.collection.count()
        print(f"  - 集合中文档数量: {collection_info}")
        
        print("\n🎉 所有测试通过！")
        return True
        
    except Exception as e:
        print(f"❌ 向量数据库初始化失败: {e}")
        print(f"\n详细错误信息: {type(e).__name__}: {e}")
        print("\n请检查以下几点:")
        print("1. 网络连接是否正常")
        print("2. 代理设置是否正确（如果需要）")
        print("3. 本地模型路径是否正确（如果设置了）")
        print("4. 环境变量配置是否正确")
        return False

if __name__ == "__main__":
    test_vector_db_init()
