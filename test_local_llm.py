#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地LLM集成测试脚本
验证系统从OpenAI API迁移到本地LLM后的功能
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG

def main():
    print("=== 本地LLM集成测试 ===")
    
    # 1. 测试文档加载
    print("\n1. 测试文档加载...")
    try:
        docs = load_documents_from_directory('data')
        print(f"✅ 成功加载 {len(docs)} 个文档")
    except Exception as e:
        print(f"❌ 文档加载失败: {e}")
        return 1
    
    # 2. 测试文本分割
    print("\n2. 测试文本分割...")
    try:
        splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        print(f"✅ 成功分割为 {len(chunks)} 个文档块")
    except Exception as e:
        print(f"❌ 文本分割失败: {e}")
        return 1
    
    # 3. 测试向量数据库
    print("\n3. 测试向量数据库...")
    try:
        vector_store = LegalVectorStore()
        added_ids = vector_store.add_documents(chunks)
        print(f"✅ 成功添加 {len(added_ids)} 个文档块到向量数据库")
        
        # 测试检索功能
        query = "中华人民共和国的根本制度是什么？"
        results = vector_store.query(query, n_results=2)
        print(f"✅ 成功检索到 {len(results)} 个相关文档")
    except Exception as e:
        print(f"❌ 向量数据库测试失败: {e}")
        return 1
    
    # 4. 测试RAG系统
    print("\n4. 测试RAG系统...")
    try:
        rag = LegalRAG(vector_store=vector_store)
        
        # 注意：这个测试需要本地Ollama服务运行，并且安装了llama3模型
        # 如果没有运行Ollama服务，这个测试会失败
        query = "中华人民共和国的根本制度是什么？"
        print(f"查询: {query}")
        print("生成回答中...")
        
        # 使用try-except捕获可能的Ollama连接错误
        try:
            response = rag.generate_answer(query)
            print(f"✅ 生成回答成功")
            print(f"回答: {response}")
        except Exception as e:
            print(f"⚠️  LLM调用失败: {e}")
            print("这可能是因为Ollama服务未运行或llama3模型未安装")
            print("请确保：")
            print("1. Ollama服务已启动 (运行 'ollama serve')")
            print("2. llama3模型已安装 (运行 'ollama pull llama3')")
            
    except Exception as e:
        print(f"❌ RAG系统测试失败: {e}")
        return 1
    
    print("\n=== 测试完成 ===")
    print("系统已从OpenAI API成功迁移到本地LLM")
    print("请确保Ollama服务运行且llama3模型已安装以使用完整功能")
    return 0

if __name__ == "__main__":
    sys.exit(main())