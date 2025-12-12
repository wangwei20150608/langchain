import os
from dotenv import load_dotenv
import requests
import json
from src.rag.retrieval_strategy import AdvancedRetrievalStrategy
from src.rag.prompt_templates import LegalPromptTemplates

# 加载环境变量
load_dotenv(dotenv_path='config/.env')

class LegalRAG:
    """
    法律检索增强生成（RAG）系统，结合向量数据库和大语言模型提供法律问答服务
    """
    
    def __init__(self, vector_store, temperature=0.1):
        """
        初始化RAG系统
        
        Args:
            vector_store: 向量数据库实例
            temperature: 生成回答的温度参数
        """
        self.vector_store = vector_store
        
        # 初始化高级检索策略
        self.retrieval_strategy = AdvancedRetrievalStrategy(vector_store)
        
        # 初始化提示词模板
        self.prompt_templates = LegalPromptTemplates()
        
        # 固定使用千问模型
        self.provider = "qwen"
        self.temperature = temperature
        
        # 加载千问模型配置
        self.model_name = os.getenv("QWEN_MODEL_NAME", "qwen-turbo")
        self.api_key = os.getenv("QWEN_API_KEY")
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        
        # 验证必要的配置
        if not self.api_key:
            raise ValueError("请设置QWEN_API_KEY环境变量")
        
        # 定义系统提示词
        self.system_prompt = """
        你是一位专业的法律顾问，需要基于提供的法律文档内容，准确回答用户的法律问题。
        
        回答要求：
        1. 严格基于提供的法律文档内容，不要添加自己的猜测或外部信息
        2. 保持回答专业、准确、清晰
        3. 如果提供的文档中没有相关信息，明确说明无法回答
        4. 引用相关法律条款或规定
        5. 避免使用过于复杂的法律术语，尽量通俗易懂
        
        注意：本回答仅作为参考，不能替代专业法律顾问的意见。
        """
    
    def retrieve_relevant_docs(self, query, n_results=5):
        """
        从向量数据库中检索与查询相关的法律文档
        
        Args:
            query: 用户查询
            n_results: 返回结果数量
            
        Returns:
            相关文档列表
        """
        return self.retrieval_strategy.retrieve(query, n_results=n_results)
    
    def build_prompt(self, query, relevant_docs):
        """
        构建包含查询和相关文档的提示词
        
        Args:
            query: 用户查询
            relevant_docs: 相关文档列表
            
        Returns:
            完整的提示词
        """
        # 简单的领域检测
        domain = "default"
        if "合同" in query or "协议" in query:
            domain = "contract"
        elif "刑事" in query or "犯罪" in query:
            domain = "criminal"
        elif "民事" in query or "纠纷" in query:
            domain = "civil"
        
        return self.prompt_templates.build_prompt(query, relevant_docs, domain)
    
    # 移除其他模型调用方法，只保留千问模型
    
    def call_qwen(self, full_prompt):
        """
        调用字节跳动千问API
        
        Args:
            full_prompt: 完整提示词
            
        Returns:
            模型生成的回答
        """
        import time
        
        # 记录开始时间
        start_time = time.time()
        print(f"[大模型调用] 开始调用千问API，提示词长度: {len(full_prompt)}字符")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model_name,
            "input": {
                "prompt": full_prompt
            },
            "parameters": {
                "temperature": self.temperature,
                "max_new_tokens": 500,  # 减少生成令牌数量
                "top_p": 0.8,  # 增加top_p以加快生成
                "top_k": 50,  # 增加top_k以加快生成
                "repetition_penalty": 1.0  # 禁用重复惩罚以加快生成
            }
        }
        
        # 使用更快的超时设置
        timeout = 10  # 10秒超时
        try:
            # 禁用代理以确保连接正常
            proxies = {"http": None, "https": None}
            response = requests.post(self.api_url, headers=headers, json=payload, proxies=proxies, timeout=timeout)
            result = response.json()
            answer = result["output"]["text"] if "output" in result and "text" in result["output"] else ""
            
            # 记录结束时间和耗时
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"[大模型调用] 千问API调用完成，耗时: {elapsed_time:.4f}秒，回答长度: {len(answer)}字符")
            
            return answer
        except requests.Timeout:
            # 记录错误耗时
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"[大模型调用] 千问API调用失败，耗时: {elapsed_time:.4f}秒，错误: 请求超时")
            return "抱歉，请求超时，请稍后重试"
        except Exception as e:
            # 记录错误耗时
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"[大模型调用] 千问API调用失败，耗时: {elapsed_time:.4f}秒，错误: {str(e)}")
            return f"请求失败: {str(e)}"
    

    

    
    def generate_answer(self, query):
        """
        生成回答，结合检索和生成
        
        Args:
            query: 用户查询
            
        Returns:
            生成的回答和相关文档信息
        """
        import time
        
        # 记录总开始时间
        total_start_time = time.time()
        print(f"[生成回答] 开始处理查询: {query}")
        
        # 1. 检索相关文档
        retrieval_start = time.time()
        relevant_docs = self.retrieve_relevant_docs(query)
        retrieval_end = time.time()
        retrieval_time = retrieval_end - retrieval_start
        print(f"[生成回答] 文档检索完成，耗时: {retrieval_time:.4f}秒，检索到 {len(relevant_docs)} 个相关文档")
        
        
        # 3. 构建提示词（非mock模式）
        prompt_start = time.time()
        prompt = self.build_prompt(query, relevant_docs)
        prompt_end = time.time()
        prompt_time = prompt_end - prompt_start
        print(f"[生成回答] 提示词构建完成，耗时: {prompt_time:.4f}秒，提示词长度: {len(prompt)}字符")
        
        # 4. 调用千问模型生成回答
        try:
            # 构建完整的提示词
            full_prompt = f"{self.system_prompt}\n\n{prompt}"
            
            # 直接调用千问模型API
            answer = self.call_qwen(full_prompt)
            
            if not answer:
                raise ValueError(f"{self.provider} API返回空响应")
            
            # 5. 处理回答和相关文档
            sources = []
            for doc in relevant_docs:
                sources.append({
                    "source": doc['metadata']['source'],
                    "content": doc['page_content'][:200] + "...",
                    "relevance": 1 - doc['distance']  # 将距离转换为相关性分数
                })
            
            # 记录总结束时间
            total_end_time = time.time()
            total_time = total_end_time - total_start_time
            print(f"[生成回答] 完整回答生成完成，总耗时: {total_time:.4f}秒")
            
            return {
                "answer": answer,
                "sources": sources,
                "query": query
            }
            
        except Exception as e:
            print(f"生成回答时出错: {e}")
            return {
                "answer": f"抱歉，生成回答时出现错误: {str(e)}",
                "sources": [],
                "query": query
            }
