# RAG系统优化建议

## 1. 概述

当前RAG系统已经实现了基本功能，但在检索准确性、响应速度和用户体验方面还有很大的优化空间。本文档将详细介绍RAG系统的优化方向和具体实现方案。

## 2. 优化方向

### 2.1 嵌入模型优化

**当前问题**：
- 使用基于哈希的简单嵌入方法（SimpleLocalEmbeddingFunction）
- 向量维度只有32维，表达能力有限
- 检索准确性较低

**优化方案**：
- 使用专业的文本嵌入模型
- 支持多种嵌入模型选择
- 优化嵌入计算性能

**实现代码**：
```python
# src/vectorstores/embedding_manager.py
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingManager:
    """
    嵌入模型管理器，支持多种嵌入模型
    """
    
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """
        初始化嵌入模型
        
        Args:
            model_name: 嵌入模型名称
        """
        try:
            self.model = SentenceTransformer(model_name)
            print(f"✅ 成功加载嵌入模型: {model_name}")
            self.model_name = model_name
        except Exception as e:
            print(f"加载嵌入模型失败: {e}")
            # 回退到简单嵌入方法
            self.use_simple_embedding = True
            print("📌 使用简单本地嵌入方法作为回退")
        else:
            self.use_simple_embedding = False
    
    def get_embedding(self, text):
        """
        获取文本的嵌入向量
        
        Args:
            text: 要嵌入的文本
            
        Returns:
            嵌入向量
        """
        if self.use_simple_embedding:
            return self._simple_embedding(text)
        
        try:
            return self.model.encode(text).tolist()
        except Exception as e:
            print(f"嵌入计算失败: {e}")
            return self._simple_embedding(text)
    
    def get_embeddings(self, texts):
        """
        批量获取文本的嵌入向量
        
        Args:
            texts: 要嵌入的文本列表
            
        Returns:
            嵌入向量列表
        """
        if self.use_simple_embedding:
            return [self._simple_embedding(text) for text in texts]
        
        try:
            return self.model.encode(texts).tolist()
        except Exception as e:
            print(f"批量嵌入计算失败: {e}")
            return [self._simple_embedding(text) for text in texts]
    
    def _simple_embedding(self, text):
        """
        简单的哈希嵌入方法，作为回退
        
        Args:
            text: 要嵌入的文本
            
        Returns:
            32维嵌入向量
        """
        import hashlib
        hash_value = hashlib.sha256(text.encode('utf-8')).hexdigest()
        vector = np.array([int(hash_value[i:i+2], 16) for i in range(0, 64, 2)], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()
```

### 2.2 文本分割优化

**当前问题**：
- 使用固定大小的文本分割（chunk_size=1000）
- 没有考虑法律文本的结构特点（如章节、条款等）
- 可能导致语义不完整的分割

**优化方案**：
- 使用语义感知的文本分割
- 考虑法律文本的结构特点
- 支持动态调整分割策略

**实现代码**：
```python
# src/splitters/legal_text_splitter.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
import re

class LegalTextSplitter:
    """
    法律文本分割器，考虑法律文本的结构特点
    """
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        初始化法律文本分割器
        
        Args:
            chunk_size: 每个块的最大大小
            chunk_overlap: 块之间的重叠大小
        """
        # 法律文本特有的分隔符
        legal_separators = [
            "\n\n第[一二三四五六七八九十百千]+条",  # 中文条款
            "\n\n第[0-9]+条",  # 数字条款
            "\n\n第[一二三四五六七八九十百千]+章",  # 中文章节
            "\n\n第[0-9]+章",  # 数字章节
            "\n\n[一二三四五六七八九十百千]+、",  # 中文列表
            "\n\n[0-9]+\.",  # 数字列表
            "\n\n",  # 空行
            "\n",  # 换行
            " ",  # 空格
            "",  # 空字符串
        ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=legal_separators
        )
    
    def split_documents(self, documents):
        """
        分割文档列表
        
        Args:
            documents: 文档对象列表
            
        Returns:
            分割后的文档块列表
        """
        return self.splitter.split_documents(documents)
    
    def split_text(self, text):
        """
        分割单段文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        return self.splitter.split_text(text)
    
    def enhance_metadata(self, document_chunks, original_metadata=None):
        """
        增强文档块的元数据
        
        Args:
            document_chunks: 分割后的文档块列表
            original_metadata: 原始文档的元数据
            
        Returns:
            增强后的文档块列表
        """
        for chunk in document_chunks:
            # 提取条款信息
            clause_match = re.search(r'(第[一二三四五六七八九十百千0-9]+条)', chunk.page_content)
            if clause_match:
                chunk.metadata['clause'] = clause_match.group(1)
            
            # 提取章节信息
            chapter_match = re.search(r'(第[一二三四五六七八九十百千0-9]+章)', chunk.page_content)
            if chapter_match:
                chunk.metadata['chapter'] = chapter_match.group(1)
            
            # 添加原始元数据
            if original_metadata:
                for key, value in original_metadata.items():
                    if key not in chunk.metadata:
                        chunk.metadata[key] = value
        
        return document_chunks
```

### 2.3 检索策略优化

**当前问题**：
- 只使用简单的相似度检索
- 没有考虑文档的重要性、时效性等因素
- 没有实现重排序机制

**优化方案**：
- 实现混合检索策略（关键词+语义）
- 添加元数据过滤
- 实现重排序机制
- 支持检索扩展

**实现代码**：
```python
# src/rag/retrieval_strategy.py
from typing import List, Dict, Any
import re

class AdvancedRetrievalStrategy:
    """
    高级检索策略，结合多种检索方法
    """
    
    def __init__(self, vector_store, keyword_weight=0.3):
        """
        初始化检索策略
        
        Args:
            vector_store: 向量数据库实例
            keyword_weight: 关键词检索的权重（0-1之间）
        """
        self.vector_store = vector_store
        self.keyword_weight = keyword_weight
    
    def retrieve(self, query: str, n_results: int = 5, filters: Dict[str, Any] = None) -> List[Dict]:
        """
        高级检索方法
        
        Args:
            query: 用户查询
            n_results: 返回结果数量
            filters: 过滤条件
            
        Returns:
            相关文档列表
        """
        # 1. 语义检索
        semantic_results = self.vector_store.query(query, n_results=n_results * 2)
        
        # 2. 关键词检索
        keyword_results = self._keyword_retrieval(query, n_results=n_results * 2)
        
        # 3. 结果融合与重排序
        merged_results = self._merge_and_rerank(
            semantic_results, keyword_results, query, n_results
        )
        
        # 4. 应用过滤条件
        if filters:
            merged_results = self._apply_filters(merged_results, filters)
        
        return merged_results[:n_results]
    
    def _keyword_retrieval(self, query: str, n_results: int = 5) -> List[Dict]:
        """
        关键词检索
        
        Args:
            query: 用户查询
            n_results: 返回结果数量
            
        Returns:
            相关文档列表
        """
        # 提取关键词
        keywords = self._extract_keywords(query)
        if not keywords:
            return []
        
        # 简单的关键词匹配（实际应用中可以更复杂）
        keyword_results = []
        
        # 这里需要向量数据库支持关键词查询，或者通过全量匹配实现
        # 由于当前向量数据库不支持，我们先返回空列表
        return keyword_results
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        提取查询中的关键词
        
        Args:
            query: 用户查询
            
        Returns:
            关键词列表
        """
        # 使用简单的关键词提取方法
        import jieba
        try:
            keywords = jieba.analyse.extract_tags(query, topK=10)
            return keywords
        except Exception:
            # 如果jieba不可用，使用简单的方法
            return re.findall(r'[\u4e00-\u9fa5]+', query)
    
    def _merge_and_rerank(self, semantic_results: List[Dict], keyword_results: List[Dict], 
                         query: str, n_results: int) -> List[Dict]:
        """
        融合语义检索和关键词检索结果，并进行重排序
        
        Args:
            semantic_results: 语义检索结果
            keyword_results: 关键词检索结果
            query: 用户查询
            n_results: 返回结果数量
            
        Returns:
            重排序后的结果
        """
        # 创建文档ID到结果的映射
        doc_map = {}
        
        # 添加语义检索结果
        for i, doc in enumerate(semantic_results):
            doc_id = doc['metadata'].get('source', '') + '_' + str(hash(doc['page_content']))
            doc_map[doc_id] = {
                'doc': doc,
                'semantic_score': 1.0 / (i + 1),  # 排名越高，分数越高
                'keyword_score': 0.0
            }
        
        # 添加关键词检索结果
        for i, doc in enumerate(keyword_results):
            doc_id = doc['metadata'].get('source', '') + '_' + str(hash(doc['page_content']))
            if doc_id in doc_map:
                doc_map[doc_id]['keyword_score'] = 1.0 / (i + 1)
            else:
                doc_map[doc_id] = {
                    'doc': doc,
                    'semantic_score': 0.0,
                    'keyword_score': 1.0 / (i + 1)
                }
        
        # 计算综合分数并排序
        for doc_id, item in doc_map.items():
            total_score = (1 - self.keyword_weight) * item['semantic_score'] + 
                         self.keyword_weight * item['keyword_score']
            # 添加距离归一化分数
            if 'distance' in item['doc']:
                total_score += (1 - item['doc']['distance']) * 0.5
            doc_map[doc_id]['total_score'] = total_score
        
        # 按综合分数排序
        sorted_items = sorted(doc_map.values(), key=lambda x: x['total_score'], reverse=True)
        
        return [item['doc'] for item in sorted_items]
    
    def _apply_filters(self, results: List[Dict], filters: Dict[str, Any]) -> List[Dict]:
        """
        应用过滤条件
        
        Args:
            results: 检索结果
            filters: 过滤条件
            
        Returns:
            过滤后的结果
        """
        filtered = []
        for doc in results:
            match = True
            for key, value in filters.items():
                if key not in doc['metadata'] or doc['metadata'][key] != value:
                    match = False
                    break
            if match:
                filtered.append(doc)
        return filtered
```

### 2.4 提示词优化

**当前问题**：
- 提示词相对简单
- 没有充分利用法律领域的专业知识
- 回答格式不够规范

**优化方案**：
- 优化系统提示词，使其更加专业
- 为不同类型的法律问题提供特定的提示词模板
- 优化上下文组织方式

**实现代码**：
```python
# src/rag/prompt_templates.py
from typing import List, Dict

class LegalPromptTemplates:
    """
    法律提示词模板管理
    """
    
    def __init__(self):
        """
        初始化提示词模板
        """
        self.system_prompts = {
            "default": self._get_default_system_prompt(),
            "contract": self._get_contract_system_prompt(),
            "criminal": self._get_criminal_system_prompt(),
            "civil": self._get_civil_system_prompt()
        }
    
    def get_system_prompt(self, domain: str = "default") -> str:
        """
        获取系统提示词
        
        Args:
            domain: 法律领域
            
        Returns:
            系统提示词
        """
        return self.system_prompts.get(domain, self.system_prompts["default"])
    
    def build_prompt(self, query: str, relevant_docs: List[Dict], domain: str = "default") -> str:
        """
        构建完整的提示词
        
        Args:
            query: 用户查询
            relevant_docs: 相关文档列表
            domain: 法律领域
            
        Returns:
            完整的提示词
        """
        system_prompt = self.get_system_prompt(domain)
        context = self._build_context(relevant_docs)
        
        user_prompt = f"""
        【用户问题】
        {query}
        
        【相关法律依据】
        {context}
        
        【回答要求】
        1. 严格基于提供的法律依据进行回答
        2. 引用具体的法律条款（如：根据《xxx法》第xx条）
        3. 保持回答专业、准确、清晰
        4. 避免使用过于复杂的法律术语，尽量通俗易懂
        5. 如果提供的依据不足以回答问题，请明确说明
        """
        
        return system_prompt + user_prompt
    
    def _build_context(self, relevant_docs: List[Dict]) -> str:
        """
        构建上下文信息
        
        Args:
            relevant_docs: 相关文档列表
            
        Returns:
            格式化的上下文信息
        """
        if not relevant_docs:
            return "无相关法律依据"
        
        context = ""
        for i, doc in enumerate(relevant_docs):
            source = doc['metadata'].get('source', f"文档{i+1}")
            clause = doc['metadata'].get('clause', '')
            chapter = doc['metadata'].get('chapter', '')
            
            context += f"\n=== 法律依据 {i+1} ===\n"
            if source:
                context += f"来源：{source}\n"
            if chapter:
                context += f"章节：{chapter}\n"
            if clause:
                context += f"条款：{clause}\n"
            context += f"内容：{doc['page_content']}\n"
        
        return context
    
    def _get_default_system_prompt(self) -> str:
        """
        默认系统提示词
        """
        return """
        你是一位专业的法律顾问，具有深厚的法律知识和丰富的实践经验。
        你的任务是基于用户提供的法律依据，准确回答用户的法律问题。
        
        核心要求：
        1. 绝对不能编造法律条款或法律依据
        2. 严格基于提供的法律依据进行回答
        3. 引用具体的法律条款（如：根据《xxx法》第xx条）
        4. 保持回答专业、准确、清晰
        5. 避免使用过于复杂的法律术语，尽量通俗易懂
        6. 如果提供的依据不足以回答问题，请明确说明："根据提供的法律依据，无法回答该问题"
        7. 回答结束时必须添加免责声明
        
        免责声明：
        本回答仅作为法律知识的参考，不能替代专业律师的正式法律意见。
        在实际法律事务中，请咨询专业律师以获取准确的法律建议。
        """
    
    def _get_contract_system_prompt(self) -> str:
        """
        合同法律领域的系统提示词
        """
        return """
        你是一位专业的合同法律师，精通各类合同法律事务。
        你的任务是基于用户提供的法律依据，准确回答用户的合同法律问题。
        
        核心要求：
        1. 绝对不能编造法律条款或法律依据
        2. 严格基于提供的法律依据进行回答
        3. 重点分析合同的成立、生效、履行、变更、解除等方面
        4. 引用具体的法律条款（如：根据《民法典》合同编第xx条）
        5. 保持回答专业、准确、清晰
        6. 避免使用过于复杂的法律术语，尽量通俗易懂
        7. 如果提供的依据不足以回答问题，请明确说明："根据提供的法律依据，无法回答该问题"
        8. 回答结束时必须添加免责声明
        
        免责声明：
        本回答仅作为法律知识的参考，不能替代专业律师的正式法律意见。
        在实际法律事务中，请咨询专业律师以获取准确的法律建议。
        """
    
    def _get_criminal_system_prompt(self) -> str:
        """
        刑事法律领域的系统提示词
        """
        return """
        你是一位专业的刑事辩护律师，精通刑事法律事务。
        你的任务是基于用户提供的法律依据，准确回答用户的刑事法律问题。
        
        核心要求：
        1. 绝对不能编造法律条款或法律依据
        2. 严格基于提供的法律依据进行回答
        3. 重点分析犯罪构成、量刑标准、诉讼程序等方面
        4. 引用具体的法律条款（如：根据《刑法》第xx条）
        5. 保持回答专业、准确、清晰
        6. 避免使用过于复杂的法律术语，尽量通俗易懂
        7. 如果提供的依据不足以回答问题，请明确说明："根据提供的法律依据，无法回答该问题"
        8. 回答结束时必须添加免责声明
        
        免责声明：
        本回答仅作为法律知识的参考，不能替代专业律师的正式法律意见。
        在实际法律事务中，请咨询专业律师以获取准确的法律建议。
        """
    
    def _get_civil_system_prompt(self) -> str:
        """
        民事法律领域的系统提示词
        """
        return """
        你是一位专业的民事律师，精通各类民事法律事务。
        你的任务是基于用户提供的法律依据，准确回答用户的民事法律问题。
        
        核心要求：
        1. 绝对不能编造法律条款或法律依据
        2. 严格基于提供的法律依据进行回答
        3. 重点分析民事权利、义务、责任等方面
        4. 引用具体的法律条款（如：根据《民法典》第xx条）
        5. 保持回答专业、准确、清晰
        6. 避免使用过于复杂的法律术语，尽量通俗易懂
        7. 如果提供的依据不足以回答问题，请明确说明："根据提供的法律依据，无法回答该问题"
        8. 回答结束时必须添加免责声明
        
        免责声明：
        本回答仅作为法律知识的参考，不能替代专业律师的正式法律意见。
        在实际法律事务中，请咨询专业律师以获取准确的法律建议。
        """
```

### 2.5 文档处理优化

**当前问题**：
- 文档处理相对简单
- 元数据提取不充分
- 没有文档分类和索引

**优化方案**：
- 增强元数据提取
- 实现文档分类
- 构建文档索引

**实现代码**：
```python
# src/loaders/enhanced_document_loader.py
from langchain.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from .document_loader import DocumentLoader
from src.splitters.legal_text_splitter import LegalTextSplitter

class EnhancedDocumentLoader:
    """
    增强的文档加载器，支持更多功能
    """
    
    def __init__(self):
        """
        初始化增强文档加载器
        """
        self.loader = DocumentLoader()
        self.splitter = LegalTextSplitter()
    
    def load_and_process(self, file_path: str) -> list:
        """
        加载并处理文档
        
        Args:
            file_path: 文件路径
            
        Returns:
            处理后的文档块列表
        """
        # 1. 加载原始文档
        documents = self.loader.load_document(file_path)
        if not documents:
            return []
        
        # 2. 分割文档
        document_chunks = self.splitter.split_documents(documents)
        
        # 3. 增强元数据
        original_metadata = documents[0].metadata if documents else {}
        enhanced_chunks = self.splitter.enhance_metadata(document_chunks, original_metadata)
        
        # 4. 添加文档类型信息
        file_ext = file_path.split('.')[-1].lower()
        for chunk in enhanced_chunks:
            chunk.metadata['file_type'] = file_ext
            chunk.metadata['file_path'] = file_path
        
        return enhanced_chunks
    
    def classify_document(self, document_content: str) -> str:
        """
        文档分类
        
        Args:
            document_content: 文档内容
            
        Returns:
            文档类型
        """
        # 简单的文档分类逻辑，可以根据实际需求扩展
        import re
        
        # 检查是否为合同
        if re.search(r'(合同|协议|契约)', document_content) and 
           re.search(r'(甲方|乙方|当事人|条款)', document_content):
            return "contract"
        
        # 检查是否为法律条文
        if re.search(r'(法|条例|规定|办法|细则)', document_content) and 
           re.search(r'(第[0-9]+条|第一章|第一条)', document_content):
            return "law"
        
        # 检查是否为判决书
        if re.search(r'(判决|裁定|法院|原告|被告)', document_content) and 
           re.search(r'(案号|审理|判决如下)', document_content):
            return "judgment"
        
        return "general"
```

## 3. 综合优化方案

### 3.1 更新向量数据库

```python
# 修改 src/vectorstores/chroma_db.py，集成新的嵌入管理器
from src.vectorstores.embedding_manager import EmbeddingManager

# 在 LegalVectorStore 类的 __init__ 方法中替换嵌入函数
self.embedding_manager = EmbeddingManager()

# 创建一个使用嵌入管理器的嵌入函数
class CustomEmbeddingFunction:
    def __init__(self, embedding_manager):
        self.embedding_manager = embedding_manager
    
    def __call__(self, input):
        return self.embedding_manager.get_embeddings(input)

# 使用自定义嵌入函数
self.embedding_function = CustomEmbeddingFunction(self.embedding_manager)
```

### 3.2 更新RAG系统

```python
# 修改 src/rag/legal_rag.py，集成新的检索策略和提示词模板
from src.rag.retrieval_strategy import AdvancedRetrievalStrategy
from src.rag.prompt_templates import LegalPromptTemplates

# 在 LegalRAG 类的 __init__ 方法中添加
self.retrieval_strategy = AdvancedRetrievalStrategy(vector_store)
self.prompt_templates = LegalPromptTemplates()

# 更新 retrieve_relevant_docs 方法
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

# 更新 build_prompt 方法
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
```

## 4. 性能优化

### 4.1 缓存机制

```python
# src/utils/cache.py
import time
from functools import lru_cache
from typing import Dict, Any

class QueryCache:
    """
    查询缓存
    """
    
    def __init__(self, cache_size: int = 100, cache_ttl: int = 3600):
        """
        初始化查询缓存
        
        Args:
            cache_size: 缓存大小
            cache_ttl: 缓存过期时间（秒）
        """
        self.cache = {}
        self.cache_size = cache_size
        self.cache_ttl = cache_ttl
    
    def get(self, key: str) -> Any:
        """
        获取缓存
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在或已过期则返回None
        """
        if key not in self.cache:
            return None
        
        value, timestamp = self.cache[key]
        if time.time() - timestamp > self.cache_ttl:
            del self.cache[key]
            return None
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        设置缓存
        
        Args:
            key: 缓存键
            value: 缓存值
        """
        # 如果缓存已满，删除最旧的缓存
        if len(self.cache) >= self.cache_size:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
        
        self.cache[key] = (value, time.time())
    
    def clear(self) -> None:
        """
        清空缓存
        """
        self.cache.clear()
```

### 4.2 异步处理

```python
# src/api/async_legal_bot_api.py
import asyncio
from fastapi import FastAPI, BackgroundTasks

# 使用异步处理提高性能
@app.post("/async/query", response_model=QueryResponse)
async def async_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    异步查询接口
    """
    # 可以在这里实现异步处理逻辑
    pass
```

## 5. 监控和日志优化

**当前问题**：
- 监控和日志功能不足
- 无法追踪系统性能

**优化方案**：
- 添加详细日志
- 实现性能监控
- 添加错误追踪

**实现代码**：
```python
# src/utils/logger.py
import logging
import time
import functools

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rag_system.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('RAGSystem')

def log_performance(func):
    """
    性能监控装饰器
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.info(f"Function {func.__name__} took {end_time - start_time:.4f} seconds to execute")
        return result
    return wrapper

def log_error(func):
    """
    错误追踪装饰器
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in function {func.__name__}: {e}", exc_info=True)
            raise
    return wrapper
```

## 6. 总结

通过以上优化，可以显著提升RAG系统的性能和用户体验：

1. **准确性提升**：使用专业嵌入模型和高级检索策略
2. **响应速度提升**：优化文本分割和缓存机制
3. **用户体验提升**：优化提示词和回答格式
4. **可维护性提升**：模块化设计和详细日志

建议按照优先级逐步实施这些优化，先从嵌入模型和检索策略开始，然后再进行其他优化。