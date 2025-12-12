from typing import List, Dict, Any
import re
from functools import lru_cache

class AdvancedRetrievalStrategy:
    """
    高级检索策略，结合多种检索方法
    """
    
    def __init__(self, vector_store, keyword_weight=0.3, cache_size=128):
        """
        初始化检索策略
        
        Args:
            vector_store: 向量数据库实例
            keyword_weight: 关键词检索的权重（0-1之间）
            cache_size: 缓存大小
        """
        self.vector_store = vector_store
        self.keyword_weight = keyword_weight
        # 使用lru_cache缓存检索结果
        self._cached_retrieve = lru_cache(maxsize=cache_size)(self._retrieve_impl)
    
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
        return self._cached_retrieve(query, n_results, filters)
    
    def _retrieve_impl(self, query: str, n_results: int = 5, filters: Dict[str, Any] = None) -> List[Dict]:
        """
        检索实现，供缓存使用
        
        Args:
            query: 用户查询
            n_results: 返回结果数量
            filters: 过滤条件
            
        Returns:
            相关文档列表
        """
        # 1. 语义检索 - 直接返回所需数量，减少不必要的计算
        semantic_results = self.vector_store.query(query, n_results=n_results)
        
        # 2. 应用过滤条件（如果有）
        if filters:
            semantic_results = self._apply_filters(semantic_results, filters)
        
        return semantic_results[:n_results]
    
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
        try:
            import jieba
            from jieba import analyse
            keywords = analyse.extract_tags(query, topK=10)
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
            total_score = (1 - self.keyword_weight) * item['semantic_score'] + self.keyword_weight * item['keyword_score']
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
