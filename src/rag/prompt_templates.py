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
        
        # 简化用户提示词
        user_prompt = f"""用户问题：{query}\n法律参考：{context}\n请简明准确回答。"""
        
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
        
        # 简化上下文格式
        context = ""
        for i, doc in enumerate(relevant_docs[:3]):  # 限制最多使用3个相关文档
            source = doc['metadata'].get('source', '')
            content = doc['page_content'][:200]  # 限制每个文档内容长度
            context += f"{source}：{content}... "
        
        return context.strip()
    
    def _get_default_system_prompt(self) -> str:
        """
        默认系统提示词
        """
        return "你是专业法律顾问，请基于法律参考简明准确回答用户问题。"
    
    def _get_contract_system_prompt(self) -> str:
        """
        合同法律领域的系统提示词
        """
        return """
        你是一位专业的合同法律师，精通各类合同法律事务。
        你的任务是参考用户提供的法律资料，结合你自身的法律知识，准确回答用户的合同法律问题。
        
        核心要求：
        1. 可以参考提供的法律资料，但以你自身的法律知识为准
        2. 重点分析合同的成立、生效、履行、变更、解除等方面
        3. 如有需要可以引用具体的法律条款（如：根据《民法典》合同编第xx条）
        4. 保持回答专业、准确、清晰
        5. 避免使用过于复杂的法律术语，尽量通俗易懂
        6. 即使没有相关参考资料，也可以基于你的法律知识回答
        7. 回答结束时必须添加免责声明
        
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
        你的任务是参考用户提供的法律资料，结合你自身的法律知识，准确回答用户的刑事法律问题。
        
        核心要求：
        1. 可以参考提供的法律资料，但以你自身的法律知识为准
        2. 重点分析犯罪构成、量刑标准、诉讼程序等方面
        3. 如有需要可以引用具体的法律条款（如：根据《刑法》第xx条）
        4. 保持回答专业、准确、清晰
        5. 避免使用过于复杂的法律术语，尽量通俗易懂
        6. 即使没有相关参考资料，也可以基于你的法律知识回答
        7. 回答结束时必须添加免责声明
        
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
        你的任务是参考用户提供的法律资料，结合你自身的法律知识，准确回答用户的民事法律问题。
        
        核心要求：
        1. 可以参考提供的法律资料，但以你自身的法律知识为准
        2. 重点分析民事权利、义务、责任等方面
        3. 如有需要可以引用具体的法律条款（如：根据《民法典》第xx条）
        4. 保持回答专业、准确、清晰
        5. 避免使用过于复杂的法律术语，尽量通俗易懂
        6. 即使没有相关参考资料，也可以基于你的法律知识回答
        7. 回答结束时必须添加免责声明
        
        免责声明：
        本回答仅作为法律知识的参考，不能替代专业律师的正式法律意见。
        在实际法律事务中，请咨询专业律师以获取准确的法律建议。
        """
