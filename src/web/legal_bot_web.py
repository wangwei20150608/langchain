import sys
import os
import time
import streamlit as st
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# 加载环境变量
load_dotenv(dotenv_path='config/.env')

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG
from src.knowledge_base.knowledge_base_manager import KnowledgeBaseManager

class LegalBotWeb:
    """
    法律智能问答机器人网页界面
    """
    
    def __init__(self):
        """
        初始化网页界面
        """
        self.rag_system = None
        self.vector_store = None
        self.kb_manager = KnowledgeBaseManager()
        
        # 设置页面标题和图标
        st.set_page_config(
            page_title="法律智能问答机器人",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # 设置页面样式
        st.markdown("""
            <style>
                .main-header {
                    text-align: center;
                    color: #1e40af;
                    margin-bottom: 2rem;
                }
                .sub-header {
                    color: #3b82f6;
                    margin-top: 1.5rem;
                    margin-bottom: 1rem;
                }
                .info-box {
                    background-color: #f0f9ff;
                    border-left: 4px solid #3b82f6;
                    padding: 1rem;
                    margin: 1rem 0;
                    border-radius: 0.5rem;
                }
                .source-box {
                    background-color: #f8fafc;
                    border: 1px solid #e2e8f0;
                    padding: 1rem;
                    margin: 0.5rem 0;
                    border-radius: 0.5rem;
                }
                .doc-card {
                    background-color: #ffffff;
                    border: 1px solid #e2e8f0;
                    padding: 1rem;
                    margin: 0.5rem 0;
                    border-radius: 0.5rem;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                }
            </style>
        """, unsafe_allow_html=True)
        
        # 初始化会话状态
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        if "rag_initialized" not in st.session_state:
            st.session_state.rag_initialized = False
        
        if "kb_documents" not in st.session_state:
            st.session_state.kb_documents = []
        
        if "kb_manager" not in st.session_state:
            st.session_state.kb_manager = self.kb_manager
        
        # 自动初始化RAG系统（如果尚未初始化）
        if not st.session_state.rag_initialized:
            with st.spinner("正在初始化法律智能问答机器人..."):
                self.initialize_rag_system()
    
    def check_ollama_availability(self):
        """
        检查Ollama服务是否可用
        
        Returns:
            bool: 如果Ollama服务可用返回True，否则返回False
        """
        try:
            import requests
            from src.rag.legal_rag import LegalRAG
            
            # 获取Ollama API URL
            import os
            api_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
            
            # 发送一个简单的请求检查服务是否可用
            response = requests.post(
                api_url,
                json={"model": "llama3", "prompt": "test", "stream": False, "max_tokens": 1},
                timeout=5
            )
            return response.status_code == 200
        except Exception as e:
            return False

    def initialize_rag_system(self):
        """
        初始化RAG系统
        """
        try:
            with st.spinner("正在初始化法律智能问答机器人..."):
                # 1. 加载法律文档
                st.write("📚 加载法律文档...")
                
                # 加载默认文档
                documents = load_documents_from_directory("data")
                
                # 加载知识库文档
                kb_documents = self.kb_manager.load_all_documents()
                documents.extend(kb_documents)
                
                total_docs = len(documents)
                st.write(f"✅ 成功加载 {total_docs} 个文档")
                if kb_documents:
                    st.write(f"   - 默认文档: {len(documents) - len(kb_documents)} 个")
                    st.write(f"   - 知识库文档: {len(kb_documents)} 个")
                
                # 2. 分割文档
                st.write("✂️  分割法律文档...")
                splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
                doc_chunks = splitter.split_documents(documents)
                st.write(f"✅ 成功分割为 {len(doc_chunks)} 个文档块")
                
                # 3. 创建向量数据库并添加文档
                st.write("💾 创建向量数据库并添加文档...")
                self.vector_store = LegalVectorStore()
                added_ids = self.vector_store.add_documents(doc_chunks)
                st.write(f"✅ 成功添加 {len(added_ids)} 个文档块")
                
                # 4. 初始化RAG系统（使用固定的千问模型）
                st.write("🤖 初始化RAG系统 (使用千问模型)...")
                self.rag_system = LegalRAG(self.vector_store)
                st.write("✅ 完成")
                
            # 将初始化状态和RAG实例存储到会话状态中
            st.session_state.rag_initialized = True
            st.session_state.llm_provider = "qwen"
            st.session_state.rag_system = self.rag_system
            st.session_state.vector_store = self.vector_store
            return True
            
        except Exception as e:
            # 更详细的错误处理
            error_msg = str(e)
            if "API key" in error_msg or "api_key" in error_msg:
                st.error("❌ API密钥配置错误！")
                st.info("请在 .env 文件中设置正确的QWEN_API_KEY")
            else:
                st.error(f"初始化失败: {e}")
            st.exception(e)
            return False
    
    def display_chat_history(self):
        """
        显示聊天历史
        """
        for i, msg in enumerate(st.session_state.messages):
            if msg["is_user"]:
                st.chat_message("user").write(msg["content"])
            else:
                st.chat_message("assistant").write(msg["content"])
    
    def process_query(self, query):
        """
        处理用户查询
        
        Args:
            query: 用户输入的查询
        """
        if not query.strip():
            return
        
        # 添加用户消息到会话状态
        st.session_state.messages.append({"content": query, "is_user": True})
        
        try:
            with st.spinner("正在思考..."):
                time.sleep(0.5)  # 添加一点延迟，让用户感觉机器人在思考
                
                # 检查RAG系统是否已经初始化
                if not st.session_state.get('rag_initialized') or not self.rag_system:
                    # 尝试从会话状态恢复RAG系统实例
                    if st.session_state.get('rag_system'):
                        self.rag_system = st.session_state.rag_system
                        self.vector_store = st.session_state.vector_store
                    else:
                        st.error("❌ RAG系统尚未初始化，请先点击左侧边栏的'初始化机器人'按钮")
                        return
                
                # 生成回答
                result = self.rag_system.generate_answer(query)
                
                # 添加机器人回答到会话状态
                st.session_state.messages.append({"content": result["answer"], "is_user": False})
                
                # 显示相关法律依据
                if result['sources']:
                    with st.expander("查看相关法律依据"):
                        for i, source in enumerate(result['sources']):
                            st.markdown(f"""
                                <div class="source-box">
                                    <strong>来源 {i+1}:</strong> {source['source']}<br>
                                    <strong>内容摘要:</strong> {source['content']}
                                </div>
                            """, unsafe_allow_html=True)
                            
        except Exception as e:
            st.error(f"处理查询时出错: {e}")
            st.exception(e)
    
    def run(self):
        """
        运行网页界面
        """
        # 从会话状态恢复RAG系统实例
        if st.session_state.get('rag_system') and not self.rag_system:
            self.rag_system = st.session_state.rag_system
            self.vector_store = st.session_state.vector_store
        
        # 页面标题
        st.markdown("<h1 class='main-header'>🤖 法律智能问答机器人</h1>", unsafe_allow_html=True)
        
        # 侧边栏
        with st.sidebar:
            st.markdown("<h3 class='sub-header'>关于</h3>", unsafe_allow_html=True)
            st.markdown("""
                我是您的专属法律顾问，可以为您解答关于宪法和合同法的法律问题。
            """
            )
            
            st.markdown("<h3 class='sub-header'>使用说明</h3>", unsafe_allow_html=True)
            st.markdown("""
                1. 输入您的法律问题
                2. 等待机器人生成回答
                3. 查看相关法律依据
            """
            )
            
            st.markdown("<h3 class='sub-header'>注意事项</h3>", unsafe_allow_html=True)
            st.markdown("""
                <div class='info-box'>
                    本回答仅作为参考，不能替代专业法律顾问的意见。
                </div>
            """, unsafe_allow_html=True)
            
            # 移除大模型选择设置，使用固定的千问模型
            st.markdown("<h3 class='sub-header'>大模型设置</h3>", unsafe_allow_html=True)
            st.markdown("<div class='info-box'><strong>当前使用:</strong> 千问大模型</div>", unsafe_allow_html=True)
            st.markdown("系统已配置为使用千问大模型进行法律问答。")
            
            # 知识库管理功能
            st.markdown("<h3 class='sub-header'>知识库管理</h3>", unsafe_allow_html=True)
            
            # 使用类中已初始化的知识库管理器实例
            kb_manager = self.kb_manager
            
            # 上传文档
            st.markdown("### 上传文档")
            uploaded_files = st.file_uploader("选择法律文档上传", accept_multiple_files=True, type=['txt', 'pdf', 'docx'])
            if uploaded_files:
                with st.spinner("正在上传文档..."):
                    for file in uploaded_files:
                        try:
                            kb_manager.add_document(file)
                            st.success(f"✅ 成功上传: {file.name}")
                        except Exception as e:
                            st.error(f"❌ 上传失败 {file.name}: {e}")
                st.rerun()
            
            # 查看文档列表
            st.markdown("### 已上传文档")
            documents = kb_manager.list_documents()
            if documents:
                for doc in documents:
                    with st.expander(f"📄 {doc['original_filename']}"):
                        st.write(f"**ID:** {doc['id']}")
                        st.write(f"**上传时间:** {doc['upload_time']}")
                        st.write(f"**大小:** {doc['size']} bytes")
                        if st.button(f"删除", key=f"delete_{doc['id']}"):
                            kb_manager.delete_document(doc['id'])
                            st.success(f"✅ 已删除: {doc['original_filename']}")
                            st.rerun()
            else:
                st.info("暂无上传的文档")
            
            # 显示知识库统计
            st.markdown("### 知识库统计")
            stats = kb_manager.get_statistics()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("文档总数", stats["total_documents"])
                st.metric("可用文档", stats["available_documents"])
            with col2:
                st.metric("总文件大小", f"{stats['total_size']} bytes")
                st.metric("索引状态", "已索引" if stats["indexed"] else "未索引")
            
            # 初始化按钮 - 设置为不显示在页面上
            # 通过会话状态控制自动初始化逻辑
            if not st.session_state.rag_initialized:
                # 不显示初始化按钮，使用自动初始化或其他方式
                pass
            else:
                # 显示当前使用的提供商
                st.markdown(f"<div class='info-box'><strong>当前使用:</strong> 千问大模型</div>", unsafe_allow_html=True)
                
                # 重新初始化按钮
                if st.button("重新初始化"):
                    st.session_state.rag_initialized = False
                    st.rerun()
        
        # 主内容区域
        if st.session_state.rag_initialized:
            # 用户输入
            if prompt := st.chat_input("请输入您的法律问题..."):
                self.process_query(prompt)
            
            # 显示聊天历史（放在输入处理之后，确保最新消息能立即显示）
            self.display_chat_history()
        else:
            st.info("请点击左侧边栏的'初始化机器人'按钮开始使用")

if __name__ == "__main__":
    web_app = LegalBotWeb()
    web_app.run()
