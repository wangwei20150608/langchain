import sys
import os
import time
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# 加载环境变量
load_dotenv(dotenv_path='config/.env')

from src.loaders.simple_loader import load_documents_from_directory
from src.splitters.simple_splitter import SimpleTextSplitter
from src.vectorstores.chroma_db import LegalVectorStore
from src.rag.legal_rag import LegalRAG

class LegalBotCLI:
    """
    法律智能问答机器人命令行界面
    """
    
    def __init__(self):
        """
        初始化命令行界面
        """
        self.rag_system = None
        self.vector_store = None
        
        # 欢迎信息
        self.welcome_message = """
        =============================================
        👋 欢迎使用法律智能问答机器人
        =============================================
        
        我是您的专属法律顾问，可以为您解答关于宪法和合同法的法律问题。
        
        使用说明：
        - 直接输入您的法律问题，我会为您提供专业的法律解答
        - 输入 'exit' 或 'quit' 退出机器人
        - 输入 'clear' 清空屏幕
        - 输入 'help' 显示帮助信息
        
        注意：本回答仅作为参考，不能替代专业法律顾问的意见。
        =============================================
        """
        
        # 帮助信息
        self.help_message = """
        📋 帮助信息
        --------------------------------------------
        1. 输入法律问题：直接输入您的法律问题，如"什么是合同？"
        2. 退出机器人：输入 exit 或 quit
        3. 清空屏幕：输入 clear
        4. 显示帮助：输入 help
        --------------------------------------------
        """
    
    def clear_screen(self):
        """
        清空屏幕
        """
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def initialize_rag_system(self):
        """
        初始化RAG系统
        """
        print("\n🔄 正在初始化法律智能问答机器人...")
        
        try:
            # 1. 加载法律文档
            print("📚 加载法律文档...", end=" ")
            documents = load_documents_from_directory("data")
            print(f"✅ 成功加载 {len(documents)} 个文档")
            
            # 2. 分割文档
            print("✂️  分割法律文档...", end=" ")
            splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100)
            doc_chunks = splitter.split_documents(documents)
            print(f"✅ 成功分割为 {len(doc_chunks)} 个文档块")
            
            # 3. 创建向量数据库并添加文档
            print("💾 创建向量数据库并添加文档...", end=" ")
            self.vector_store = LegalVectorStore()
            added_ids = self.vector_store.add_documents(doc_chunks)
            print(f"✅ 成功添加 {len(added_ids)} 个文档块")
            
            # 4. 初始化RAG系统
            print("🤖 初始化RAG系统...", end=" ")
            self.rag_system = LegalRAG(self.vector_store)
            print("✅ 完成")
            
            print("\n✅ 法律智能问答机器人已就绪！")
            print("=============================================")
            
        except Exception as e:
            print(f"\n❌ 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    def process_query(self, query):
        """
        处理用户查询
        
        Args:
            query: 用户输入的查询
        """
        if not query.strip():
            return
        
        # 处理特殊命令
        if query.strip().lower() == 'exit' or query.strip().lower() == 'quit':
            print("\n👋 感谢使用法律智能问答机器人，再见！")
            sys.exit(0)
        elif query.strip().lower() == 'clear':
            self.clear_screen()
            print(self.welcome_message)
            return
        elif query.strip().lower() == 'help':
            print(self.help_message)
            return
        
        # 处理法律问题查询
        try:
            print("\n🤔 正在思考...")
            time.sleep(0.5)  # 添加一点延迟，让用户感觉机器人在思考
            
            # 生成回答
            result = self.rag_system.generate_answer(query)
            
            # 显示回答
            print("\n📝 回答:")
            print(result['answer'])
            
            # 显示相关法律依据
            if result['sources']:
                print("\n📚 相关法律依据:")
                for i, source in enumerate(result['sources']):
                    print(f"\n{chr(0x2705)} 来源 {i+1}:")
                    print(f"   文件: {source['source']}")
                    print(f"   内容摘要: {source['content']}")
            
        except Exception as e:
            print(f"\n❌ 处理查询时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self):
        """
        运行命令行界面
        """
        # 显示欢迎信息
        print(self.welcome_message)
        
        # 初始化RAG系统
        self.initialize_rag_system()
        
        # 主循环
        while True:
            try:
                query = input("\n💬 请输入您的法律问题 (输入 help 获取帮助): ")
                self.process_query(query)
            except KeyboardInterrupt:
                print("\n\n👋 感谢使用法律智能问答机器人，再见！")
                sys.exit(0)
            except EOFError:
                print("\n\n👋 感谢使用法律智能问答机器人，再见！")
                sys.exit(0)

if __name__ == "__main__":
    cli = LegalBotCLI()
    cli.run()
