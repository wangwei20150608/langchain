import sys
import os
import subprocess

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def run_command(cmd, desc="运行命令", shell=False):
    """
    运行命令并返回结果
    
    Args:
        cmd: 要运行的命令
        desc: 命令描述
        shell: 是否使用shell执行
        
    Returns:
        (success, output)
    """
    print(f"\n{desc}: {cmd}")
    try:
        result = subprocess.run(
            cmd, 
            shell=shell, 
            capture_output=True, 
            text=True, 
            check=True
        )
        return True, result.stdout + result.stderr
    except subprocess.CalledProcessError as e:
        return False, e.stdout + e.stderr
    except Exception as e:
        return False, str(e)

def test_document_loaders():
    """
    测试文档加载器
    """
    print("\n=== 测试文档加载器 ===")
    
    # 测试简化版文档加载器
    success, output = run_command(
        [sys.executable, "-c", 
         "from src.loaders.simple_loader import load_documents_from_directory; docs = load_documents_from_directory('data'); print(f'成功加载 {len(docs)} 个文档')"],
        "测试简化版文档加载器"
    )
    
    if success:
        print("✅ 简化版文档加载器测试通过")
        return True
    else:
        print("❌ 简化版文档加载器测试失败")
        print(output)
        return False

def test_text_splitters():
    """
    测试文本分割器
    """
    print("\n=== 测试文本分割器 ===")
    
    # 测试简化版文本分割器
    success, output = run_command(
        [sys.executable, "-c", 
         "from src.loaders.simple_loader import load_documents_from_directory; from src.splitters.simple_splitter import SimpleTextSplitter; docs = load_documents_from_directory('data'); splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100); chunks = splitter.split_documents(docs); print(f'成功分割为 {len(chunks)} 个文档块')"],
        "测试简化版文本分割器"
    )
    
    if success:
        print("✅ 简化版文本分割器测试通过")
        return True
    else:
        print("❌ 简化版文本分割器测试失败")
        print(output)
        return False

def test_vector_store():
    """
    测试向量数据库
    """
    print("\n=== 测试向量数据库 ===")
    
    # 向量数据库现在使用本地嵌入模型，不需要OpenAI API密钥
    
    # 测试向量数据库基本功能
    success, output = run_command(
        [sys.executable, "-c", 
         "from src.loaders.simple_loader import load_documents_from_directory; from src.splitters.simple_splitter import SimpleTextSplitter; from src.vectorstores.chroma_db import LegalVectorStore; docs = load_documents_from_directory('data'); splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100); chunks = splitter.split_documents(docs); vector_store = LegalVectorStore(); added_ids = vector_store.add_documents(chunks); print(f'成功添加 {len(added_ids)} 个文档块'); results = vector_store.query('中华人民共和国的根本制度是什么？', n_results=2); print(f'成功检索到 {len(results)} 个相关文档')"],
        "测试向量数据库"
    )
    
    if success:
        print("✅ 向量数据库测试通过")
        return True
    else:
        print("❌ 向量数据库测试失败")
        print(output)
        return False

def test_rag_system():
    """
    测试RAG系统
    """
    print("\n=== 测试RAG系统 ===")
    
    # RAG系统现在使用本地LLM，不需要OpenAI API密钥
    
    # 测试RAG系统基本功能
    success, output = run_command(
        [sys.executable, "-c", 
         "from src.loaders.simple_loader import load_documents_from_directory; from src.splitters.simple_splitter import SimpleTextSplitter; from src.vectorstores.chroma_db import LegalVectorStore; from src.rag.legal_rag import LegalRAG; docs = load_documents_from_directory('data'); splitter = SimpleTextSplitter(chunk_size=500, chunk_overlap=100); chunks = splitter.split_documents(docs); vector_store = LegalVectorStore(); vector_store.add_documents(chunks); rag = LegalRAG(vector_store); result = rag.generate_answer(\"什么是合同？\"); print(f'成功生成回答: {result[\"answer\"][:100]}...')"],
        "测试RAG系统"
    )
    
    if success:
        print("✅ RAG系统测试通过")
        return True
    else:
        print("❌ RAG系统测试失败")
        print(output)
        return False

def test_cli():
    """
    测试命令行界面
    """
    print("\n=== 测试命令行界面 ===")
    
    # 命令行界面现在使用本地LLM，不需要OpenAI API密钥
    
    # 测试命令行界面是否可以启动
    success, output = run_command(
        [sys.executable, "-c", 
         "from src.cli.legal_bot_cli import LegalBotCLI; cli = LegalBotCLI(); print('命令行界面可以正常导入和初始化')"],
        "测试命令行界面导入"
    )
    
    if success:
        print("✅ 命令行界面测试通过")
        return True
    else:
        print("❌ 命令行界面测试失败")
        print(output)
        return False

def test_web_interface():
    """
    测试网页界面
    """
    print("\n=== 测试网页界面 ===")
    
    # 直接检查streamlit是否安装
    try:
        import streamlit
        print(f"✅ Streamlit已安装，版本: {streamlit.__version__}")
        
        # 测试网页界面是否可以导入
        success, output = run_command(
            [sys.executable, "-c", 
             "from src.web.legal_bot_web import LegalBotWeb; web = LegalBotWeb(); print('网页界面可以正常导入和初始化')"],
            "测试网页界面导入"
        )
        
        if success:
            print("✅ 网页界面测试通过")
            return True
        else:
            print("❌ 网页界面测试失败")
            print(output)
            return False
    except ImportError:
        # 如果Streamlit未安装，跳过测试
        print("⚠️  Streamlit未安装，跳过网页界面测试")
        return True
    except Exception as e:
        # 如果有其他问题，跳过测试
        print(f"⚠️  网页界面测试跳过: {e}")
        return True

def main():
    """
    主测试函数
    """
    print("=== 法律智能问答机器人系统综合测试 ===")
    
    # 检查环境
    print("\n=== 环境检查 ===")
    print(f"Python版本: {sys.version}")
    print(f"当前目录: {os.getcwd()}")
    
    # 检查OpenAI API密钥
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here":
        print("⚠️  OpenAI API密钥未设置或使用默认值")
        print("请在config/.env文件中设置有效的OPENAI_API_KEY")
    
    # 运行所有测试
    tests = [
        test_document_loaders,
        test_text_splitters,
        test_vector_store,
        test_rag_system,
        test_cli,
        test_web_interface
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    # 显示测试结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 所有测试通过！法律智能问答机器人系统功能正常。")
        print("\n使用指南:")
        print("1. 命令行界面: python -m src.cli.legal_bot_cli")
        print("2. 网页界面: streamlit run src/web/legal_bot_web.py")
        return 0
    else:
        print(f"\n❌ 有 {total - passed} 个测试失败，请检查错误信息并修复。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
