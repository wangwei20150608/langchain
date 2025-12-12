import os
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# 导入所需模块
from src.rag.legal_rag import LegalRAG
from src.vectorstores.chroma_db import LegalVectorStore
from src.knowledge_base.knowledge_base_manager import KnowledgeBaseManager

# 加载环境变量
load_dotenv(dotenv_path='config/.env')

# 创建FastAPI应用
app = FastAPI(
    title="Legal Bot API",
    description="法律问答机器人API接口，提供法律文档检索和智能回答功能",
    version="1.0.0"
)

# 定义请求模型
class QueryRequest(BaseModel):
    query: str
    provider: str = None  # 可选，指定大模型提供商
    temperature: float = 0.1  # 可选，生成温度

# 定义响应模型
class QueryResponse(BaseModel):
    answer: str
    sources: list
    query: str

# 定义文档上传请求模型
class DocumentUploadRequest(BaseModel):
    file_path: str  # 文件路径
    original_filename: str = None  # 可选，原始文件名

# 定义文档删除请求模型
class DocumentDeleteRequest(BaseModel):
    doc_id: str  # 文档ID

# 初始化全局对象
kb_manager = KnowledgeBaseManager()
vector_db = None
legal_rag = None

# 启动时初始化向量数据库和RAG系统
@app.on_event("startup")
async def startup_event():
    global vector_db, legal_rag
    # 从知识库加载文档并初始化向量数据库
    vector_db = LegalVectorStore()
    if vector_db.collection:
        legal_rag = LegalRAG(vector_store=vector_db)

# API根路径
@app.get("/")
async def root():
    return {
        "message": "Legal Bot API",
        "version": "1.0.0",
        "endpoints": {
            "/query": "POST - 发送法律查询",
            "/documents": "GET - 获取所有文档",
            "/documents/upload": "POST - 上传文档",
            "/documents/delete": "POST - 删除文档",
            "/refresh": "POST - 刷新向量数据库"
        }
    }

# 查询接口
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    global legal_rag
    
    # 检查RAG系统是否已初始化
    if not legal_rag:
        raise HTTPException(status_code=503, detail="RAG系统尚未初始化，请先上传文档并刷新向量数据库")
    
    try:
        # 如果指定了新的参数，重新初始化RAG系统
        if request.provider:
            rag_instance = LegalRAG(
                vector_store=vector_db,
                provider=request.provider,
                temperature=request.temperature
            )
        else:
            rag_instance = legal_rag
        
        # 生成回答
        result = rag_instance.generate_answer(request.query)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成回答时出错: {str(e)}")

# 获取所有文档
@app.get("/documents")
async def get_documents():
    return kb_manager.get_all_documents()

# 上传文档
@app.post("/documents/upload")
async def upload_document(request: DocumentUploadRequest):
    try:
        # 检查文件是否存在
        if not os.path.exists(request.file_path):
            raise HTTPException(status_code=404, detail="文件不存在")
        
        # 上传文档到知识库
        doc_meta = kb_manager.upload_document(
            request.file_path,
            original_filename=request.original_filename
        )
        return doc_meta
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传文档时出错: {str(e)}")

# 删除文档
@app.post("/documents/delete")
async def delete_document(request: DocumentDeleteRequest):
    try:
        success = kb_manager.delete_document(request.doc_id)
        if not success:
            raise HTTPException(status_code=404, detail="文档不存在")
        return {"message": "文档删除成功", "doc_id": request.doc_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档时出错: {str(e)}")

# 刷新向量数据库
@app.post("/refresh")
async def refresh_vector_db():
    global vector_db, legal_rag
    try:
        # 重新初始化向量数据库并加载所有文档
        vector_db = LegalVectorStore()
        legal_rag = LegalRAG(vector_store=vector_db)
        return {"message": "向量数据库刷新成功", "doc_count": vector_db.get_collection_info()["count"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"刷新向量数据库时出错: {str(e)}")

# 运行服务器
if __name__ == "__main__":
    import uvicorn
    
    # 获取端口，默认8000
    port = int(os.getenv("API_PORT", 8000))
    
    print(f"🚀 Legal Bot API 启动成功！")
    print(f"📡 监听端口: {port}")
    print(f"📚 访问API文档: http://localhost:{port}/docs")
    print(f"🔧 访问API调试页面: http://localhost:{port}/redoc")
    
    # 启动服务器
    uvicorn.run(app, host="0.0.0.0", port=port)
