# Legal Bot API 接口文档

## 1. 概述

Legal Bot API 提供了法律文档检索和智能回答的HTTP接口，允许其他应用程序轻松集成法律问答功能。

## 2. 技术栈

- FastAPI: 高性能的Python Web框架
- Uvicorn: ASGI服务器
- ChromaDB: 向量数据库
- LangChain: RAG系统框架

## 3. 安装和运行

### 3.1 安装依赖

```bash
pip install -r requirements.txt
```

### 3.2 启动API服务器

```bash
python -m src.api.legal_bot_api
```

服务器默认运行在 `http://localhost:8000`

## 4. API接口说明

### 4.1 根路径

```
GET /
```

返回API的基本信息和可用端点。

**响应示例**:
```json
{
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
```

### 4.2 法律查询接口

```
POST /query
```

发送法律查询并获取智能回答。

**请求体**:
```json
{
  "query": "用户的法律问题",
  "provider": "大模型提供商（可选）",
  "temperature": 生成温度（可选，默认0.1）,
  "mock": 是否使用mock模式（可选，默认false）
}
```

**响应示例**:
```json
{
  "answer": "智能回答内容",
  "sources": [
    {
      "source": "文档来源",
      "content": "相关内容摘要...",
      "relevance": 相关性分数
    }
  ],
  "query": "用户的法律问题"
}
```

### 4.3 获取所有文档

```
GET /documents
```

获取知识库中所有已上传的文档。

**响应示例**:
```json
[
  {
    "doc_id": "文档ID",
    "original_filename": "原始文件名",
    "saved_filename": "保存的文件名",
    "upload_time": "上传时间",
    "file_size": "文件大小",
    "file_type": "文件类型"
  }
]
```

### 4.4 上传文档

```
POST /documents/upload
```

将文档上传到知识库。

**请求体**:
```json
{
  "file_path": "文件的绝对路径",
  "original_filename": "原始文件名（可选）"
}
```

**响应示例**:
```json
{
  "doc_id": "文档ID",
  "original_filename": "原始文件名",
  "saved_filename": "保存的文件名",
  "upload_time": "上传时间",
  "file_size": "文件大小",
  "file_type": "文件类型"
}
```

### 4.5 删除文档

```
POST /documents/delete
```

从知识库中删除指定文档。

**请求体**:
```json
{
  "doc_id": "要删除的文档ID"
}
```

**响应示例**:
```json
{
  "message": "文档删除成功",
  "doc_id": "文档ID"
}
```

### 4.6 刷新向量数据库

```
POST /refresh
```

重新加载知识库中的所有文档并刷新向量数据库。

**响应示例**:
```json
{
  "message": "向量数据库刷新成功",
  "doc_count": 文档数量
}
```

## 5. 大模型提供商支持

API支持以下大模型提供商：

- `ollama`: 本地运行的大模型（默认）
- `qwen`: 字节跳动千问API
- `zhipu`: 智谱AI API
- `hunyuan`: 腾讯混元API

## 6. Mock模式

当设置 `mock=true` 时，API会返回模拟回答，不需要实际调用大模型服务，用于测试和调试。

## 7. 环境变量配置

可以通过 `.env` 文件配置以下环境变量：

```
# 大模型配置
LLM_PROVIDER=ollama
OLLAMA_MODEL_NAME=llama3
OLLAMA_API_URL=http://localhost:11434/api/generate

QWEN_API_KEY=your_qwen_api_key
QWEN_MODEL_NAME=qwen-turbo

ZHIPU_API_KEY=your_zhipu_api_key
ZHIPU_MODEL_NAME=glm-4

HUNYUAN_API_KEY=your_hunyuan_api_key
HUNYUAN_MODEL_NAME=hunyuan-lite

# 向量数据库配置
VECTOR_DB_PATH=./vector_db
```

## 8. 错误处理

API使用标准的HTTP状态码来表示错误：

- 200: 请求成功
- 404: 资源不存在
- 500: 服务器内部错误
- 503: 服务不可用（如RAG系统未初始化）

**错误响应示例**:
```json
{
  "detail": "错误消息"
}
```

## 9. 示例代码

### 9.1 Python示例

```python
import requests

# 法律查询示例
url = "http://localhost:8000/query"
data = {
    "query": "什么是合同违约？",
    "provider": "ollama",
    "temperature": 0.1
}

response = requests.post(url, json=data)
if response.status_code == 200:
    result = response.json()
    print("回答:", result["answer"])
    print("来源:", result["sources"])
else:
    print("错误:", response.text)
```

### 9.2 JavaScript示例

```javascript
// 法律查询示例
const url = 'http://localhost:8000/query';
const data = {
    query: '什么是合同违约？',
    provider: 'ollama',
    temperature: 0.1
};

fetch(url, {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json'
    },
    body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {
    console.log('回答:', result.answer);
    console.log('来源:', result.sources);
})
.catch(error => console.error('错误:', error));
```

## 10. 注意事项

1. 首次使用前需要上传法律文档并刷新向量数据库
2. 使用非本地大模型时需要配置相应的API密钥
3. 文档上传支持的格式：txt、md、pdf、doc、docx
4. Mock模式仅用于测试，不提供真实的法律回答
