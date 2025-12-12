# 法律智能问答机器人 - 支持本地与国内云服务大模型

## 系统概述

本系统是一个基于本地大模型的法律智能问答机器人，支持使用Ollama本地大模型或国内主流云服务大模型（如千问、智谱AI、混元等）进行法律文档的检索与问答。

**最新改进：** 向量数据库现在优先使用ChromaDB内置嵌入函数，无需从HuggingFace下载模型，解决了网络连接问题。

本项目已从使用OpenAI API迁移到支持多种大模型：

1. **本地LLM**：通过Ollama使用本地运行的大模型（默认llama3）
2. **国内云服务大模型**：支持千问、智谱AI、混元等国内主流大模型
3. **向量嵌入**：使用本地SentenceTransformer模型替代OpenAI Embeddings
4. **界面更新**：使用Streamlit原生组件，支持大模型提供商选择
5. **灵活配置**：通过环境变量配置不同大模型的参数和API密钥

## 依赖安装

```bash
# 安装核心依赖
pip install -r requirements.txt

# 安装额外依赖
pip install chromadb sentence-transformers requests streamlit
```

## 大模型配置

### 本地LLM（Ollama）配置

使用本地LLM需要安装和配置Ollama：

1. **下载安装Ollama**：https://ollama.com/download
2. **启动Ollama服务**：
   ```bash
   ollama serve
   ```
3. **下载模型**（默认使用llama3）：
   ```bash
   ollama pull llama3
   ```

### 国内云服务大模型配置

使用国内云服务大模型需要注册账号并获取API密钥：

#### 千问（Qwen）配置
1. 注册阿里云账号并开通千问服务
2. 获取API密钥（dashscope api key）
3. 设置环境变量`QWEN_API_KEY`

#### 智谱AI（GLM）配置
1. 注册智谱AI账号
2. 获取API密钥
3. 设置环境变量`ZHIPU_API_KEY`

#### 混元配置
1. 注册腾讯云账号并开通混元服务
2. 获取API密钥
3. 设置环境变量`HUNYUAN_API_KEY`

## 配置文件

在`config/.env`中设置大模型参数：

```env
# 大模型提供商配置 (ollama, qwen, zhipu, hunyuan)
LLM_PROVIDER=ollama

# 本地Ollama配置
OLLAMA_MODEL_NAME=llama3
OLLAMA_API_URL=http://localhost:11434/api/generate

# 千问模型配置
QWEN_MODEL_NAME=qwen-turbo
QWEN_API_KEY=your_qwen_api_key

# 智谱AI模型配置
ZHIPU_MODEL_NAME=glm-4
ZHIPU_API_KEY=your_zhipu_api_key

# 混元模型配置
HUNYUAN_MODEL_NAME=hunyuan-lite
HUNYUAN_API_KEY=your_hunyuan_api_key

# 向量数据库配置
VECTOR_DB_PATH=./vector_db

# 向量嵌入模型配置（可选，默认使用ChromaDB内置嵌入）
# VECTOR_EMBEDDING_MODEL=all-MiniLM-L6-v2
# VECTOR_EMBEDDING_MODEL_PATH=/path/to/local/model

# 网络代理配置（可选）
# HTTP_PROXY=http://proxy.example.com:port
# HTTPS_PROXY=http://proxy.example.com:port

# 文档处理配置
CHUNK_SIZE=500
CHUNK_OVERLAP=100

# 检索配置
TOP_K=3
```

## 运行方式

### 命令行界面

```bash
python -m src.cli.legal_bot_cli
```

### 网页界面

```bash
streamlit run src/web/legal_bot_web.py
```

在网页界面中，您可以：
1. 在侧边栏选择大模型提供商
2. 查看各提供商的说明
3. 点击"初始化机器人"按钮启动系统

## 解决网络连接问题

如果您遇到HuggingFace连接错误（如MaxRetryError），系统现在默认使用ChromaDB内置的嵌入函数，无需任何网络连接。如果需要使用自定义嵌入模型，可以：

1. 下载模型到本地
2. 在 `.env` 文件中配置 `VECTOR_EMBEDDING_MODEL_PATH`
3. 或配置网络代理

系统会自动尝试以下策略：
1. 优先使用ChromaDB内置嵌入函数
2. 如果失败，尝试使用SentenceTransformer嵌入模型
3. 如果配置了本地模型路径，使用本地模型
4. 如果配置了代理，使用代理连接

## 测试

### 运行综合测试脚本

```bash
python tests/test_complete_system.py
```

### 运行本地LLM集成测试

```bash
python test_local_llm.py
```

### 运行国内云服务大模型测试

```bash
python test_cloud_models.py
```

### 运行简单Ollama功能测试

```bash
python test_ollama_simple.py
```

## 功能说明

1. **文档加载**：支持从`data`目录加载文本文件
2. **文本分割**：将文档分割为固定大小的块
3. **向量存储**：使用Chroma DB本地向量数据库
4. **语义检索**：根据用户查询检索相关文档
5. **多模型支持**：支持本地Ollama与国内云服务大模型
6. **智能问答**：结合检索结果生成准确回答
7. **灵活切换**：可在网页界面中轻松切换不同大模型提供商

## 注意事项

### 本地LLM注意事项
1. 确保Ollama服务正在运行（`ollama serve`）
2. 确保已下载所需模型（默认llama3）
3. 根据计算机性能选择合适的模型大小

### 国内云服务大模型注意事项
1. 确保已正确设置API密钥（不会在代码中硬编码）
2. 注意各平台的API调用费用和限制
3. 可以在环境变量中调整模型参数以优化性能

### 通用注意事项
1. 首次运行时会自动下载SentenceTransformer嵌入模型
2. 如果遇到性能问题，可以调整CHUNK_SIZE和TOP_K参数
3. 文档应放在`data`目录下，支持.txt格式
4. 向量数据库会自动创建在`vector_db`目录

## 技术栈

- Python 3.11+
- LangChain
- Chroma DB (向量数据库)
- SentenceTransformers (向量嵌入)
- Ollama (本地LLM支持)
- Streamlit (网页界面)
- 国内云服务API (千问、智谱AI、混元)
