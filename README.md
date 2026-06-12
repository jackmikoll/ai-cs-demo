# AI 智能客服知识库

基于 RAG（检索增强生成）架构的 AI 客服系统，支持语义知识库检索和大模型智能回答。

## 技术栈

- **前端/后端**: Streamlit
- **向量数据库**: ChromaDB（all-MiniLM-L6-v2 嵌入模型）
- **大模型**: OpenAI 兼容接口（硅基流动 / 智谱AI / DeepSeek / OpenRouter）

## 功能

1. **知识库导入** - 内置 10 条 FAQ，一键导入向量库
2. **语义检索** - 用户问题自动向量化，检索 Top-3 相关知识
3. **AI 回答** - 基于检索结果，大模型生成精准回复
4. **聊天记录** - 会话内保存历史记录，支持回溯

## 在线演示

🔗 [点击体验](https://your-app-url.streamlit.app)（部署后更新链接）

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 部署到 Streamlit Cloud

1. 将代码推送到 GitHub
2. 访问 [share.streamlit.io](https://share.streamlit.io)
3. 点击 "New app" → 选择仓库和 `app.py`
4. 点击 "Deploy"，等待部署完成即可获得公开链接

## 项目结构

```
ai-cs-demo/
├── app.py              # 主应用（Streamlit 单文件）
├── requirements.txt    # Python 依赖
└── README.md           # 本文件
```
