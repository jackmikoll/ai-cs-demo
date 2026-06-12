"""
AI 智能客服知识库 - Streamlit Cloud 部署版
功能：知识库导入 → 向量检索 → AI 回答 → 聊天记录
"""
import os
import streamlit as st
import chromadb
from chromadb.errors import NotFoundError
from chromadb.utils import embedding_functions
from openai import OpenAI
from datetime import datetime

# ==================== 配置 ====================

FAQ_DATA = """
Q:什么时候发货
A:48小时内发货

Q:退款规则
A:7天无理由退款

Q:发货地址怎么改
A:请在下单后2小时内联系客服修改

Q:运费是多少
A:满99元包邮，不满99元收10元运费

Q:支持哪些支付方式
A:支持微信支付、支付宝、银行卡

Q:如何退货
A:在订单页面申请退货，审核通过后寄回商品

Q:退款多久到账
A:审核通过后3-5个工作日到账

Q:商品质量问题怎么办
A:请拍照联系客服，我们将为您处理退换货

Q:订单怎么取消
A:未发货订单可在订单页面自行取消

Q:客服工作时间
A:工作日9:00-18:00
"""

SYSTEM_PROMPT = """你是一名企业客服。

只能依据提供的知识库回答用户问题。用中文回答。

如果知识库没有相关答案，请回复：请联系人工客服。

知识库：
{knowledge}

用户问题：
{question}

请回答。"""

# ==================== 知识库模块 ====================


@st.cache_resource
def get_client():
    """获取缓存的 ChromaDB 客户端"""
    return chromadb.Client()


@st.cache_resource
def get_collection():
    """获取或创建向量知识库集合"""
    client = get_client()
    ef = embedding_functions.DefaultEmbeddingFunction()
    try:
        collection = client.get_collection("faq_knowledge", embedding_function=ef)
    except (ValueError, NotFoundError):
        collection = client.create_collection("faq_knowledge", embedding_function=ef)
    return collection


def import_faq_data():
    """导入 FAQ 数据到向量库"""
    collection = get_collection()
    blocks = FAQ_DATA.strip().split("Q:")
    documents, ids = [], []
    for i, block in enumerate(blocks):
        if not block.strip() or "A:" not in block:
            continue
        q_part, a_part = block.split("A:", 1)
        question, answer = q_part.strip(), a_part.strip()
        if question and answer:
            documents.append(f"问：{question}\n答：{answer}")
            ids.append(f"faq_{i}")
    if documents:
        # 删除旧集合后重新创建
        client = get_client()
        try:
            client.delete_collection("faq_knowledge")
        except (ValueError, NotFoundError):
            pass
        ef = embedding_functions.DefaultEmbeddingFunction()
        collection = client.create_collection("faq_knowledge", embedding_function=ef)
        collection.add(documents=documents, ids=ids)
    return len(documents)


def search_knowledge(query: str, top_k: int = 3) -> list:
    """检索知识库 Top-K 结果"""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)
    if not results["documents"] or not results["documents"][0]:
        return []
    return results["documents"][0]


# ==================== LLM 模块 ====================

PROVIDER_CONFIG = {
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "env_key": "SILICONFLOW_API_KEY",
        "model": "Qwen/Qwen2.5-7B-Instruct",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "model": "qwen/qwen-2.5-7b-instruct",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "env_key": "ZHIPU_API_KEY",
        "model": "glm-4-flash",
    },
}


def chat(prompt: str) -> str:
    """调用大模型生成回答"""
    provider = os.getenv("LLM_PROVIDER", "siliconflow")
    config = PROVIDER_CONFIG.get(provider, PROVIDER_CONFIG["siliconflow"])

    api_key = os.getenv(config["env_key"], "")
    if not api_key:
        return "请先在侧边栏配置 API Key。"

    client = OpenAI(api_key=api_key, base_url=config["base_url"])
    response = client.chat.completions.create(
        model=config["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        stream=False,
    )
    return response.choices[0].message.content


# ==================== 页面 ====================

st.set_page_config(page_title="AI 智能客服", page_icon="🤖", layout="wide")
st.title("🤖 AI 智能客服知识库")
st.caption("基于 RAG 架构 | ChromaDB 向量检索 | LLM 智能回答")

# --- 侧边栏 ---
with st.sidebar:
    st.header("⚙️ 配置")

    provider = st.selectbox(
        "选择大模型提供商",
        ["siliconflow", "zhipu", "deepseek", "openrouter"],
        format_func=lambda x: {
            "siliconflow": "硅基流动",
            "zhipu": "智谱AI",
            "deepseek": "DeepSeek",
            "openrouter": "OpenRouter",
        }[x],
    )
    os.environ["LLM_PROVIDER"] = provider

    api_key = st.text_input(
        "API Key",
        type="password",
        placeholder="sk-...",
        help=f"请填写 {provider} 的 API Key",
    )
    if api_key:
        env_key = PROVIDER_CONFIG[provider]["env_key"]
        os.environ[env_key] = api_key

    st.divider()

    if st.button("📥 导入知识库", use_container_width=True):
        with st.spinner("导入中..."):
            count = import_faq_data()
        st.success(f"已导入 {count} 条知识")

    st.divider()

    st.subheader("📋 聊天记录")
    if "history" in st.session_state and st.session_state.history:
        for i, record in enumerate(reversed(st.session_state.history[-10:])):
            with st.expander(f"💬 {record['question'][:20]}..."):
                st.caption(f"🕐 {record['time']}")
                st.markdown("**命中知识：**")
                for k in record["knowledge"]:
                    st.caption(k[:100])
                st.markdown("**AI 回答：**")
                st.info(record["answer"])
    else:
        st.caption("暂无记录")

# --- 主界面 ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("knowledge"):
            with st.expander("📚 命中的知识库内容"):
                for k in msg["knowledge"]:
                    st.caption(k)

if prompt := st.chat_input("请输入您的问题..."):
    if not api_key:
        st.error("请先在侧边栏填写 API Key")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🤔 思考中..."):
            knowledge_list = search_knowledge(prompt)
            knowledge_text = "\n\n".join(knowledge_list) if knowledge_list else "无相关知识"
            full_prompt = SYSTEM_PROMPT.format(knowledge=knowledge_text, question=prompt)
            answer = chat(full_prompt)

            st.markdown(answer)
            if knowledge_list:
                with st.expander("📚 命中的知识库内容"):
                    for k in knowledge_list:
                        st.caption(k)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "knowledge": knowledge_list,
            })
            st.session_state.history.append({
                "question": prompt,
                "answer": answer,
                "knowledge": knowledge_list,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
