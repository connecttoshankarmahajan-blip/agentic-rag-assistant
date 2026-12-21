import streamlit as st
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# १. प्रोफेशनल पेज सेटअप
st.set_page_config(
    page_title="NexusAI | Enterprise Research Assistant",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# २. स्वच्छ आणि कॉर्पोरेट CSS डिझाइन (High Contrast & Readability)
st.markdown("""
<style>
    /* मुख्य बॅकग्राउंड */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    /* साईडबार डिझाइन */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    /* हेडर कार्ड */
    .header-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 24px 30px;
        border-radius: 14px;
        color: #FFFFFF !important;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
    }
    .header-box h1 {
        color: #FFFFFF !important;
        font-size: 1.9rem;
        margin: 0;
        font-weight: 700;
    }
    .header-box p {
        color: #DBEAFE !important;
        margin: 6px 0 0 0;
        font-size: 0.95rem;
    }
    /* चॅट मेसेज कार्ड्स */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        color: #0F172A !important;
    }
    /* सर्व मजकूर स्पष्ट काळा ठेवणे */
    .stMarkdown, p, li, span {
        color: #0F172A;
    }
    /* हेडरमधील पांढरा मजकूर अबाधित ठेवणे */
    .header-box h1, .header-box p {
        color: #FFFFFF !important;
    }
    /* बटन्सना आधुनिक लूक */
    .stButton > button {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        border-color: #2563EB;
        color: #2563EB;
        background-color: #EFF6FF;
    }
</style>
""", unsafe_allow_html=True)

# ३. कॉर्पोरेट हेडर बॅनर
st.markdown("""
<div class="header-box">
    <h1>💠 NexusAI — Autonomous Web-Research Assistant</h1>
    <p>Enterprise Agentic RAG powered by LangGraph, ChromaDB Vector Search & Google Gemini</p>
</div>
""", unsafe_allow_html=True)

# ४. साईडबार (Control Panel)
with st.sidebar:
    st.markdown("### 🌐 Knowledge Base Setup")
    url_input = st.text_input(
        "वेबसाइटची लिंक (URL) टाका:",
        value="https://wikipedia.org"
    )
    st.caption("✅ वरील लिंकवरील माहिती AI ने वाचली आहे. तुम्ही कोणतीही दुसरी Wikipedia किंवा ब्लॉग लिंक टाकून Enter दाबू शकता.")
    
    st.divider()
    st.markdown("### ⚙️ System Status")
    st.success("● Agentic Workflow: Active")
    st.info("● Vector Store: ChromaDB Ready")
    
    st.divider()
    if st.button("🗑️ संभाषण पुसा (Clear Chat)", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ५. एजंट लॉजिक
@st.cache_resource
def setup_agent(url):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    @tool
    def search_knowledge_base(query: str) -> str:
        """लोड केलेल्या वेबसाइटवरील माहितीमधून अचूक उत्तरे शोधण्यासाठी हे टूल वापरा."""
        relevant_docs = retriever.invoke(query)
        if not relevant_docs:
            return "माहिती सापडली नाही."
        return "\n\n".join([doc.page_content for doc in relevant_docs])

    tools = [search_knowledge_base]
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]

    system_prompt = SystemMessage(
        content="तू एक प्रोफेशनल AI रिसर्च असिस्टंट आहेस. प्रश्नाचे उत्तर देण्यासाठी आधी 'search_knowledge_base' टूल वापरून माहिती शोध आणि युजरच्या भाषेत (मराठी किंवा इंग्रजी) मुद्देसूद (Bullet points मध्ये) स्पष्ट उत्तर दे."
    )

    def assistant_node(state: AgentState):
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("assistant", assistant_node)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "assistant")
    graph_builder.add_conditional_edges("assistant", tools_condition)
    graph_builder.add_edge("tools", "assistant")

    return graph_builder.compile()

with st.spinner("डेटाबेस तयार होत आहे..."):
    agent = setup_agent(url_input)

# ६. तयार प्रश्न बटणे (Quick Actions)
st.markdown("##### ⚡ झटपट प्रश्न निवडा किंवा खाली टाईप करा:")
col1, col2, col3 = st.columns(3)
selected_prompt = None
if col1.button("📌 थोडक्यात सारांश (Summary)", use_container_width=True):
    selected_prompt = "या वेबसाइटवरील माहितीचा थोडक्यात सारांश मराठीत सांगा."
if col2.button("🔑 ५ महत्त्वाचे मुद्दे (Key Takeaways)", use_container_width=True):
    selected_prompt = "या पेजवरील सर्वात महत्त्वाचे ५ मुद्दे कोणते आहेत?"
if col3.button("🌐 Explain in Simple English", use_container_width=True):
    selected_prompt = "Explain the main topic of this page in simple English bullet points."

st.write("")

# ७. चॅट हिस्ट्री
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "नमस्कार! मी **NexusAI** आहे. डाव्या बाजूला दिलेल्या वेबसाइटची माहिती मी अभ्यासली आहे. तुम्ही त्याबद्दल कोणताही प्रश्न मराठी किंवा इंग्रजीतून विचारू शकता."}
    ]

for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "💠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ८. युजर इनपुट आणि एजंट उत्तर
user_query = st.chat_input("येथे तुमचा प्रश्न टाईप करा...") or selected_prompt

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="💠"):
        with st.status("🔍 एजंट माहिती तपासत आहे...", expanded=False) as status:
            st.write("• प्रश्नाचा संदर्भ तपासत आहे...")
            st.write("• ChromaDB मधून अचूक माहिती शोधत आहे...")
            res = agent.invoke({"messages": [HumanMessage(content=user_query)]})
            status.update(label="✅ उत्तर तयार आहे", state="complete", expanded=False)
            
        output = res["messages"][-1].content
        answer = output[0]["text"] if isinstance(output, list) else output
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
