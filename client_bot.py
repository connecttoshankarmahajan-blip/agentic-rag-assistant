import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

st.set_page_config(page_title="Smart AI Receptionist", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .banner {
        background: linear-gradient(135deg, #0D9488 0%, #0284C7 100%);
        padding: 20px; border-radius: 12px; color: white; margin-bottom: 20px;
    }
    .banner h2, .banner p { color: white !important; margin: 0; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🏢 संस्थेची माहिती (Client Setup)")
    org_type = st.selectbox("संस्थेचा प्रकार निवडा:", ["Coaching Classes / Academy", "Hospital / Clinic"])
    org_name = st.text_input("संस्थेचे नाव:", value="यशस्वी सायन्स अ‍ॅकॅडमी" if "Classes" in org_type else "संजीवनी मल्टीस्पेशालिटी हॉस्पिटल")
    uploaded_pdf = st.file_uploader("माहितीपत्रक अपलोड करा (PDF)", type=["pdf"])
    
    if st.button("🗑️ चॅट क्लिअर करा", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(f"""
<div class="banner">
    <h2>{'🎓' if 'Classes' in org_type else '🏥'} {org_name} — 24/7 AI Helpdesk</h2>
    <p>आपल्या सर्व शंकांचे अचूक निरसन करण्यासाठी सदैव तत्पर (मराठी / English)</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def build_client_agent(pdf_bytes, file_name, org_name, org_type):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    splits = text_splitter.split_documents(docs)

    if not splits:
        return None

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    @tool
    def check_official_brochure(query: str) -> str:
        """संस्थेच्या अधिकृत माहितीपत्रकातून (PDF) फी, वेळा, डॉक्टर किंवा कोर्सेसची माहिती शोधण्यासाठी हे टूल वापरा."""
        results = retriever.invoke(query)
        if not results:
            return "माहिती उपलब्ध नाही."
        return "\n\n".join([doc.page_content for doc in results])

    tools = [check_official_brochure]
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]

    role_instruction = (
        f"तू '{org_name}' ({org_type}) चा विनम्र AI रिसेप्शनिस्ट आहेस. "
        f"प्रश्नांची उत्तरे देण्यासाठी नेहमी आधी 'check_official_brochure' टूल वापर. "
        f"माहिती नसल्यास नम्रपणे ऑफिसशी संपर्क साधायला सांग. युजरच्या भाषेत (मराठी किंवा इंग्रजी) उत्तर दे."
    )

    def assistant_node(state: AgentState):
        messages = [SystemMessage(content=role_instruction)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", tools_condition)
    graph.add_edge("tools", "assistant")

    return graph.compile()

if uploaded_pdf is not None:
    with st.spinner("PDF वाचून AI रिसेप्शनिस्ट तयार होत आहे..."):
        agent = build_client_agent(uploaded_pdf.getvalue(), uploaded_pdf.name, org_name, org_type)

    if agent is None:
        st.error("❌ या PDF मधून मजकूर वाचता आला नाही. कृपया दुसरी PDF अपलोड करा.")
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": f"नमस्कार! **{org_name}** मध्ये आपले स्वागत आहे. मी तुम्हाला कशी मदत करू शकतो?"}
            ]

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("तुमचा प्रश्न विचारा..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("माहिती तपासत आहे..."):
                    res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
                    out = res["messages"][-1].content
                    ans = out[0]["text"] if isinstance(out, list) else out
                    st.markdown(ans)
                    st.session_state.messages.append({"role": "assistant", "content": ans})
else:
    st.info("👈 सुरू करण्यासाठी डाव्या बाजूला संस्थेचे नाव टाका आणि **PDF फाईल** अपलोड करा.")
