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

# १. तुमची मोफत Google Gemini API Key येथे टाका

load_dotenv()

# २. कोणत्याही वेबसाइटची लिंक (उदा. Artificial Intelligence बद्दल Wikipedia पेज)
url = "https://wikipedia.org"

print(f"⏳ वेबसाइटवरून माहिती वाचून Vector Database तयार करत आहे...\n({url})")

# ३. वेबसाइट लोड करणे आणि मजकुराचे तुकडे करणे
loader = WebBaseLoader(url)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# ४. Embeddings तयार करून ChromaDB मध्ये सेव्ह करणे
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("✅ माहिती यशस्वीरीत्या लोड झाली आहे!\n")

# ५. एजंटसाठी RAG टूल तयार करणे
@tool
def search_knowledge_base(query: str) -> str:
    """लोड केलेल्या वेबसाइटवरील माहितीमधून अचूक उत्तरे शोधण्यासाठी हे टूल वापरा."""
    relevant_docs = retriever.invoke(query)
    if not relevant_docs:
        return "माहिती सापडली नाही."
    return "\n\n".join([doc.page_content for doc in relevant_docs])

tools = [search_knowledge_base]

# ६. Gemini मॉडेल आणि LangGraph सेट करणे
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

system_prompt = SystemMessage(
    content="तू एक हुशार AI रिसर्च असिस्टंट आहेस. प्रश्नाचे उत्तर देण्यासाठी आधी 'search_knowledge_base' टूल वापरून माहिती शोध आणि सोप्या मराठीत उत्तर समजावून सांग."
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

web_agent = graph_builder.compile()

# ७. इंटरॲक्टिव्ह चॅट सुरू करणे
print("🤖 वेब रिसर्च एजंट तयार आहे! प्रश्न विचारा (बाहेर पडण्यासाठी 'exit' टाईप करा):")
while True:
    user_input = input("\nतुम्ही: ")
    if user_input.lower() in ["exit", "quit", "बाहेर"]:
        print("धन्यवाद! 👋")
        break
    
    res = web_agent.invoke({"messages": [HumanMessage(content=user_input)]})
    output = res["messages"][-1].content
    if isinstance(output, list):
        print("AI:", output[0]["text"])
    else:
        print("AI:", output)
