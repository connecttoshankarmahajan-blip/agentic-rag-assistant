from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# १. तुमची मोफत Google Gemini API Key येथे टाका
load_dotenv()

# २. एजंटसाठी एक टूल (Tool) तयार करणे
# (AI ला गणित अचूक जमत नाही, म्हणून आपण त्याला हे टूल देत आहोत)
@tool
def calculate_loan_interest(principal: float, rate: float, years: int) -> str:
    """दिलेल्या मुद्दल (principal), व्याजदर (rate) आणि वर्षांनुसार (years) सरळव्याज आणि एकूण रक्कम मोजते."""
    interest = (principal * rate * years) / 100
    total = principal + interest
    return f"व्याज: ₹{interest}, एकूण भरायची रक्कम: ₹{total}"

tools = [calculate_loan_interest]

# ३. Gemini मॉडेल सेट करणे आणि त्याला टूल्सची माहिती देणे
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# ४. एजंटची मेमरी/स्टेट (State) तयार करणे
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# ५. एजंटचा मुख्य मेंदू (Node) तयार करणे
def chatbot_node(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ६. LangGraph चा वर्कफ्लो (Graph) जोडणे
graph_builder = StateGraph(AgentState)

# ग्राफमध्ये Nodes जोडणे
graph_builder.add_node("agent", chatbot_node)
graph_builder.add_node("tools", ToolNode(tools))

# प्रवास कसा होईल ते ठरवणे (Edges)
graph_builder.add_edge(START, "agent")
# जर AI ला टूल वापरण्याची गरज वाटली, तर 'tools' कडे जा, नाहीतर उत्तर देऊन थांबा (END)
graph_builder.add_conditional_edges("agent", tools_condition)
# टूलने काम केल्यावर पुन्हा 'agent' कडे या जेणेकरून तो युजरला नीट उत्तर देऊ शकेल
graph_builder.add_edge("tools", "agent")

# ग्राफ कम्पाईल करणे
agent = graph_builder.compile()

# ७. एजंटची चाचणी घेणे (Testing)
print("--- चाचणी १: सामान्य प्रश्न ---")
res1 = agent.invoke({"messages": [HumanMessage(content="नमस्कार, तू कोण आहेस?")]})
print("AI:", res1["messages"][-1].content[0]["text"])

print("\n--- चाचणी २: टूल वापरणारा प्रश्न ---")
res2 = agent.invoke({"messages": [HumanMessage(content="मी ५०००० रुपये ८.५% दराने ३ वर्षांसाठी घेतले, तर किती व्याज होईल?")]})
print("AI:", res2["messages"][-1].content[0]["text"])

