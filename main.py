from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END
from nodes import run_agent_reasoning, tool_node


def should_continue(state: MessagesState) -> str:
    #if last message is tool call from REACT algo, then it should stop else continue for ACT (identify tool)
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT

#for better readibility
AGENT_REASON="agent_reason"
ACT= "act"
LAST = -1

#create graph add nodes
flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)

#add conditional edges
flow.add_conditional_edges(AGENT_REASON, should_continue, {
    END:END,
    ACT:ACT})

#add edges
flow.add_edge(ACT, AGENT_REASON)
app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    
    #output 1
    #res = app.invoke({"messages": [HumanMessage(content="Given a number 2.97868 , triple it AND also tell me What is the temperature in Tokyo? ")]})
    #print(res["messages"][LAST].content)
    #Hello ReAct LangGraph with Function Calling
    # The triple of the number 2.97868 is **8.93604**.
    # As for the current temperature in Tokyo, it is approximately **44°F** (about **7°C**). 
    # You can find more details about the weather [here](https://www.timeanddate.com/weather/japan/tokyo)

    #output 2
    res = app.invoke({"messages": [HumanMessage(content=" What is the temperature in Pune? and also triple it ")]})
    print(res["messages"][LAST].content)
    #Hello ReAct LangGraph with Function Calling
    #The current temperature in Pune is 12°C. Tripling this temperature gives you 36°C.
