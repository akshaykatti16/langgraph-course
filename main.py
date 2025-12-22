from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
#StateGraph - standard graph type
from langgraph.graph.message import add_messages
# new messages are appended

from chains import generate_chain, reflect_chain

#type for state Messages
class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

#nodes
REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph):
    #generate a tweet
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    res = reflect_chain.invoke({"messages": state["messages"]})
    #get critique of tweet
    #cast AI message to human message, critique is going to llm as human message
    return {"messages": [HumanMessage(content=res.content)]}

#build graph
builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

#conditional edge
def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        #after 6 times its criticised , it will end
        return END
    return REFLECT

#add edges
#generate-> should continue
#reflect -> generate
builder.add_conditional_edges(GENERATE, should_continue, path_map={END:END, REFLECT:REFLECT})
#non conditional edge
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)
