from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState, StateGraph
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.graph import END
from langgraph.prebuilt import ToolNode, tools_condition

llm = ChatOllama(model="gpt-oss:20b", temperature=0.2)
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

qdrant = QdrantClient("http://localhost:6333")

vector_store = QdrantVectorStore(
    client=qdrant,
    collection_name="adventures_Sherlock_Holmes",
    embedding=embeddings_model
)

system_prompt = """
 "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "\n\n"
"""


@tool(response_format="content_and_artifact")
def cosine_sim_qdrant(query: str):
    """Retrieve information related to a query."""
    results = vector_store.similarity_search_with_relevance_scores(k=3, query=query)
    content_doc = "\n\n".join(
        (f"source: {doc[0].metadata} \ncontent: {doc[0].page_content}")
        for doc in results)
    return content_doc, results


def process_query(state: MessagesState):
    llm_tool_calling = llm.bind_tools([cosine_sim_qdrant])
    result = llm_tool_calling.invoke(state["messages"])
    return {"messages": result}


tools = ToolNode([cosine_sim_qdrant])  # adds the tool execution to graph , required even after tool is bound to llm


def generate_answer(state: MessagesState):
    current_query_tool_messages = []

    for msg in reversed(state["messages"]):
        if (msg.type == "tool"):
            current_query_tool_messages.append(msg)
        else:
            break
    current_query_tool_messages.reverse()
    tool_messages_content = "\n\n".join(doc[0].content for doc in current_query_tool_messages)
    system_message = (f"{system_prompt}"
                      f"{tool_messages_content}")
    conversation_messages = []

    for message in state["messages"]:
        if message.type in ("human", "system") or message.type == "ai" and not message.tool_calls:
            conversation_messages.append(message)

    prompt = [SystemMessage(system_message)] + conversation_messages

    response = llm.invoke(prompt)
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node(process_query)
graph_builder.add_node(tools)
graph_builder.add_node(generate_answer)
graph_builder.set_entry_point("process_query")
graph_builder.add_conditional_edges(
    "process_query",
    tools_condition,
    { "tools": "tools", END: END})

graph_builder.add_edge("tools", "generate_answer")
graph_builder.add_edge("generate_answer", END)

graph = graph_builder.compile()

input_message = "How does Watson Help "

for step in graph.stream(
    {"messages": [{"role": "user", "content": input_message}]},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()