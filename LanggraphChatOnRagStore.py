from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_ollama import ChatOllama

llm = ChatOllama(model= "gpt-oss:20b", temperature=0.2)
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

qdrant = QdrantClient("http://localhost:6333")

vector_store = QdrantVectorStore(
    client=qdrant,
    collection_name="adventures_Sherlock_Holmes",
    embedding=embeddings_model
)

prompt_template = """
Use the following pieces of context to answer the question at the end.
{context}
Question: {question}
"""

from langchain_core.documents import Document
from typing_extensions import List, TypedDict

class State(TypedDict):
    question :str
    context :List[Document]
    answer :str

def cosine_sim_qdrant(state: State):
    results = vector_store.similarity_search_with_relevance_scores(k=3, query=state["question"])
    return {"context":results}

def generate_response(state :State):
    content_doc = "\n\n".join(doc[0].page_content for doc in state["context"])
    request = prompt_template.replace("{context}", content_doc).replace("{question}", state["question"])
    response = llm.invoke(request)
    return {"answer": response.content}

from langgraph.graph import START, StateGraph

graph_builder = StateGraph(State).add_sequence([cosine_sim_qdrant, generate_response])
graph_builder.add_edge(START, "cosine_sim_qdrant")
graph = graph_builder.compile()

from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))

from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))

result = graph.invoke({"question": "How does Watson Help?"})

print(f"Context: {result['context']}\n\n")
print(f"Answer: {result['answer']}")