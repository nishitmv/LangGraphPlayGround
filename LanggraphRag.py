from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

llm = ChatOllama(model= "gpt-oss:20b", temperature=0.5)
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")


from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_experimental.text_splitter import SemanticChunker

text_splitter = SemanticChunker(embeddings_model)

qdrant = QdrantClient("http://localhost:6333") # Connect to existing Qdrant instance
filePath = "D:\\advs1"
embeddings = []
i=0

with open("D:\\advs.txt") as f:
    advs = f.read()

docs = text_splitter.create_documents([advs])

print(docs[0].page_content)
print(len(docs))
for doc in docs:
     embedding = embeddings_model.embed_query(doc.page_content)
     embeddings.append(embedding)
     i+=1
     print(len(embedding))

if not qdrant.collection_exists("adventures_Sherlock_Holmes"):
    qdrant.create_collection(
        collection_name="adventures_Sherlock_Holmes",
        vectors_config=VectorParams(size=768, distance=Distance.COSINE))

vector_store = QdrantVectorStore(
    client=qdrant,
    collection_name="adventures_Sherlock_Holmes",
    embedding=embeddings_model
)

chunks = vector_store.add_documents(docs)