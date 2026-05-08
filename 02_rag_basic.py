from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings
from dotenv import load_dotenv
from typing import List

load_dotenv()

# Custom lightweight embedding wrapper
class ChromaDefaultEmbeddings(Embeddings):
    def __init__(self):
        self.ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.ef(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.ef([text])[0]

# 1. Load document
loader = TextLoader("company_info.txt")
docs = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# 3. Store in vector database
embeddings = ChromaDefaultEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)

# 4. Create retriever
retriever = vectorstore.as_retriever()

# 5. Create prompt
prompt = PromptTemplate.from_template("""
Answer the question based only on the context below.

Context: {context}

Question: {question}
""")

# 6. Create LLM
llm = ChatGroq(model="llama-3.1-8b-instant")

# 7. Create RAG chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 8. Ask a question
result = chain.invoke("What is the refund policy?")
print(result)
