from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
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

# 1. Load and split document
print("Loading document...")
loader = TextLoader("company_info.txt")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# 2. Setup vector database
embeddings = ChromaDefaultEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever()

# 3. Create prompt
prompt = PromptTemplate.from_template("""
Answer the question based only on the context below.
If the answer is not in the context, say "I don't have that information."

Context: {context}

Question: {question}
""")

# 4. Create chain
llm = ChatGroq(model="llama-3.1-8b-instant")
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Interactive loop
print("\n✅ Chatbot ready! Type 'exit' to quit.\n")
while True:
    question = input("You: ")
    if question.lower() == "exit":
        print("Goodbye!")
        break
    answer = chain.invoke(question)
    print(f"Bot: {answer}\n")
