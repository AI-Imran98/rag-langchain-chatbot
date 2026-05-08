from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# 1. Create the model
llm = ChatGroq(model="llama-3.1-8b-instant")

# 2. Create prompt template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Tell me 3 facts about {topic}."
)

# 3. Create chain
chain = prompt | llm | StrOutputParser()

# 4. Run the chain
result = chain.invoke({"topic": "Python programming"})
print(result)
