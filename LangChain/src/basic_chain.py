from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 1. Initialize the Model ---
# We use 'qwen3.5:4b' running locally via Ollama.
# temperature=0 makes the output more deterministic and focused.
llm = ChatOllama(model="qwen3.5:4b", temperature=0, reasoning=False, num_ctx=2048)

# --- 2. Define a Prompt Template ---
# This template separates the instructions from the user input.
# {topic} is a placeholder variable we will fill later.
prompt = ChatPromptTemplate.from_template(
    "You are a helpful technical assistant. Explain the concept of {topic} in one short sentence."
)

# You can also give the basic chain an explicit system message while keeping its existing pipeline and input:

# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful technical assistant."),
#     ("human", "Explain the concept of {topic} in one short sentence."),
# ])

# --- 3. Define an Output Parser ---
# The LLM returns a complex Message object. This parser extracts just the text string.
parser = StrOutputParser()

# --- 4. Build the Chain using LCEL --- LCEL stands for LangChain Expression Language.
# The pipe operator '|' connects the components:
# Input -> Prompt -> LLM -> Parser -> Output

chain = prompt | llm | parser
# print(type(chain))  # <class 'langchain_core.runnables.base.RunnableSequence'>

# --- 5. Run the Chain ---
print("--- Running Basic Chain ---")
topic = "quantum computer"
print(f"Topic: {topic}")
response = chain.invoke({"topic": topic})
print(f"Response: {response}")