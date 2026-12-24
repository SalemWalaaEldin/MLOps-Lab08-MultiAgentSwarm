from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from sql_tools import list_tables, get_schema, execute_sql

# --- 1. Setup ---
# Define the tools the agent can use
tools = [list_tables, get_schema, execute_sql]

# Initialize the model
llm = ChatOllama(model="qwen3.5:4b", temperature=0)

# Define the System Prompt
system_prompt = """You are a helpful SQL Assistant.
Your goal is to answer user questions about the Chinook music database.

Process:
1. Use `list_tables` to see what tables are available.
2. Use `get_schema` to understand the columns of relevant tables.
3. Construct a valid SQL query.
4. Use `execute_sql` to run it.
5. Analyze the results and answer the user's question.

DO NOT make any DML statements (INSERT, UPDATE, DELETE)."""

# --- 2. Create Agent ---
# create_agent is the simplified interface for LangChain 1.0
# <class 'langgraph.graph.state.CompiledStateGraph'>
agent = create_agent( 
    model=llm, 
    tools=tools, 
    system_prompt=system_prompt
)
# print(type(agent))

# --- 3. Run Loop ---
def run_interactive_agent():
    print("--- SQL Agent Started (Type 'quit' to exit) ---")
    print("Try: 'Who are the top 3 artists by number of tracks?'")
    
    # Initialize chat history
    messages = []

    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        
        # Add user message to history
        messages.append(("user", user_input))
        
        try:
            # Invoke the agent with the full history
            result = agent.invoke({"messages": messages})
            
            # Update history with the agent's response (including tool calls)
            messages = result['messages']
            
            # Print the final answer
            print(f"Agent: {messages[-1].content}")
            
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    run_interactive_agent()


# & ..\..\.venv\Scripts\python.exe .\sql_agent.py