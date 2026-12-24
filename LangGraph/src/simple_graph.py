from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END, MessagesState #Shared Memory State
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage  # Ensure this is imported
from langchain_core.runnables import RunnableConfig


# --- 1. Define Custom State ---
# We extend MessagesState to include our custom 'memory' field
class AgentState(MessagesState):
    purchase_info: dict  # Stores {"price": 100.0, "item": "mouse"} 
# after applying the MemorySaver, the lungchain will inject the messages list var in the state class to save on it the messages history.

# Why not simply rely on conversation history?
# Because structured memory makes important information explicit and easier to retrieve reliably.
# Instead of searching through 100 messages to find the price, you can retrieve it directly


# --- 2. Define Tools ---
@tool
def save_purchase_info(price: float, item: str = "unknown"):
    """
    Call this tool IMMEDIATELY when the user mentions buying an item and its price.
    It saves the information to your permanent memory.
    """
    # The actual state update happens in the Node logic, this tool just signals intent.
    return f"Success: Saved price ${price} for item '{item}' to memory."


@tool
def lookup_policy(query: str) -> str:
    """Useful for answering questions about return policies."""
    print(f"   [Tool Call]: lookup_policy('{query}')")
    if "return" in query.lower() or "refund" in query.lower():
        return "Policy: Returns allowed within 30 days. A 20% restocking fee applies."
    return "Policy: Support is available 24/7."


@tool
def calculate_refund(price: float) -> str:
    """Calculates refund. Input: price (number)."""
    print(f"   [Tool Call]: calculate_refund({price})")
    refund = price * 0.80
    return f"${refund:.2f}"


# --- 3. Setup Model ---
tools = [save_purchase_info, lookup_policy, calculate_refund]
llm = ChatOllama(model="qwen3.5:4b", temperature=0).bind_tools(tools)


# --- 4. Define Nodes ---
def chatbot_node(state: AgentState):
    # 1. Retrieve existing memory
    info = state.get("purchase_info", {})
    price_context = f"CURRENT MEMORY: Price=${info.get('price', 'Unknown')}, Item='{info.get('item', 'Unknown')}'"

    # 2. Inject memory into System Prompt
    sys_msg = SystemMessage(
        content=f"""You are a Support Agent. 
    {price_context}
    
    RULES:
    1. If the user mentions a price, FIRST call `save_purchase_info`.
    2. If asked to calculate a refund, USE THE PRICE FROM MEMORY ({info.get('price', 'Unknown')}). Do NOT use the fee percentage (0.8) as the price.
    """
    )

    # 3. Invoke Model
    # We prepend the system message to the history
    messages = [sys_msg] + state["messages"]
    response = llm.invoke(messages)

    # 4. Check if we need to update state (Manual State Update Pattern)
    # If the model called 'save_purchase_info', we intercept it to update our State dict
    new_memory = {}
    for tool_call in response.tool_calls:
        if tool_call["name"] == "save_purchase_info":
            new_memory = {
                "price": tool_call["args"].get("price"),
                "item": tool_call["args"].get("item"),
            }
            print(f"   [State Update]: Purchase Info Updated -> {new_memory}")

    # Return both the message AND the state update
    if new_memory:
        return {"messages": [response], "purchase_info": new_memory}

    return {"messages": [response]}


# --- 5. Build Graph ---
builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

if __name__ == "__main__":
    print("\n--- Explicit State Agent (Type 'quit' to exit) ---")
    config = RunnableConfig(configurable={"thread_id": "2"})  # New thread

    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        # Create a HumanMessage object
        # Converts the user's string into a LangChain message object so the graph can identify it as a human message.
        human_msg = HumanMessage(content=user_input)

        events = graph.stream(
            {"messages": [human_msg]}, # type: ignore
            config=config,
            stream_mode="values",  # Returns the complete state after each execution step.
        )

        for event in events:
            last_msg = event["messages"][-1]
            if last_msg.content:
                print(f"Agent: {last_msg.content}")
