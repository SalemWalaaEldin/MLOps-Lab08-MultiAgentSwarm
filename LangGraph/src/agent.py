from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from state import AgentState
from nodes import supervisor_node, developer_node, qa_node

# 1. Initialize Graph
workflow = StateGraph(AgentState)

# 2. Add Nodes
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Developer", developer_node)
workflow.add_node("QA_Engineer", qa_node)

# 3. Add Edges
workflow.add_edge("Developer", "Supervisor")
workflow.add_edge("QA_Engineer", "Supervisor")

# 4. Conditional Edge
workflow.add_conditional_edges(
    "Supervisor",
    lambda n_state: n_state["next_step"],
    {"Developer": "Developer", "QA_Engineer": "QA_Engineer", "FINISH": END},
)

workflow.add_edge(START, "Supervisor")

# 5. Compile with Interrupt
graph = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["QA_Engineer"],  # Keep the human check!
)

# 6. Run Loop
if __name__ == "__main__":
    print("--- Robust Code Team (Dev -> QA -> Dev Loop) ---")
    config = {"configurable": {"thread_id": "clean_run_1"}}

    user_input = input("Task: ")
    
    # Inject instruction to print output for QA verification    
    full_prompt = f"{user_input}. IMPORTANT: You MUST include a 'if __name__ == \"__main__\":' block that runs an example and PRINTS the result, otherwise the QA test will fail."
    current_input = {"messages": [HumanMessage(content=full_prompt)]}

    # We need to track the final state to save the code later
    final_state = None
    while True:
        try:
            # stream_mode determines what information the stream returns.
            # - "values" → Returns the entire state after each execution step.
            # - "updates" → Returns only the state updates produced by the executed nodes.
            
            # what is the difference between stream and invoke? stream allows you to observe the graph state during execution, while invoke returns the final state after processing all nodes.
            for s in graph.stream(current_input, config=config, stream_mode="values"):  # type: ignore
                final_state = s

                if "messages" in s:
                    last_msg = s["messages"][-1]
                    if last_msg.name == "Developer":
                        print(
                            f"\n\033[94m[Developer Code]:\033[0m\n{s.get('current_code')}"
                        )
                    elif last_msg.name == "QA_Engineer":
                        color = (
                            "\033[92m"
                            if s.get("review_status") == "approved"
                            else "\033[91m"
                        )
                        print(f"\n{color}[QA Review]: {last_msg.content}\033[0m")
        except Exception as e:
            print(f"Error: {e}")
            break

        # Handle Interrupt
        snapshot = graph.get_state(config)  # type: ignore
        if snapshot.next:
            print(f"\n--- Paused before {snapshot.next} ---")
            approve = input("Proceed with QA? (yes/no): ")
            if approve.lower() == "yes":
                current_input = None
            else:
                break
        else:
            print("\n--- ✅ Task Complete ---")

            # Save the approved code to a file 
            if final_state and final_state.get("review_status") == "approved":
                final_code = final_state.get("current_code")
                if final_code:
                    filename = "solution.py"
                    with open(filename, "w") as f:
                        f.write(final_code)
                    print(
                        f"\n\033[92m[System]: Approved code saved to '{filename}'\033[0m"
                    )
            break
