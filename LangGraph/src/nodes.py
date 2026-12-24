from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from tools import execute_python
import re

# Use the coding model for both dev and QA
llm_coder = ChatOllama(model="qwen3.5:4b", temperature=0)
# Use a smart model for the supervisor
_QA_agent = ChatOllama(model="llama3.1:8b", temperature=0)


def supervisor_node(state):
    """Strict Routing Logic"""
    last_message = state["messages"][-1]

    # 1. If it's the start, go to Developer
    if not last_message.name:
        return {"next_step": "Developer"}

    # 2. If Developer just finished, go to QA
    if last_message.name == "Developer":
        return {"next_step": "QA_Engineer"}

    # 3. If QA just finished, check status
    if last_message.name == "QA_Engineer":
        if state.get("review_status") == "approved":
            return {"next_step": "FINISH"}
        else:
            return {"next_step": "Developer"}

    return {"next_step": "FINISH"}


def extract_code(text: str) -> str:
    """Extracts Python code from markdown code blocks."""
    # Look for ```python ... ``` or just ``` ... ```
    pattern = r"```python\s*(.*?)\s*```|```\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        # Return the first capturing group that isn't None
        return match.group(1) or match.group(2)
    # Fallback: If no code block, return the text as is (risky but sometimes necessary)
    return text


def developer_node(state):
    """Writes or Fixes Code"""
    feedback = state.get("feedback", "")

    if feedback:
        prompt = f"""You are a Python Developer. 
        The QA Engineer rejected your previous code with this error:
        "{feedback}"
        
        TASK: Rewrite the code to fix the error.
        OUTPUT RULE: Output ONLY the Python code block inside markdown backticks (```python ... ```). Do NOT write any introduction or explanation."""
    else:
        user_request = state["messages"][0].content
        prompt = f"""You are a Python Developer.
        TASK: Write a Python script for: {user_request}
        OUTPUT RULE: Output ONLY the Python code block inside markdown backticks (```python ... ```). Do NOT write any introduction or explanation."""

    response = llm_coder.invoke([SystemMessage(content=prompt)])

    # CLEAN THE OUTPUT
    clean_code = extract_code(response.content)  # type: ignore

    return {
        "messages": [AIMessage(content=response.content, name="Developer")],
        "current_code": clean_code,
    }


def qa_node(state):
    """Reviews and Executes Code"""
    code = state.get("current_code", "")

    # Fetch the ORIGINAL user request (first message)
    original_task = state["messages"][0].content

    # 1. Try to execute the code
    print(f"\n[QA] Running code test...")
    execution_result = execute_python.invoke(code)

    # 2. Analyze the result
    if "Error" in execution_result or "Traceback" in execution_result:
        review = f"The code failed to run. Error: {execution_result}"
        status = "rejected"
    else:
        # If it runs, ask the LLM if it actually solves the problem
        prompt = f"""You are a QA Engineer. 
        The user asked for: "{original_task}"
        The code ran successfully with output: "{execution_result}".
        Does this code strictly solve the user's request?
        Reply 'APPROVED' if yes, or explain the logic error if no."""

        response = _QA_agent.invoke([SystemMessage(content=prompt)])
        if "APPROVED" in response.content:
            review = "Code is valid and runs correctly."
            status = "approved"
        else:
            review = response.content
            status = "rejected"

    return {
        "messages": [
            AIMessage(
                content=f"Status: {status.upper()}. {review}", name="QA_Engineer"
            )
        ],
        "review_status": status,
        "feedback": review,
    }
