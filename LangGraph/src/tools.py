from langchain_experimental.utilities import PythonREPL
from langchain_core.tools import tool

repl = PythonREPL() # REPL stands for: Read – Evaluate – Print – Loop.

@tool
def execute_python(code: str):
    """Executes Python code and returns the output or error."""
    try:
        # Basic safety: prevent dangerous imports
        if "os.system" in code or "subprocess" in code:
            return "Error: Dangerous commands are not allowed."
        return repl.run(code)
    except Exception as e:
        return f"Execution Error: {e}"