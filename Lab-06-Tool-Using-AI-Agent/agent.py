import subprocess  # open Windows applications
import time        # introduce delays during execution
import pyautogui   # automate keyboard and mouse actions
import pygetwindow as gw  # find and activate application windows

from langchain_ollama import ChatOllama
from langchain_core.tools import tool  # LangChain tools
from langchain_core.messages import (
    SystemMessage,  # provide instructions to the agent
    HumanMessage,   # user queries
    ToolMessage,    # returns tool execution results
)

# 1. Initialize LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# 2. Define desktop calculator tool
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression."""

    allowed = set("0123456789+-*/(). ")

    if not expression or not all(c in allowed for c in expression):
        return "Invalid mathematical expression."

    print("\n[EXECUTING] Opening Windows Calculator...")

    subprocess.Popen("calc.exe")
    time.sleep(5)

    windows = gw.getWindowsWithTitle("Calculator")

    if not windows:
        return "Calculator window not found."

    window = windows[0]

    window.restore()
    window.activate()

    time.sleep(2)

    pyautogui.click(
        window.left + 150,
        window.top + 100
    )

    pyautogui.write(expression, interval=0.3)
    pyautogui.press("enter")

    time.sleep(1)

    print("[SUCCESS] Expression entered into Calculator.")

    return f"Entered {expression} into Windows Calculator."

# 3. Register tool
tools = [open_calculator]

tool_map = {
    tool.name: tool for tool in tools
}

agent = llm.bind_tools(tools)


# 4. Agent execution
def run_agent(question):

    messages = [
        SystemMessage(
            content="""
            You are a desktop AI agent.

            When the user asks you to calculate anything,
            you MUST call the open_calculator tool.

            Never calculate the answer yourself.
            Pass the complete expression to the tool.
            """
        ),
        HumanMessage(content=question)
    ]

    while True:

        response = agent.invoke(messages)

        messages.append(response)

        if response.tool_calls:

            for call in response.tool_calls:

                print("\n[TOOL SELECTED]", call["name"])
                print("[TOOL ARGUMENTS]", call["args"])

                selected_tool = tool_map[call["name"]]

                result = selected_tool.invoke(call["args"])

                print("[TOOL RESULT]", result)

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=call["id"]
                    )
                )

        else:

            return response.content


# 5. Chat interface

print("\n===================================")
print(" STUDENT AI AGENT WITH MEMORY")
print("===================================")

while True:

    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    answer = run_agent(question)

    print("\nAgent:", answer)