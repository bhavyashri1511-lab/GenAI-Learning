
import os
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Connect Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GEMINI_API_KEY"]
)

# 2. Create a calculator tool
@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b

# 3. Create AI agent
agent = create_agent(
    model=llm,
    tools=[add_numbers],
    system_prompt="You are a helpful AI agent. Always use the add_numbers tool when the user asks to add two numbers."
)

# 4. Start interaction
print("AI Agent Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Agent stopped!")
        break

    try:
        result = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        answer = result["messages"][-1].content

        if isinstance(answer, list):
            answer = "".join(
                block.get("text", "")
                for block in answer
                if isinstance(block, dict)
            )

        print("AI Agent:", answer)

    except Exception as e:
        print("Error:", e)
