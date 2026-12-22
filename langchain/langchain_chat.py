
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Connect to Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GEMINI_API_KEY"]
)

# 2. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI teacher. Explain in simple English."),
    ("human", "{question}")
])

# 3. Create chain
chain = prompt | llm

# 4. Start chatbot
print("LangChain Chatbot Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Chat ended!")
        break

    try:
        # 5. Get AI response
        response = chain.invoke({
            "question": question
        })

        # 6. Display clean response
        if isinstance(response.content, str):
            answer = response.content
        else:
            answer = ""
            for block in response.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    answer += block["text"]

        print("\nAI:", answer)

    except Exception as e:
        print("Error:", e)
