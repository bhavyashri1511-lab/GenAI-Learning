
from google import genai
import os

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

chat = client.chats.create(
    model="gemini-3.5-flash-lite"
)

print("AI Chatbot Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Chat ended!")
        break

    response = chat.send_message(question)

    print("AI:", response.text)
