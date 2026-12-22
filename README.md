# GenAI Learning – Python Chatbot

## About
A basic AI chatbot built using Python and Google's Gemini API.

## Features
- Accepts questions from users.
- Generates AI responses.
- Maintains conversation context during the current session.
- Supports multiple questions.

## Technologies Used
- Python
- Google Gemini API
- Google GenAI SDK

## Installation

```bash
pip install -U google-genai
```

## API Key Setup

Set your Gemini API key as an environment variable.

## Run

```bash
python first_ai.py
```

## Note
Conversation history is maintained only during the active session. Persistent storage is not implemented yet.
