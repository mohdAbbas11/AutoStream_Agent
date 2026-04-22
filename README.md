# AutoStream AI Agent

A conversational AI agent for a SaaS company that handles customer inquiries and lead capture using LangChain and LangGraph.

## Features
- Identifies user intent (greeting, product inquiry, or purchase interest)
- Answers product questions using an embedded knowledge base
- Captures lead information when users show purchase intent
- Maintains conversation history per user session

## Setup

Make sure you have Python 3.9 or later installed.

Install dependencies:
```bash
pip install -r requirements.txt
```

Set up your API keys by editing the `.env` file. You can use either OpenAI's GPT-4o-mini OR a Hugging Face open-source model:
```env
# To use GPT-4o-mini (as requested), add your OpenAI API key here:
OPENAI_API_KEY="sk-your-openai-api-key"

# To use an open-source model via Hugging Face, add your Hugging Face API key here:
HF_TOKEN="hf_your_huggingface_token"
```

Run the agent:
```bash
python app.py
```

---

## How It Works

The agent uses LangGraph for state management and tool execution. Conversations are tracked by thread ID, so each user session maintains its own memory.

The knowledge base is loaded from a markdown file and stored in a FAISS vector store. When users ask product questions, the agent searches this store for relevant information.

When a user shows purchase intent, the agent guides them through lead capture by asking for their name, email, and creator platform. Once all information is collected, it triggers the lead capture tool.

## Deploying to WhatsApp

To run this agent on WhatsApp, you'd expose it as a web service using FastAPI or Flask instead of a CLI.

The flow would be:
1. Set up a webhook endpoint that receives messages from the WhatsApp Business API
2. Extract the user's phone number and use it as the thread ID
3. Pass the message to the agent
4. Send the agent's response back to WhatsApp using the API

Authentication and HTTPS are required to meet WhatsApp's security standards.
