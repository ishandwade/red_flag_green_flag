# A2A Protocol POC: Trading Advisory Orchestrator

A proof-of-concept for a formal **Agent-to-Agent (A2A)** server. This project implements a multi-agent system that performs sentiment and technical analysis on stock market data using locally hosted LLMs via Ollama and orchestrates them via LangGraph.

## 🏗️ Architecture Overview

The system is built on four core pillars:
1. **Discovery Layer**: Implements `/.well-known/agent.json` (Agent Card) for standard agent discovery.
2. **Communication Layer**: Uses a formal `A2AMessage` envelope (Sender, Receiver, Payload) for all requests.
3. **Orchestration Layer**: A **LangGraph** (StateGraph) workflow that executes parallel analysis.
4. **Intelligence Layer**: Local LLMs (Llama 3.2, Mistral, DeepSeek-R1) served via **Ollama**.

## 🧠 Brain Flow (The "Thinking" Chain)
1. **Input**: An A2A message arrives via `/analyze`.
2. **Fetcher Node**: Grabs real-time price, RSI, and news from `yfinance`.
3. **Analytical Nodes (Parallel)**:
   - **Llama 3.2**: Processes news headlines into a sentiment score.
   - **Mistral**: Interprets technical indicators (RSI) into a trade opportunity.
4. **Orchestrator Node**: 
   - **DeepSeek-R1**: Synthesizes all inputs into a final advisory report.
5. **Output**: The report is wrapped in an A2A envelope and returned.

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai/) running locally with the following models:
  - `llama3.2:latest`
  - `mistral:latest`
  - `deepseek-r1:7b`

  **Note : please DO NOT USE PYTHON 3.14 for this due to some libraries not being compatible yet**

### Installation
```bash
# Clone the project and install dependencies
pip install -r requirements.txt
```

### Running the Server
```bash
python main.py
```
The server will start at `http://localhost:8000`.

## 📡 API Interaction

### Discovery
View the Agent Card:
`GET http://localhost:8000/.well-known/agent.json`

### Triggering Analysis (A2A Style)
The server requires the formal **A2AMessage** format:

```bash
curl --request POST \
  --url http://localhost:8000/analyze \
  --header 'Content-Type: application/json' \
  --data '{
  "sender": "User-Terminal",
  "receiver": "Trading-Orchestrator",
  "payload": {
    "symbols": ["TATASTEEL"]
  }
}'
```

## 🛠️ File Structure
- `main.py`: The FastAPI server and LangGraph orchestration logic.
- `agents.py`: LLM reasoning logic and model-specific prompts.
- `schema.py`: Formal A2A data structures (Pydantic models).
- `tools.py`: Market data collection (yfinance).
- `requirements.txt`: Project dependencies.
