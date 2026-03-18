from fastapi import FastAPI
from typing import Dict, Any, List, TypedDict
from langgraph.graph import StateGraph, END
import uvicorn
import asyncio

# Refined Imports
from schema import (
    UserRequest, 
    TaskRequest,
    AgentCard, 
    AgentSkill, 
    A2AMessage, 
    TaskStatus,
    ExecutionResult
)
from tools import get_stock_price, calculate_rsi, get_news_sentiment_raw
from agents import get_llama_analysis, get_mistral_analysis, get_deepseek_analysis

app = FastAPI(title="A2A POC Orchestrator (Refactored)")

# --- A2A Discovery Endpoint ---
@app.get("/.well-known/agent.json")
async def get_agent_card():
    return AgentCard(
        name="Trading Advisory Orchestrator",
        description="A local multi-agent system for NSE/BSE technical and sentiment analysis.",
        version="1.0.0",
        endpoint="/analyze",
        skills=[
            AgentSkill(name="Sentiment Analysis", description="News parsing via Llama 3.2"),
            AgentSkill(name="Technical Analysis", description="Indicator interpretation via Mistral"),
            AgentSkill(name="Strategy Orchestration", description="Reasoning and synthesis via DeepSeek-R1")
        ]
    )

# 1. Fixed TypedDict for LangGraph State
class AgentState(TypedDict):
    symbol: str
    data: Dict[str, Any]
    llama_analysis: Dict[str, Any]
    mistral_analysis: Any
    final_advice: Dict[str, Any]

# --- Nodes (Now All Async) ---

async def fetch_data_node(state: AgentState):
    symbol = state['symbol']
    price = get_stock_price(symbol)
    rsi = calculate_rsi(symbol)
    news = get_news_sentiment_raw(symbol)
    # Aggregating data
    return {"data": {**price, **rsi, "news": news}}

async def llama_sentiment_node(state: AgentState):
    analysis = await get_llama_analysis(state['symbol'], state['data'])
    return {"llama_analysis": analysis}

async def mistral_technical_node(state: AgentState):
    analysis = await get_mistral_analysis(state['symbol'], state['data'])
    return {"mistral_analysis": analysis.model_dump(mode='json')} # Use mode='json' for serializable output

async def deepseek_orchestrator_node(state: AgentState):
    # Prepare context for synthesis
    combined_state = {
        "llama_analysis": state['llama_analysis'],
        "mistral_analysis": state['mistral_analysis'],
        "data": state['data']
    }
    final_a2a_msg = await get_deepseek_analysis(state['symbol'], combined_state)
    return {"final_advice": final_a2a_msg.model_dump(mode='json')}

# --- Graph Construction ---

workflow = StateGraph(AgentState)

workflow.add_node("fetcher", fetch_data_node)
workflow.add_node("sentiment_agent", llama_sentiment_node)
workflow.add_node("technical_agent", mistral_technical_node)
workflow.add_node("orchestrator_agent", deepseek_orchestrator_node)

# Parallel branch: Fetch -> (Sentiment & Technical) -> Orchestrator
workflow.set_entry_point("fetcher")
workflow.add_edge("fetcher", "sentiment_agent")
workflow.add_edge("fetcher", "technical_agent")
workflow.add_edge("sentiment_agent", "orchestrator_agent")
workflow.add_edge("technical_agent", "orchestrator_agent")
workflow.add_edge("orchestrator_agent", END)

app_workflow = workflow.compile()

@app.post("/analyze")
async def post_analysis(message: A2AMessage) -> A2AMessage:
    """
    Formal A2A endpoint. Receives an A2AMessage, processes via LangGraph,
    and returns an A2AMessage response.
    """
    # 1. Extract Task from A2A Envelope
    payload = message.payload
    symbols = []
    
    if isinstance(payload, dict):
        symbols = payload.get("symbols", [])
    elif hasattr(payload, "symbols"):
        symbols = payload.symbols
    else:
        try:
            symbols = getattr(payload, 'symbols', [])
        except (AttributeError, TypeError):
            symbols = []
    
    if not symbols:
        return A2AMessage(
            sender="Trading-Orchestrator",
            receiver=message.sender,
            task_status=TaskStatus.FAILED,
            payload={"error": "No symbols provided in payload"}
        )

    # 2. Run LangGraph Workflow Parallelized
    tasks = [app_workflow.ainvoke({"symbol": s}) for s in symbols]
    execution_results = await asyncio.gather(*tasks)
    
    final_report = {}
    for state in execution_results:
        symbol = state['symbol']
        final_report[symbol] = {
            "market_data": state['data'],
            "advisory_report": state['final_advice']
        }
        
    return A2AMessage(
        sender="Trading-Orchestrator",
        receiver=message.sender,
        task_id=message.task_id or f"task_{symbols[0]}",
        task_status=TaskStatus.COMPLETED,
        payload=final_report
    )

if __name__ == "__main__":
    # Ensure uvicorn runs the app correctly
    uvicorn.run(app, host="0.0.0.0", port=8000)