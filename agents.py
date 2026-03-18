import httpx
import json
import logging
import re
from typing import Dict, Any
from datetime import datetime, timezone

# Import your refined A2A schemas
from schema import (
    A2AMessage, 
    TradeOpportunity, 
    TaskStatus, 
    AgentCard, 
    AgentSkill, 
    Exchange
)

OLLAMA_URL = "http://localhost:11434/api/chat"
logger = logging.getLogger("A2A-Agents")

def extract_json_from_response(text: str) -> Dict[str, Any]:
    """
    Cleans LLM output by removing <think> tags and extracting the first valid JSON block.
    """
    # Remove reasoning tags from DeepSeek
    clean_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    
    # Try to find a JSON block
    match = re.search(r'\{.*\}', clean_text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON in LLM response: {text[:100]}...")
        
    return json.loads(match.group())

async def call_local_model(model: str, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Async wrapper for Ollama with robust JSON extraction."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "format": "json"
    }
    async with httpx.AsyncClient(timeout=180.0) as client: # Increased timeout for DeepSeek-R1
        response = await client.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        raw_content = response.json()['message']['content']
        return extract_json_from_response(raw_content)

async def get_llama_analysis(symbol: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sentiment Agent (Llama 3.2).
    """
    system_prompt = "You are a Sentiment Analyst. Return ONLY a JSON object with keys: 'score' (1-10) and 'summary' (string)."
    user_prompt = f"Analyze news for {symbol}: {data.get('news')}"
    
    return await call_local_model("llama3.2:latest", system_prompt, user_prompt)

async def get_mistral_analysis(symbol: str, data: Dict[str, Any]) -> TradeOpportunity:
    """
    Technical Agent (Mistral).
    """
    system_prompt = f"""
    You are a Technical Analysis Agent. You must output a JSON object that matches the TradeOpportunity schema.
    Required keys: symbol, buy_exchange, sell_exchange, buy_price, sell_price, profit_bps.
    Current Data: {json.dumps(data)}
    """
    user_prompt = f"Generate a TradeOpportunity object for {symbol} based on provided data."
    
    raw_response = await call_local_model("mistral:latest", system_prompt, user_prompt)
    return TradeOpportunity.model_validate(raw_response)

async def get_deepseek_analysis(symbol: str, state_data: Dict[str, Any]) -> A2AMessage:
    """
    Orchestrator Agent (DeepSeek-R1).
    """
    system_prompt = "You are the Lead Strategist. Synthesize the inputs into a final advisory. Output JSON only."
    
    # Context prepared for DeepSeek
    context = {
        "sentiment": state_data.get('llama_analysis'),
        "technicals": state_data.get('mistral_analysis'),
        "market": state_data.get('data')
    }
    
    user_prompt = f"Provide final advisory for {symbol} based on: {json.dumps(context)}"
    payload = await call_local_model("deepseek-r1:7b", system_prompt, user_prompt)
    
    # Wrap the insight into the formal A2A envelope
    return A2AMessage(
        sender="DeepSeek-Orchestrator",
        receiver="User-UI",
        task_id=f"task_{symbol}",
        task_status=TaskStatus.COMPLETED,
        payload=payload
    )