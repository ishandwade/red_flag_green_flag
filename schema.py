from enum import Enum
from typing import List, Optional, Dict, Any, Union
from uuid import uuid4
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict, field_validator

# --- 1. CORE PROTOCOL ENUMS ---

class Exchange(str, Enum):
    NSE = "NSE"
    BSE = "BSE"

class TaskStatus(str, Enum):
    """A2A Standard Task Lifecycle States"""
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"

class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

# --- 2. DISCOVERY LAYER (The "Agent Card") ---

class AgentSkill(BaseModel):
    name: str
    description: str
    tags: List[str] = []
    examples: List[str] = []

class AgentCard(BaseModel):
    """The 'Business Card' an agent hosts at /.well-known/agent.json"""
    name: str
    description: str
    version: str = "1.0.0"
    endpoint: str
    skills: List[AgentSkill]
    auth_required: bool = False
    supported_modalities: List[str] = Field(default_factory=lambda: ["text", "json"])

# --- 3. EXECUTION LAYER (Trading Logic) ---

class TaskRequest(BaseModel):
    """Specific parameters for the analysis task"""
    symbols: List[str]
    exchange: Optional[Exchange] = Exchange.NSE

class UserRequest(BaseModel):
    """The raw request format currently used by the UI"""
    symbols: List[str]
    exchange: Optional[Exchange] = Exchange.NSE

class TradeOpportunity(BaseModel):
    """The artifact produced by the OpportunityAgent"""
    id: str = Field(default_factory=lambda: f"opp_{uuid4().hex[:8]}")
    symbol: str
    buy_exchange: Exchange
    sell_exchange: Exchange
    buy_price: float
    sell_price: float
    profit_bps: float = Field(..., description="Profit in Basis Points")
    detected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    @field_validator('profit_bps')
    @classmethod
    def must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Opportunity must have a positive spread")
        return v

class ExecutionResult(BaseModel):
    """The final immutable result of a trade"""
    request_id: str
    status: TaskStatus
    exchange_order_id: Optional[str] = None
    executed_price: Optional[float] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

# --- 4. COMMUNICATION ENVELOPE (The "A2A Message") ---

class A2AMessage(BaseModel):
    """Standard envelope for peer-to-peer communication"""
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    sender: str
    receiver: str
    task_id: Optional[str] = None
    task_status: TaskStatus = TaskStatus.COMPLETED
    payload: Union[TradeOpportunity, ExecutionResult, Dict[str, Any]]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(arbitrary_types_allowed=True)