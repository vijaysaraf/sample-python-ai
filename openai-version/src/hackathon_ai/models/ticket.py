from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    AUTHENTICATION = "AUTHENTICATION"
    NETWORK = "NETWORK"
    SOFTWARE = "SOFTWARE"
    HARDWARE = "HARDWARE"
    OTHER = "OTHER"


class Priority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TicketAnalysis(BaseModel):
    category: Category
    priority: Priority
    summary: str
    next_action: str
    confidence: float = Field(
        ge=0.0,
        le=1.0
    )
    requires_human_review: bool
