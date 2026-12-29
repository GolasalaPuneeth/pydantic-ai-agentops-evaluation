from typing import Literal

from pydantic import BaseModel, Field


class CustomerMessage(BaseModel):
    text: str = Field(min_length=1)
    is_vip: bool = False


class OrderSlip(BaseModel):
    action: Literal["make_drink", "call_manager"]
    reply: str = Field(min_length=1)


class TrainingCard(BaseModel):
    version: str = Field(min_length=1)
    model: str = "groq:openai/gpt-oss-120b"
    instructions: str = Field(min_length=1)
