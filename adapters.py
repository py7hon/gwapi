import time
import uuid
from typing import List, Union, Optional, AsyncGenerator
from pydantic import BaseModel

from gemini_webapi import ModelOutput, Image as GeminiImage
from gemini_webapi.constants import Model as GeminiModelEnum


# ============ OpenAI Request Models ============

class ChatMessage(BaseModel):
    role: str  # "system", "user", "assistant", "tool"
    content: Union[str, List[dict]]  # string or content parts array

class ChatCompletionRequest(BaseModel):
    model: str = "gemini-pro"
    messages: List[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    user: Optional[str] = None
    # OpenAI-specific fields (we map or ignore as needed)
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None


# ============ OpenAI Response Models ============

class OpenAIChatMessage(BaseModel):
    role: str
    content: Optional[str] = None

class Choice(BaseModel):
    index: int
    message: OpenAIChatMessage
    finish_reason: Optional[str] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Optional[dict] = None

class StreamChoice(BaseModel):
    index: int
    delta: dict  # {"role": str, "content": str}
    finish_reason: Optional[str] = None

class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[StreamChoice]


# ============ Adapter Functions ============

def gemini_to_openai_text(response: ModelOutput) -> str:
    """Extract text content from Gemini ModelOutput"""
    return response.text or ""

def gemini_images_to_openai_format(images: List[GeminiImage]) -> List[dict]:
    """Convert Gemini images to OpenAI image_url format"""
    result = []
    for img in images:
        result.append({
            "type": "image_url",
            "image_url": {
                "url": img.url,
                "detail": "auto"
            }
        })
    return result

def openai_messages_to_gemini_prompt(messages: List[ChatMessage]) -> str:
    """
    Convert OpenAI message list to a single Gemini prompt string.
    Note: gemini_webapi doesn't natively support multi-turn message arrays,
    so we concatenate with role markers.
    """
    parts = []
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            # Extract text from content parts
            text_parts = [p.get("text", "") for p in content if p.get("type") == "text"]
            content = " ".join(text_parts)
        
        if msg.role == "system":
            parts.append(f"[System]: {content}")
        elif msg.role == "user":
            parts.append(f"[User]: {content}")
        elif msg.role == "assistant":
            parts.append(f"[Assistant]: {content}")
    
    return "\n".join(parts)

def generate_openai_id(prefix: str = "chatcmpl") -> str:
    """Generate OpenAI-compatible response ID"""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"

def get_timestamp() -> int:
    """Get current Unix timestamp"""
    return int(time.time())

def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars ≈ 1 token for English)"""
    return max(1, len(text) // 4) if text else 0