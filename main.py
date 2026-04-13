import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from loguru import logger

from gemini_webapi import GeminiClient, set_log_level
from gemini_webapi.constants import Model as GeminiModelEnum

from config import settings
from adapters import (
    ChatCompletionRequest, ChatCompletionResponse, Choice, OpenAIChatMessage,
    ChatCompletionChunk, StreamChoice,
    gemini_to_openai_text, openai_messages_to_gemini_prompt,
    generate_openai_id, get_timestamp, estimate_tokens
)

# Configure logging - FIXED: handle gemini_webapi logger quirk
try:
    set_log_level(settings.log_level.upper())
except (ValueError, KeyError):
    # Ignore handler errors - we'll use our own loguru config
    pass

# Configure our own loguru logger
logger.remove()  # Remove default handler
logger.add(
    lambda msg: print(msg, end=""),
    level=settings.log_level.upper(),
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)

# Global client instance
gemini_client: Optional[GeminiClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: init/shutdown Gemini client"""
    global gemini_client
    
    logger.info("🚀 Starting Gemini OpenAI-Compatible Server...")
    
    try:
        # Initialize GeminiClient with cookies from env
        gemini_client = GeminiClient(
            settings.gemini_psid,
            settings.gemini_psidts,
            proxy=None
        )
        await gemini_client.init(
            timeout=30,
            auto_close=False,      # Keep alive for server use
            close_delay=300,       # 5 min idle before auto-close
            auto_refresh=True      # Auto-refresh cookies in background
        )
        logger.info("✅ Gemini client initialized")
        
        # List available models for logging
        models = gemini_client.list_models()
        if models:
            logger.info(f"📦 Available models: {[m.model_name for m in models]}")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize Gemini client: {e}")
        raise
    
    yield
    
    # Shutdown cleanup
    logger.info("🔌 Shutting down Gemini client...")
    if gemini_client:
        await gemini_client.close()


# Initialize FastAPI
app = FastAPI(
    title="Gemini OpenAI-Compatible API",
    description="OpenAI-compatible REST API wrapper for Google Gemini via gemini_webapi",
    version="1.0.0",
    lifespan=lifespan
)


# ============ Health & Info Endpoints ============

@app.get("/")
async def root():
    """Root health check"""
    return {
        "status": "healthy",
        "service": "gemini-openai-api",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "ok",
        "gemini_connected": bool(gemini_client and getattr(gemini_client, '_initialized', False)),
        "timestamp": get_timestamp()
    }


# ============ OpenAI-Compatible Endpoints ============

@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI format)"""
    if not gemini_client:
        raise HTTPException(503, "Gemini client not initialized")
    
    try:
        models = gemini_client.list_models()
        
        # Map to OpenAI format
        openai_models = []
        for model in models:
            openai_models.append({
                "id": model.model_name,
                "object": "model",
                "created": get_timestamp(),
                "owned_by": "google",
                "permission": [],
                "root": model.model_name,
                "parent": None
            })
        
        # Fallback if no models detected
        if not openai_models:
            openai_models.append({
                "id": settings.default_model,
                "object": "model", 
                "created": get_timestamp(),
                "owned_by": "google",
                "permission": [],
                "root": settings.default_model,
                "parent": None
            })
        
        return {"object": "list", "data": openai_models}
        
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(500, f"Failed to list models: {str(e)}")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, req: Request):
    """Chat completions endpoint (OpenAI-compatible)"""
    if not gemini_client:
        raise HTTPException(503, "Gemini client not initialized")
    
    request_id = generate_openai_id()
    created = get_timestamp()
    
    try:
        prompt = openai_messages_to_gemini_prompt(request.messages)
        model_name = request.model if request.model != "gemini-pro" else settings.default_model
        
        if request.stream:
            return StreamingResponse(
                stream_chat_response(request_id, created, model_name, prompt, request),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no"
                }
            )
        else:
            response = await gemini_client.generate_content(
                prompt,
                model=model_name,
                temporary=True
            )
            
            openai_message = OpenAIChatMessage(
                role="assistant",
                content=gemini_to_openai_text(response)
            )
            
            return ChatCompletionResponse(
                id=request_id,
                created=created,
                model=model_name,
                choices=[
                    Choice(
                        index=0,
                        message=openai_message,
                        finish_reason="stop"
                    )
                ],
                usage={
                    "prompt_tokens": estimate_tokens(prompt),
                    "completion_tokens": estimate_tokens(response.text),
                    "total_tokens": estimate_tokens(prompt) + estimate_tokens(response.text)
                }
            )
            
    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(500, f"Generation failed: {str(e)}")


async def stream_chat_response(
    request_id: str,
    created: int,
    model_name: str,
    prompt: str,
    request: ChatCompletionRequest
) -> AsyncGenerator[str, None]:
    """
    Generator for streaming chat responses (Server-Sent Events format).
    FIXED: Proper JSON serialization for SSE chunks.
    """
    try:
        async for chunk in gemini_client.generate_content_stream(
            prompt,
            model=model_name,
            temporary=True
        ):
            if chunk.text_delta:
                # Build OpenAI-compatible chunk object
                sse_chunk = ChatCompletionChunk(
                    id=request_id,
                    created=created,
                    model=model_name,
                    choices=[
                        StreamChoice(
                            index=0,
                            delta={"role": "assistant", "content": chunk.text_delta},
                            finish_reason=None
                        )
                    ]
                )
                # Serialize to JSON and format as SSE
                yield f"data: {sse_chunk.model_dump_json()}\n\n"
        
        # Final chunk with finish_reason
        final_chunk = ChatCompletionChunk(
            id=request_id,
            created=created,
            model=model_name,
            choices=[
                StreamChoice(
                    index=0,
                    delta={},
                    finish_reason="stop"
                )
            ]
        )
        yield f"data: {final_chunk.model_dump_json()}\n\n"
        
        # SSE termination marker
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"Streaming error: {e}")
        error_payload = {"error": {"message": f"Streaming failed: {str(e)}", "type": "stream_error"}}
        yield f"data: {json.dumps(error_payload)}\n\n"
        yield "data: [DONE]\n\n"

# ============ Optional: Session Management ============

@app.post("/v1/chat/sessions")
async def create_session(request: ChatCompletionRequest):
    """Create a persistent chat session (multi-turn)"""
    if not gemini_client:
        raise HTTPException(503, "Gemini client not initialized")
    
    try:
        chat = gemini_client.start_chat(model=request.model)
        prompt = openai_messages_to_gemini_prompt(request.messages)
        
        response = await chat.send_message(prompt, temporary=False)
        
        return {
            "session_id": chat.cid,
            "metadata": chat.metadata,  # Save this to continue later
            "response": {
                "role": "assistant",
                "content": gemini_to_openai_text(response)
            },
            "created": get_timestamp()
        }
    except Exception as e:
        logger.error(f"Session creation error: {e}")
        raise HTTPException(500, f"Failed to create session: {str(e)}")


@app.post("/v1/chat/sessions/{session_id}/messages")
async def continue_session(session_id: str, request: ChatCompletionRequest):
    """Continue an existing chat session"""
    if not gemini_client:
        raise HTTPException(503, "Gemini client not initialized")
    
    try:
        # Reconstruct chat from metadata (in production, load from DB)
        chat = gemini_client.start_chat(cid=session_id)
        prompt = openai_messages_to_gemini_prompt(request.messages[-1:])
        
        response = await chat.send_message(prompt, temporary=False)
        
        return {
            "role": "assistant",
            "content": gemini_to_openai_text(response)
        }
    except Exception as e:
        logger.error(f"Session continuation error: {e}")
        raise HTTPException(500, f"Failed to continue session: {str(e)}")


# ============ Error Handlers ============

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP {exc.status_code}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": exc.detail, "type": "http_error", "code": exc.status_code}}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal server error", "type": "internal_error", "code": 500}}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=True
    )