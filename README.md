# gwapi

An OpenAI-compatible REST API wrapper for **Google Gemini**, built with FastAPI. Drop-in replacement for OpenAI's chat completions API — just point your existing OpenAI SDK or tool at this server instead.

## Features

- **OpenAI-compatible** — works with any client that supports the OpenAI chat completions API
- **Streaming support** — Server-Sent Events (SSE) for real-time token streaming
- **Session management** — persistent multi-turn chat sessions
- **Docker ready** — includes a production-grade Dockerfile with health checks
- **Auto cookie refresh** — keeps the Gemini session alive in the background

## How It Works

`gwapi` uses [`gemini-webapi`](https://github.com/HanaokaYuzu/Gemini-API) to communicate with Google Gemini via browser cookies, then wraps its responses in the OpenAI chat completions format. No API key required — just your Gemini session cookies.

## Prerequisites

- Python 3.11+
- A Google account with access to [Gemini](https://gemini.google.com)

## Setup

### 1. Get your Gemini cookies

1. Open [gemini.google.com](https://gemini.google.com) in your browser and sign in
2. Open DevTools → **Application** (or **Storage**) → **Cookies**
3. Copy the values for:
   - `__Secure-1PSID` → this is your `GEMINI_PSID`
   - `__Secure-1PSIDTS` → this is your `GEMINI_PSIDTS`

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your cookie values:

```env
GEMINI_PSID=your_cookie_value_here
GEMINI_PSIDTS=your_cookie_value_here
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the server

```bash
python main.py
```

The server starts at `http://localhost:8000`. Visit `http://localhost:8000/docs` for the interactive API docs.

## Docker

```bash
docker build -t gwapi .
docker run -d \
  -p 8000:8000 \
  -e GEMINI_PSID=your_psid \
  -e GEMINI_PSIDTS=your_psidts \
  gwapi
```

## API Reference

### Health

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Basic health check |
| `GET` | `/health` | Detailed health check with Gemini connection status |

### OpenAI-Compatible Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/v1/models` | List available Gemini models |
| `POST` | `/v1/chat/completions` | Chat completions (streaming supported) |
| `POST` | `/v1/chat/sessions` | Create a persistent chat session |
| `POST` | `/v1/chat/sessions/{session_id}/messages` | Continue a chat session |

### Chat Completions

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-pro",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

**Streaming:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-pro",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true
  }'
```

### Using with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # gwapi doesn't require an API key
)

response = client.chat.completions.create(
    model="gemini-pro",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

## Configuration

All settings are loaded from environment variables or a `.env` file.

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_PSID` | *(required)* | `__Secure-1PSID` cookie value |
| `GEMINI_PSIDTS` | *(optional)* | `__Secure-1PSIDTS` cookie value |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `DEFAULT_MODEL` | `unspecified` | Fallback model when none is specified |
| `REQUESTS_PER_MINUTE` | `60` | Basic rate limit |
| `COOKIE_PATH` | *(optional)* | Path for cookie persistence (useful in Docker) |

## Project Structure

```
gwapi/
├── main.py          # FastAPI app, endpoints, streaming logic
├── adapters.py      # OpenAI ↔ Gemini data model conversions
├── config.py        # Settings via pydantic-settings
├── requirements.txt # Python dependencies
├── Dockerfile       # Container setup
├── .env.example     # Environment variable template
└── test.py          # Basic connection test
```

## Testing

Use `test.py` to verify your cookies work before starting the server:

```bash
python test.py
```

## Notes

- `gemini-webapi` is an unofficial library and may break if Google changes its web interface
- Cookies expire over time; the server auto-refreshes them in the background, but you may need to update them manually if the session ends
- OpenAI parameters like `temperature`, `top_p`, and `frequency_penalty` are accepted in requests but are not forwarded to Gemini (which does not expose these controls via the web API)

## License

[MIT](https://opensource.org/licenses/MIT) © [py7hon](https://github.com/py7hon)