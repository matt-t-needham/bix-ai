"""Settings, read from the environment once at import. Code reads them as
`config.X` at call time, so tests can monkeypatch them."""
import os
from pathlib import Path

ANTHROPIC_URL     = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Bare Ollama host (no path). Every Ollama call derives its URL from this one knob.
OLLAMA_HOST          = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
OLLAMA_DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen4:35b-a3b")
# Offered when Ollama can't be asked what's installed.
OLLAMA_FALLBACK_MODELS = [OLLAMA_DEFAULT_MODEL]

# Local-first: a new conversation starts on the local model.
DEFAULT_MODE  = "local"
DEFAULT_MODEL = OLLAMA_DEFAULT_MODEL

DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
DB_FILE  = "bix-ai.db"   # inside DATA_DIR

MAX_BODY_BYTES     = int(os.environ.get("MAX_BODY_BYTES", "1000000"))
MAX_TOKENS         = int(os.environ.get("MAX_TOKENS_CAP", "32000"))
SUMMARY_MAX_TOKENS = int(os.environ.get("SUMMARY_MAX_TOKENS", "1024"))
# Runaway backstops for the tool loop (streaming/loop.py).
LOOP_MAX_TURNS   = int(os.environ.get("LOOP_MAX_TURNS", "20"))
LOOP_MAX_SECONDS = float(os.environ.get("LOOP_MAX_SECONDS", "1200"))
# A slow local model is quiet for minutes during prompt eval; past this many
# seconds of silence the stream says it's still working.
PROGRESS_HEARTBEAT_SECONDS = float(os.environ.get("PROGRESS_HEARTBEAT_SECONDS", "5"))
# Cloudflare drops a tunnel stream after ~100 s idle; comment lines keep it open.
KEEPALIVE_SECONDS = 15.0

# Claude models offered in `api` and `pro` modes: id -> (name, USD per 1M
# input tokens, per 1M output tokens). Prices are advisory, from
# platform.claude.com as of 2026-11.
CLAUDE_MODELS = {
    "claude-opus-5-5":   ("Opus 5.5",   4.00, 20.00),
    "claude-sonnet-5-5": ("Sonnet 5.5", 2.00, 10.00),
    "claude-haiku-5-5":  ("Haiku 5.5",  0.10, 0.50),
    "claude-fable-5-2":  ("Fable 5.2",  8.00, 40.00),
}

# OpenRouter (pay-as-you-go, personal key). The key never reaches the browser.
OPENROUTER_API_KEY   = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_HOST      = os.environ.get("OPENROUTER_HOST", "https://openrouter.ai")
OPENROUTER_URL       = f"{OPENROUTER_HOST}/api/v1/chat/completions"
OPENROUTER_REFERER   = os.environ.get("OPENROUTER_REFERER", "https://ai.bix.computer")
OPENROUTER_TITLE     = os.environ.get("OPENROUTER_TITLE", "bix-ai")
OPENROUTER_DEFAULT_MODEL = os.environ.get("OPENROUTER_DEFAULT_MODEL", "qwen/qwen3-coder")
# Checked before every OpenRouter call (USD). Today's spend is summed from the
# SQLite `spend` table, so it survives restarts and log rotation.
OPENROUTER_MAX_USD_PER_REQUEST = float(os.environ.get("OPENROUTER_MAX_USD_PER_REQUEST", "0.50"))
OPENROUTER_MAX_USD_PER_DAY     = float(os.environ.get("OPENROUTER_MAX_USD_PER_DAY", "5.00"))

# Pro mode: the `claude` CLI, and the URL its MCP server calls back on.
# The CLI's built-in tools a Pro reply and its agents get, and what each is for. The run command
# (streaming/pro.py) and the `capabilities` tool (protools.py) are both built from this.
PRO_TOOLS = {
    "Agent": "start an agent on a separate piece of work",
    "Skill": "read instructions on how to work here",
    "WebSearch": "search the web",
    "WebFetch": "read a public web page (it may have to go through a `web-fetch` agent)",
}
PRO_PLUGIN_DIR  = Path(__file__).parent / "plugin"
PRO_MAX_SECONDS = float(os.environ.get("PRO_MAX_SECONDS", "1200"))   # the whole reply, agents included
CLAUDE_BIN       = os.environ.get("CLAUDE_BIN", "claude")
MCP_INTERNAL_URL = os.environ.get("MCP_INTERNAL_URL", "http://127.0.0.1:8000")
# Agents one Pro reply may run at once, until it's changed in the settings panel.
DEFAULT_MAX_AGENTS = 4
MAX_AGENTS_LIMIT   = 10

# The per-agent tool switches from mcp.bix.computer (capgate.py): the shared gate module and
# the files it reads, mounted read-only from bix-infra. Any of them unset: every tool is refused.
CAPABILITIES_MODULE_DIR = os.environ.get("CAPABILITIES_MODULE_DIR", "")
CAPABILITIES_PATH       = os.environ.get("CAPABILITIES_PATH", "")
SERVICES_PATH           = os.environ.get("SERVICES_PATH", "")
TOGGLES_PATH            = os.environ.get("TOGGLES_PATH", "")
# Matt's shared bix tools run on the host (bix-infra mcp/toold.py), reached over this Unix
# socket (sharedtools.py). Unset or unreachable: no shared tools are offered, chat goes on.
BIX_TOOLD_SOCKET        = os.environ.get("BIX_TOOLD_SOCKET", "")

# Cloudflare Access for ai.bix.computer (access.py).
ACCESS_TEAM_DOMAIN = os.environ.get("ACCESS_TEAM_DOMAIN", "bixcomputer.cloudflareaccess.com")
ACCESS_AUD         = os.environ.get("ACCESS_AUD", "")

# Build identity (GET /version), stamped by the Dockerfile.
GIT_SHA  = os.environ.get("GIT_SHA", "unknown")
BUILT_AT = os.environ.get("BUILT_AT", "unknown")
