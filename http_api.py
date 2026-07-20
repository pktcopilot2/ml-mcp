"""Local HTTP wrapper around the ML tools, for the Laravel chatbot-ai app.

This is a thin sibling to server.py (the stdio MCP server used by Claude
Code) — both import the same tool functions from `tools.py` so the two
transports can never drift out of sync, same pattern as
grk-mcp/irim-mcp/idms_mcp/docs-mcp. Run with:

    ./.venv/Scripts/uvicorn http_api:app --host 127.0.0.1 --port 8769

Intended for localhost-only use by the chatbot-ai Laravel app. Protected by
a shared bearer token (ML_API_TOKEN in .env) since it's reachable over the
network, unlike the stdio MCP server.

execute_python is deliberately NOT exposed here: letting an end-user-facing
LLM run arbitrary Python (even sandboxed, see code_executor.py's warning) is
a materially bigger risk surface than the curated train/predict tools —
same reasoning grk-mcp/irim-mcp use to exclude run_readonly_query from their
HTTP bridge.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import oidc_guard
import tools
from server import mcp

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

ML_API_TOKEN = os.environ.get("ML_API_TOKEN", "")

app = FastAPI(title="ML Tools API", version="1.0.0")
_bearer = HTTPBearer(auto_error=False)


def require_token(creds: HTTPAuthorizationCredentials | None = Security(_bearer)) -> None:
    if creds is None:
        raise HTTPException(status_code=401, detail="Token tidak ada")

    # OIDC mode: per-user SSO JWTs replace the shared static token entirely
    # (see oidc_guard.py). The two modes are exclusive on purpose — accepting
    # either at once would let a leaked static token bypass the SSO gate.
    if oidc_guard.enabled():
        try:
            oidc_guard.validate_token(creds.credentials)
        except oidc_guard.OidcRejected as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        return

    if not ML_API_TOKEN:
        # No token configured: refuse to serve rather than silently running open.
        raise HTTPException(status_code=500, detail="ML_API_TOKEN belum dikonfigurasi di .env")
    if creds.credentials != ML_API_TOKEN:
        raise HTTPException(status_code=401, detail="Token tidak valid")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Generic MCP-style endpoints, used by the chatbot-ai "master data MCP server"
# module: any server registered there must expose GET /mcp/tools (schema
# discovery) and POST /mcp/call (invocation).
# ---------------------------------------------------------------------------

MCP_EXPOSED_TOOLS: dict[str, Any] = {
    fn.__name__: fn
    for fn in (
        tools.list_datasets,
        tools.get_dataset_summary,
        tools.ingest_dataset,
        tools.delete_dataset,
        tools.list_ml_catalog,
        tools.train_model,
        tools.predict_with_model,
        tools.list_trained_models,
        tools.delete_model,
    )
}


class McpCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


@app.get("/mcp/tools", dependencies=[Depends(require_token)])
async def mcp_tools() -> list[dict[str, Any]]:
    """Tool schemas (name/description/parameters JSON Schema), derived from the
    same FastMCP registrations as the stdio server so they can never drift."""
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        }
        for tool in await mcp.list_tools()
        if tool.name in MCP_EXPOSED_TOOLS
    ]


@app.post("/mcp/call", dependencies=[Depends(require_token)])
def mcp_call(body: McpCallRequest) -> Any:
    fn = MCP_EXPOSED_TOOLS.get(body.name)

    if fn is None:
        raise HTTPException(status_code=404, detail=f"Tool '{body.name}' tidak dikenal.")

    try:
        return fn(**body.arguments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=f"Argumen tidak valid: {exc}") from exc
