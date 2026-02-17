"""FastAPI application for GitHub repository summarization."""

import json

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator


class PrettyJSONResponse(JSONResponse):
    """JSON response with indentation for readable output."""

    def render(self, content) -> bytes:
        return json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

from app.llm_client import generate_summary
from app.repo_processor import extract_repo_content, parse_github_url

app = FastAPI(
    title="GitHub Repository Summarizer",
    description="Summarize GitHub repositories using LLM analysis",
    version="1.0.0",
    default_response_class=PrettyJSONResponse,
)


class SummarizeRequest(BaseModel):
    """Request body for /summarize endpoint."""

    github_url: str

    @field_validator("github_url")
    @classmethod
    def validate_github_url(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("github_url cannot be empty")
        parsed = parse_github_url(v.strip())
        if not parsed:
            raise ValueError("Invalid GitHub URL. Use format: https://github.com/owner/repo")
        return v.strip()


class SummarizeResponse(BaseModel):
    """Success response for /summarize endpoint."""

    summary: str
    technologies: list[str]
    structure: str


class ErrorResponse(BaseModel):
    """Error response format."""

    status: str = "error"
    message: str


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> PrettyJSONResponse:
    """Return error responses in the required format: {status, message}."""
    detail = exc.detail
    if isinstance(detail, dict) and "status" in detail and "message" in detail:
        body = detail
    else:
        body = {"status": "error", "message": str(detail)}
    return PrettyJSONResponse(status_code=exc.status_code, content=body)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> PrettyJSONResponse:
    """Return validation errors in the required format."""
    errors = exc.errors()
    if errors:
        first = errors[0]
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = first.get("msg", "Validation error")
        if loc:
            msg = f"{loc}: {msg}"
    else:
        msg = "Invalid request"
    return PrettyJSONResponse(
        status_code=400,
        content={"status": "error", "message": msg},
    )


@app.get("/")
async def root():
    """Health check / root endpoint."""
    return {"status": "ok", "message": "GitHub Repository Summarizer API"}


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        404: {"model": ErrorResponse, "description": "Repository not found"},
        500: {"model": ErrorResponse, "description": "Server error"},
        502: {"model": ErrorResponse, "description": "LLM API error"},
    },
)
async def summarize(request: SummarizeRequest):
    """
    Summarize a GitHub repository.
    Fetches repository contents, extracts key files, and uses an LLM to generate
    a human-readable summary with technologies and structure.
    """
    try:
        repo_content = await extract_repo_content(request.github_url)
    except ValueError as e:
        msg = str(e)
        status = 404 if "not found" in msg.lower() or "private" in msg.lower() else 400
        raise HTTPException(status_code=status, detail={"status": "error", "message": msg})
    except Exception as e:
        if "404" in str(e) or "Not Found" in str(e):
            raise HTTPException(
                status_code=404,
                detail={"status": "error", "message": "Repository not found or is private"},
            )
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": f"Failed to fetch repository: {str(e)}"},
        )

    if not repo_content or repo_content.strip() == "## Directory Structure\n```\n(no files)\n```\n\n":
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "message": "Repository appears empty or has no readable files"},
        )

    try:
        result = await generate_summary(repo_content)
    except ValueError as e:
        if "NEBIUS_API_KEY" in str(e):
            raise HTTPException(
                status_code=500,
                detail={"status": "error", "message": "API key not configured. Set NEBIUS_API_KEY."},
            )
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(e)})
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        try:
            err_body = e.response.json()
            msg = err_body.get("detail", err_body.get("message", str(e)))
        except Exception:
            msg = str(e)
        raise HTTPException(
            status_code=502 if status >= 500 else 400,
            detail={"status": "error", "message": f"LLM API error: {msg}"},
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": f"Failed to generate summary: {str(e)}"},
        )

    return SummarizeResponse(
        summary=result["summary"],
        technologies=result["technologies"],
        structure=result["structure"],
    )
