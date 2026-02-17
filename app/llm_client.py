"""Nebius Token Factory LLM client for generating repository summaries."""

import json
from typing import Any

import httpx

from app.config import NEBIUS_API_BASE, NEBIUS_MODEL, get_nebius_api_key

SUMMARY_SYSTEM_PROMPT = """You are an expert software analyst. Given repository contents (directory structure and key files), produce a structured JSON response with exactly these fields:

1. "summary": A human-readable 2-4 paragraph description of what the project does, its purpose, and main features. Use markdown for formatting if helpful.
2. "technologies": A JSON array of strings listing the main technologies, languages, frameworks, and key dependencies (e.g., ["Python", "FastAPI", "React"]). Include 3-10 items.
3. "structure": A brief 1-3 sentence description of the project structure (e.g., "Standard Python package with src/, tests/, docs/")."""

SUMMARY_USER_PROMPT_TEMPLATE = """Analyze this GitHub repository and produce the JSON response.

Repository content:

{content}

Respond with ONLY valid JSON in this exact format (no markdown code blocks, no extra text):
{{"summary": "...", "technologies": ["...", "..."], "structure": "..."}}"""


async def generate_summary(repo_content: str) -> dict[str, Any]:
    """
    Call Nebius LLM to generate repository summary.
    Returns dict with keys: summary, technologies, structure.
    """
    api_key = get_nebius_api_key()
    user_prompt = SUMMARY_USER_PROMPT_TEMPLATE.format(content=repo_content)

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{NEBIUS_API_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": NEBIUS_MODEL,
                "messages": [
                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": 2048,
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
            },
        )
        response.raise_for_status()
        data = response.json()

    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)

    # Validate and normalize response
    summary = parsed.get("summary", "")
    technologies = parsed.get("technologies", [])
    structure = parsed.get("structure", "")

    if not isinstance(technologies, list):
        technologies = [str(t) for t in [technologies]] if technologies else []

    return {
        "summary": str(summary),
        "technologies": [str(t) for t in technologies],
        "structure": str(structure),
    }
