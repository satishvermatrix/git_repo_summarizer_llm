"""Application configuration."""
import os

from dotenv import load_dotenv

load_dotenv()


def get_nebius_api_key() -> str:
    """Get Nebius API key from environment."""
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        raise ValueError(
            "NEBIUS_API_KEY environment variable is not set. "
        )
    return key


# Nebius API configuration
NEBIUS_API_BASE = "https://api.tokenfactory.nebius.com/v1"
# Llama 3.3 70B: strong reasoning, 128k context, good for summarization
NEBIUS_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# Context management: ~4 chars per token, 100k context -> ~400k chars safe
# We use ~80k chars (~20k tokens) for repo content to leave room for prompt + response
MAX_REPO_CONTENT_CHARS = 80_000

# GitHub API
GITHUB_API_BASE = "https://api.github.com"
