"""GitHub repository fetching and content extraction for LLM summarization."""

import re
from dataclasses import dataclass
from typing import Optional

import httpx

from app.config import GITHUB_API_BASE, MAX_REPO_CONTENT_CHARS

# Directories and files to skip (low signal, often huge)
SKIP_DIRS = {
    "node_modules",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".env",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "vendor",
    "target",  # Rust
    ".gradle",
    ".idea",
    ".vscode",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    "site-packages",
}

# Files to skip (lock files, binaries, generated)
SKIP_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lockb",
    "Cargo.lock",
    "go.sum",
    "poetry.lock",
    "Pipfile.lock",
}

# Binary/extensions to skip
SKIP_EXTENSIONS = {
    ".pyc", ".pyo", ".so", ".dll", ".dylib",
    ".exe", ".bin", ".o", ".a", ".lib",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp",
    ".pdf", ".woff", ".woff2", ".ttf", ".eot",
    ".mp3", ".mp4", ".wav", ".ogg",
    ".zip", ".tar", ".gz", ".rar",
}

# High-priority files (include first, full content)
PRIORITY_FILES = [
    "readme", "readme.md", "readme.txt", "readme.rst",
    "package.json", "pyproject.toml", "requirements.txt",
    "setup.py", "setup.cfg", "cargo.toml", "go.mod",
    "composer.json", "gemfile", "build.gradle", "pom.xml",
]

# Config files that reveal tech stack
CONFIG_FILES = [
    "dockerfile", "docker-compose.yml", ".dockerignore",
    "tsconfig.json", "webpack.config.js", "vite.config",
    "jest.config", "pytest.ini", ".eslintrc", ".prettierrc",
]


@dataclass
class RepoInfo:
    """Parsed GitHub repository info."""
    owner: str
    repo: str
    branch: str


def parse_github_url(url: str) -> Optional[RepoInfo]:
    """
    Parse a GitHub URL into owner, repo, and optional branch.
    Supports: https://github.com/owner/repo, https://github.com/owner/repo/tree/branch
    """
    url = url.strip().rstrip("/")
    # Match: github.com/owner/repo or github.com/owner/repo/tree/branch
    match = re.search(
        r"github\.com[/:]([^/]+)/([^/]+?)(?:\.git)?(?:/tree/([^/#]+))?/?$",
        url,
        re.IGNORECASE,
    )
    if not match:
        return None
    owner, repo, branch = match.group(1), match.group(2), match.group(3)
    if not branch:
        branch = "HEAD"
    return RepoInfo(owner=owner, repo=repo, branch=branch)


def _should_skip(path: str, name: str, item_type: str) -> bool:
    """Check if a path should be skipped."""
    if item_type == "tree":
        return any(part in SKIP_DIRS for part in path.lower().split("/"))
    # It's a blob (file)
    if name.lower() in SKIP_FILES:
        return True
    for ext in SKIP_EXTENSIONS:
        if name.lower().endswith(ext):
            return True
    for part in path.lower().split("/"):
        if part in SKIP_DIRS:
            return True
    return False


def _priority_score(path: str, name: str) -> int:
    """
    Higher score = include earlier. Priority: README > deps > config > source.
    """
    lower_name = name.lower()
    lower_path = path.lower()
    if lower_name in [p for p in PRIORITY_FILES]:
        return 100
    for pf in PRIORITY_FILES:
        if lower_name.startswith(pf) or pf in lower_name:
            return 90
    for cf in CONFIG_FILES:
        if cf in lower_name or cf in lower_path:
            return 70
    # Source files
    src_extensions = (".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".kt", ".rb")
    if any(lower_name.endswith(ext) for ext in src_extensions):
        return 50
    return 10


async def fetch_repo_tree(client: httpx.AsyncClient, owner: str, repo: str, branch: str) -> list[dict]:
    """Fetch recursive tree from GitHub. Uses default branch if branch is HEAD."""
    # Get default branch if HEAD
    if branch == "HEAD":
        repo_resp = await client.get(f"{GITHUB_API_BASE}/repos/{owner}/{repo}")
        repo_resp.raise_for_status()
        branch = repo_resp.json().get("default_branch", "main")

    tree_resp = await client.get(
        f"{GITHUB_API_BASE}/repos/{owner}/{repo}/git/trees/{branch}",
        params={"recursive": "1"},
    )
    tree_resp.raise_for_status()
    return tree_resp.json().get("tree", [])


async def fetch_file_content(client: httpx.AsyncClient, owner: str, repo: str, path: str, branch: str) -> Optional[str]:
    """Fetch raw file content. Returns None if file is binary or too large."""
    if branch == "HEAD":
        branch = "main"  # Fallback; ideally we'd get default branch
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
    resp = await client.get(url)
    if resp.status_code != 200:
        return None
    content = resp.text
    # Skip if looks binary
    if "\x00" in content or len(content) > 100_000:
        return None
    # Check for non-UTF8
    try:
        content.encode("utf-8")
    except UnicodeDecodeError:
        return None
    return content


def build_directory_tree(tree: list[dict]) -> str:
    """Build a human-readable directory tree from GitHub tree response."""
    paths = [
        item["path"]
        for item in tree
        if item["type"] == "blob"
        and not _should_skip(item["path"], item["path"].split("/")[-1], "blob")
    ]
    if not paths:
        return "(no files)"
    paths.sort()
    lines = []
    seen_dirs: set[str] = set()
    for p in paths:
        parts = p.split("/")
        for i in range(1, len(parts)):
            dir_path = "/".join(parts[:i])
            if dir_path not in seen_dirs:
                seen_dirs.add(dir_path)
                indent = "  " * (i - 1)
                lines.append(f"{indent}{parts[i - 1]}/")
        indent = "  " * (len(parts) - 1)
        lines.append(f"{indent}{parts[-1]}")
    return "\n".join(lines[:500])  # Cap tree size


async def extract_repo_content(github_url: str) -> str:
    """
    Extract and prioritize repository content for LLM summarization.
    Returns a string that fits within context limits.
    """
    info = parse_github_url(github_url)
    if not info:
        raise ValueError(f"Invalid GitHub URL: {github_url}")

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        # Resolve default branch if needed
        if info.branch == "HEAD":
            repo_resp = await client.get(f"{GITHUB_API_BASE}/repos/{info.owner}/{info.repo}")
            if repo_resp.status_code == 404:
                raise ValueError("Repository not found or is private")
            repo_resp.raise_for_status()
            info = RepoInfo(info.owner, info.repo, repo_resp.json().get("default_branch", "main"))

        try:
            tree = await fetch_repo_tree(client, info.owner, info.repo, info.branch)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ValueError("Repository not found or is private")
            raise
        blobs = [t for t in tree if t["type"] == "blob" and not _should_skip(t["path"], t["path"].split("/")[-1], "blob")]

        # Sort by priority
        blobs.sort(key=lambda b: (-_priority_score(b["path"], b["path"].split("/")[-1]), b["path"]))

        parts = []
        total_chars = 0

        # 1. Directory tree (compact overview)
        tree_str = build_directory_tree(tree)
        tree_section = f"## Directory Structure\n```\n{tree_str}\n```\n\n"
        parts.append(tree_section)
        total_chars += len(tree_section)

        # 2. Fetch high-priority file contents
        for blob in blobs:
            if total_chars >= MAX_REPO_CONTENT_CHARS:
                break
            path = blob["path"]
            name = path.split("/")[-1]
            content = await fetch_file_content(client, info.owner, info.repo, path, info.branch)
            if content is None:
                continue
            # Truncate very long files
            max_file = 8000
            if len(content) > max_file:
                content = content[:max_file] + "\n\n... (truncated)"
            section = f"## {path}\n```\n{content}\n```\n\n"
            if total_chars + len(section) > MAX_REPO_CONTENT_CHARS:
                remaining = MAX_REPO_CONTENT_CHARS - total_chars - 50
                if remaining > 200:
                    section = f"## {path}\n```\n{content[:remaining]}\n... (truncated)\n```\n\n"
            parts.append(section)
            total_chars += len(section)
            if total_chars >= MAX_REPO_CONTENT_CHARS:
                break

        return "".join(parts)
