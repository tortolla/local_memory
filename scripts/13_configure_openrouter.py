from __future__ import annotations

import argparse
import getpass
import os
import shlex
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Configure OpenRouter for the /answer RAG endpoint.")
    parser.add_argument("--model", default=None, help="OpenRouter model slug.")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--app-url", default="http://localhost:8000")
    parser.add_argument("--app-title", default="RAG Memory Service")
    parser.add_argument(
        "--api-key-env",
        default="OPENROUTER_API_KEY",
        help="Read the key from this environment variable instead of prompting.",
    )
    return parser.parse_args()


def update_env(path: Path, values: dict[str, str]) -> None:
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif ENV_EXAMPLE_PATH.exists():
        lines = ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    else:
        lines = []

    positions: dict[str, int] = {}
    for ix, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        positions[stripped.split("=", 1)[0].strip()] = ix

    if lines and lines[-1].strip():
        lines.append("")
    if not any(line.strip() == "# LLM / OpenRouter" for line in lines):
        lines.append("# LLM / OpenRouter")

    for key, value in values.items():
        rendered = f"{key}={shlex.quote(value)}"
        if key in positions:
            lines[positions[key]] = rendered
        else:
            lines.append(rendered)

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        api_key = getpass.getpass("OpenRouter API key (input hidden): ").strip()
    if not api_key:
        raise SystemExit("[ERROR] API key cannot be empty")

    model = args.model
    if not model:
        entered = input("OpenRouter model [~openai/gpt-latest]: ").strip()
        model = entered or "~openai/gpt-latest"

    update_env(ENV_PATH, {
        "LLM_PROVIDER": "openrouter",
        "LLM_API_KEY": api_key,
        "LLM_BASE_URL": args.base_url.rstrip("/"),
        "LLM_MODEL": model,
        "LLM_APP_URL": args.app_url,
        "LLM_APP_TITLE": args.app_title,
        "LLM_TIMEOUT_SECONDS": "120",
    })
    print(f"[OK] OpenRouter configured in {ENV_PATH}")
    print(f"[OK] model: {model}")
    print("[INFO] API key was saved but not printed")
    print("[INFO] restart ./serve, then use POST /answer")


if __name__ == "__main__":
    main()
