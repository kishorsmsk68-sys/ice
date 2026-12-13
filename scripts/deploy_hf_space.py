"""One-command Hugging Face Docker Space deployer for ICE Cloud 2.0 ($0, no card)."""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

from huggingface_hub import HfApi

SPACE_DIR = Path(__file__).resolve().parent.parent / "deploy" / "hf_space"


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy ICE Cloud 2.0 to a Hugging Face Docker Space.")
    parser.add_argument("--space-name", default="ice-cloud-2", help="Space name under your HF username")
    parser.add_argument("--public", action="store_true", help="Make the Space public (default: private)")
    parser.add_argument("--api-token", default="", help="ICE_CLOUD_API_TOKEN secret (auto-generated if omitted)")
    args = parser.parse_args()

    api = HfApi()
    try:
        user_info = api.whoami()
    except Exception as exc:
        raise SystemExit(
            "Not logged in to Hugging Face. Run:\n"
            "  D:\\ice\\.venv\\Scripts\\python.exe -m huggingface_hub.commands.huggingface_cli login\n"
            "or set $env:HF_TOKEN='hf_...' and re-run this script."
        ) from exc

    username = user_info["name"]
    repo_id = f"{username}/{args.space_name}"
    ice_token = args.api_token.strip() or os.environ.get("ICE_CLOUD_API_TOKEN", "").strip() or secrets.token_urlsafe(32)

    print(f"Creating/updating Space: {repo_id} (private={not args.public})...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=not args.public,
        exist_ok=True,
    )
    api.add_space_secret(repo_id=repo_id, key="ICE_CLOUD_API_TOKEN", value=ice_token)
    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy ICE Cloud 2.0",
    )

    space_url = f"https://{username}-{args.space_name}.hf.space"
    print("\nDeployment pushed! Wait ~2 minutes for Docker build on Hugging Face.")
    print(f"Space URL : https://huggingface.co/spaces/{repo_id}")
    print(f"API URL   : {space_url}")
    print(f"API Token : {ice_token}")
    print("\nThen connect your laptop with:")
    print(f'  D:\\ice\\scripts\\start_with_cloud.ps1 -CloudUrl "{space_url}" -ApiToken "{ice_token}"')


if __name__ == "__main__":
    main()
