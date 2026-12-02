"""Publish a folder to a private Hugging Face dataset/model repo with a card.

Usage: HF_TOKEN=... python pipelines/hf_publish.py --repo <owner/name> --kind dataset --folder <dir> --card <README.md>
The token is read from the environment only and is never written to disk or logs.
"""
import argparse
import os
import sys

from huggingface_hub import HfApi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--kind", choices=["dataset", "model"], required=True)
    ap.add_argument("--folder", default="", help="omit to update the card only")
    ap.add_argument("--card", required=True)
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type=a.kind, private=not a.public, exist_ok=True)
    if a.folder:
        api.upload_folder(repo_id=a.repo, repo_type=a.kind, folder_path=a.folder, commit_message="Update artifacts")
    api.upload_file(path_or_fileobj=a.card, path_in_repo="README.md", repo_id=a.repo, repo_type=a.kind,
                    commit_message="Update card")
    print("published", a.kind, a.repo, "private" if not a.public else "public")
    return 0


if __name__ == "__main__":
    sys.exit(main())
