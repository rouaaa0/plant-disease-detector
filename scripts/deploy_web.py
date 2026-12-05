"""Upload web/ (the in-browser demo) to a free static Hugging Face Space.

Needs a one-time `hf auth login`. Usage: .venv/bin/python scripts/deploy_web.py
"""

from pathlib import Path

from huggingface_hub import HfApi

WEB = Path(__file__).resolve().parents[1] / "web"

api = HfApi()
repo = f"{api.whoami()['name']}/plant-disease-detector"
# Static Spaces are free: the model runs in the visitor's browser (ONNX Runtime Web).
api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path=str(WEB), repo_id=repo, repo_type="space",
                  commit_message="Update in-browser demo")
print(f"Live: https://{repo.replace('/', '-').lower()}.static.hf.space")
