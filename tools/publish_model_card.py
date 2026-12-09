"""Validate and publish the Salunblo Hugging Face model card and its figures."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import CommitOperationAdd, HfApi, ModelCard, hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "luqqasek/Salunblo"
# Explicit allowlist: this command cannot upload weights, profiles or datasets.
FILES = {
    "README.md": "docs/huggingface-model-card.md",
    "assets/personalization.png": "assets/personalization.png",
    "assets/selective-blur.png": "assets/selective-blur.png",
    "assets/architecture.svg": "docs/figures/salunblo-architecture-detailed.svg",
    "assets/architecture.pdf": "docs/figures/salunblo-architecture-detailed.pdf",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_publication(api, parent, revision):
    before = api.model_info(REPO_ID, revision=parent, files_metadata=True)
    after = api.model_info(REPO_ID, revision=revision, files_metadata=True)
    uploaded_sources = {
        target: digest(ROOT / source) for target, source in FILES.items()
    }
    for target, expected_hash in uploaded_sources.items():
        downloaded = hf_hub_download(REPO_ID, target, revision=revision)
        if digest(downloaded) != expected_hash:
            raise RuntimeError(f"Published file differs: {target}")

    # The Hub can append LFS rules when new images are uploaded. Permit only
    # those exact additions for the explicitly published documentation paths.
    attrs_before = (
        Path(hf_hub_download(REPO_ID, ".gitattributes", revision=parent))
        .read_text()
        .splitlines()
    )
    attrs_after = (
        Path(hf_hub_download(REPO_ID, ".gitattributes", revision=revision))
        .read_text()
        .splitlines()
    )
    added_rules = attrs_after[len(attrs_before) :]
    allowed_rules = {
        f"{target} filter=lfs diff=lfs merge=lfs -text" for target in FILES
    }
    if (
        attrs_after[: len(attrs_before)] != attrs_before
        or not set(added_rules) <= allowed_rules
    ):
        raise RuntimeError("Unexpected change to Hub storage rules")
    allowed = set(FILES) | {".gitattributes"}
    protected_before = {
        f.rfilename: f.blob_id for f in before.siblings if f.rfilename not in allowed
    }
    protected_after = {
        f.rfilename: f.blob_id for f in after.siblings if f.rfilename not in allowed
    }
    if protected_after != protected_before or after.private != before.private:
        raise RuntimeError("Unexpected change outside the documentation file list")
    receipt = {
        "repo_id": REPO_ID,
        "parent": parent,
        "commit": revision,
        "url": f"https://huggingface.co/{REPO_ID}/commit/{revision}",
        "files_sha256": uploaded_sources,
        "added_documentation_storage_rules": added_rules,
        "other_files_unchanged": True,
        "private": after.private,
    }
    output = ROOT / "output/huggingface"
    output.mkdir(parents=True, exist_ok=True)
    (output / "publication.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Published and verified: {receipt['url']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="Commit the five documentation files"
    )
    parser.add_argument(
        "--expected-parent", help="Require this current Hub commit before publishing"
    )
    args = parser.parse_args()
    for source in FILES.values():
        if not (ROOT / source).is_file():
            raise FileNotFoundError(source)

    card = ModelCard.load(ROOT / FILES["README.md"])
    card.validate()
    for snippet in re.findall(r"```python\n(.*?)```", card.content, re.S):
        ast.parse(snippet)

    api = HfApi()
    before = api.model_info(REPO_ID, files_metadata=True)
    if args.expected_parent and before.sha != args.expected_parent:
        raise RuntimeError(
            f"Hub changed: expected {args.expected_parent}, found {before.sha}"
        )
    print(f"Repository: {REPO_ID}; current revision: {before.sha}")
    for target, source in FILES.items():
        print(f"  {source} -> {target} ({(ROOT / source).stat().st_size:,} bytes)")
    if not args.publish:
        print("Validated. Add --publish to commit these documentation files.")
        return

    result = api.create_commit(
        repo_id=REPO_ID,
        parent_commit=before.sha,
        commit_message="Expand model card with architecture, examples and evaluation",
        operations=[
            CommitOperationAdd(path_in_repo=target, path_or_fileobj=ROOT / source)
            for target, source in FILES.items()
        ],
    )
    verify_publication(api, before.sha, result.oid)


if __name__ == "__main__":
    main()
