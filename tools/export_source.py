"""Create a clean repository ZIP, including CI but excluding local artifacts."""

from pathlib import Path
import argparse
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=root / "dist/salunblo-repository.zip"
    )
    args = parser.parse_args()
    files = [
        ".gitignore",
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "LICENSING.md",
        "THIRD_PARTY.md",
    ]
    patterns = (
        "src/salunblo/**/*.py",
        "src/salunblo/_vendor/**/LICENSE",
        "src/salunblo/_vendor/*-LICENSE.txt",
        "src/salunblo/_vendor/README.md",
        "tests/*.py",
        "tools/*.py",
        "tools/*.ps1",
        "tools/requirements*.txt",
        "datasets/*.py",
        "datasets/*.md",
        "examples/*.py",
        "examples/*.md",
        "docs/*.md",
        "docs/figures/*.md",
        "docs/figures/*.svg",
        "docs/figures/*.pdf",
        "docs/figures/*.html",
        "docs/figures/*.css",
        "assets/*.png",
        "benchmarks/*.md",
        "benchmarks/*.csv",
        "benchmarks/*.json",
        "benchmarks/deepgaze-release-reference.json.gz",
        "benchmarks/*.png",
        ".github/workflows/*.yml",
    )
    for pattern in patterns:
        files.extend(p.relative_to(root).as_posix() for p in root.glob(pattern))
    destination = args.output
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(files)):
            archive.write(root / name, "Salunblo/" + name)
    print(destination)


if __name__ == "__main__":
    main()
