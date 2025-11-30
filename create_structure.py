"""Create the project directory structure and placeholder files for PRODIGY_ML_03.
This script uses pathlib and os and is safe to run multiple times.
"""
from pathlib import Path
import os

ROOT = Path(__file__).parent.resolve()

DIRS = [
    ROOT / "data",
    ROOT / "data" / "train",
    ROOT / "data" / "train" / "cats",
    ROOT / "data" / "train" / "dogs",
    ROOT / "data" / "test",
    ROOT / "data" / "processed",
    ROOT / "notebooks",
    ROOT / "src",
    ROOT / "models",
    ROOT / "outputs",
]

FILES = [
    ROOT / "README.md",
    ROOT / "requirements.txt",
    ROOT / ".gitignore",
    ROOT / "src" / "__init__.py",
    ROOT / "src" / "data_utils.py",
    ROOT / "src" / "train.py",
    ROOT / "src" / "inference.py",
    ROOT / "notebooks" / "svm_image_classification.ipynb",
    ROOT / "models" / "svm_model.joblib",
    ROOT / "outputs" / "predictions.csv",
]

NOTEBOOK_TEMPLATE = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {"language": "markdown"},
            "source": [
                "# SVM Image Classification\n",
                "Notebook for exploring SVM-based image classification (cats vs dogs)."
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Add data loading, preprocessing, feature extraction and SVM training here\n",
                "print('Hello from notebook')"
            ]
        }
    ],
    "metadata": {"kernelspec": {"name": "python3", "language": "python"}},
    "nbformat": 4,
    "nbformat_minor": 2
}

GITIGNORE_CONTENT = """
__pycache__/
*.pyc
*.pkl
*.joblib
venv/
.env
.DS_Store
.ipynb_checkpoints/
"""

REQUIREMENTS_CONTENT = """
numpy
pandas
scikit-learn
joblib
opencv-python
matplotlib
"""

README_CONTENT = """# PRODIGY_ML_03

SVM image classification project (cats vs dogs).
"""

SRC_TEMPLATES = {
    "src/data_utils.py": """""""Utilities for loading and preprocessing images for SVM models."""""",
    "src/train.py": """""""Training script to extract features and train an SVM model."""""",
    "src/inference.py": """""""Inference utilities to load a trained SVM and make predictions."""""",
}


def safe_mkdir(path: Path):
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def safe_touch(path: Path, content: str = ""):
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(content, encoding="utf-8")


def write_notebook(path: Path):
    import json
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(json.dumps(NOTEBOOK_TEMPLATE, indent=2), encoding="utf-8")


if __name__ == "__main__":
    for d in DIRS:
        safe_mkdir(d)

    # Create files
    safe_touch(ROOT / "README.md", README_CONTENT)
    safe_touch(ROOT / "requirements.txt", REQUIREMENTS_CONTENT)
    safe_touch(ROOT / ".gitignore", GITIGNORE_CONTENT)

    # src templates
    for rel, content in SRC_TEMPLATES.items():
        safe_touch(ROOT / rel, content)

    write_notebook(ROOT / "notebooks" / "svm_image_classification.ipynb")

    # placeholders
    safe_touch(ROOT / "models" / "svm_model.joblib", "")
    safe_touch(ROOT / "outputs" / "predictions.csv", "")

    print(f"Project scaffold created or verified at: {ROOT}")
