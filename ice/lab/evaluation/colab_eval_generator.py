import json
import os
from pathlib import Path

class ColabEvalGenerator:
    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_notebook(
        self,
        candidate_sha256: str,
        output_filename: str = "ice_qlora_evaluation.ipynb"
    ) -> str:
        
        cells = [
            self._code_cell([
                "# Mount Google Drive to save/load bundles and candidates",
                "from google.colab import drive",
                "drive.mount('/content/drive')"
            ]),
            self._markdown_cell([
                "## 1. Install Dependencies"
            ]),
            self._code_cell([
                "!pip install -q transformers==4.45.0 peft==0.12.0 accelerate==0.34.0 bitsandbytes==0.50.1"
            ]),
            self._markdown_cell([
                "## 2. Write the Evaluation Script"
            ]),
            self._code_cell(
                ["%%writefile colab_evaluate.py"] + Path(r"d:\ice\ice\lab\evaluation\colab_evaluate.py").read_text(encoding="utf-8").splitlines()
            ),
            self._markdown_cell([
                "## 3. Run Evaluation Pipeline"
            ]),
            self._code_cell([
                f"!python colab_evaluate.py \\",
                f"  --candidate_sha256 '{candidate_sha256}' \\",
                f"  --candidate_dir '/content/drive/MyDrive' \\",
                f"  --output_dir './'"
            ]),
            self._markdown_cell([
                "## 4. Copy Evaluation Artifact to Drive"
            ]),
            self._code_cell([
                "!cp ./evaluation_artifact.json /content/drive/MyDrive/ || echo 'Drive copy failed. Please download evaluation_artifact.json directly.'"
            ])
        ]

        notebook = {
            "cells": cells,
            "metadata": {
                "colab": {"provenance": []},
                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}
            },
            "nbformat": 4,
            "nbformat_minor": 0
        }

        output_path = self.output_dir / output_filename
        output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
        return str(output_path)

    def _code_cell(self, source: list[str]) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source]
        }

    def _markdown_cell(self, source: list[str]) -> dict:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source]
        }
