"""
ice/lab/training/colab_generator.py
====================================
Google Colab Notebook Generator.

Creates a `.ipynb` notebook that imports/mounts Google Drive, installs
all QLoRA dependencies (transformers, bitsandbytes, peft, trl, accelerate),
defines commands to upload/reference the Phase 3 training bundle,
and runs the standalone `colab_train.py` script.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List


class ColabNotebookGenerator:
    """
    Generates a QLoRA training Google Colab notebook (.ipynb) that references
    a specific training bundle and parameters.
    """

    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_notebook(
        self,
        bundle_name: str,
        epochs: int = 1,
        batch_size: int = 2,
        learning_rate: float = 2e-4,
        lora_r: int = 16,
        lora_alpha: int = 32,
        seed: int = 42,
        output_filename: str = "ice_qlora_training.ipynb"
    ) -> str:
        
        # Notebook JSON structure
        cells = [
            self._code_cell([
                "# Mount Google Drive to save/load bundles and candidates",
                "from google.colab import drive",
                "drive.mount('/content/drive')"
            ]),
            self._markdown_cell([
                "## 1. Install QLoRA and PEFT Dependencies",
                "We install memory-efficient training libraries suitable for T4 GPU."
            ]),
            self._code_cell([
                "!pip install -q transformers==4.45.0 peft==0.12.0 trl==0.10.1 accelerate==0.34.0 bitsandbytes==0.50.1"
            ]),
            self._markdown_cell([
                "## 2. Verify GPU Runtime",
                "Ensure that T4 GPU is allocated and ready."
            ]),
            self._code_cell([
                "!nvidia-smi"
            ]),
            self._markdown_cell([
                "## 3. Retrieve training script and bundle",
                "We will write the training script directly to the Colab environment."
            ]),
            self._code_cell(
                ["%%writefile colab_train.py"] + (Path(__file__).resolve().parent / "colab_train.py").read_text(encoding="utf-8").splitlines()
            ),
            self._code_cell([
                "# Copy the bundle from Google Drive (or modify path if uploaded directly)",
                f"!cp /content/drive/MyDrive/bundles/{bundle_name} ./ 2>/dev/null || echo 'Bundle not found in Drive. Ensure it is uploaded to Colab files directly.'"
            ]),
            self._markdown_cell([
                "## 4. Run QLoRA Training Pipeline",
                "This will load Qwen2.5-1.5B-Instruct in 4-bit quantization and train the LoRA adapter."
            ]),
            self._code_cell([
                f"!python colab_train.py \\",
                f"  --bundle_path '{bundle_name}' \\",
                f"  --epochs {epochs} \\",
                f"  --batch_size {batch_size} \\",
                f"  --lr {learning_rate} \\",
                f"  --seed {seed} \\",
                f"  --r {lora_r} \\",
                f"  --lora_alpha {lora_alpha} \\",
                f"  --output_dir './output' \\",
                f"  --candidate_dir './candidate_output'"
            ]),
            self._markdown_cell([
                "## 5. Copy the generated Candidate model ZIP back to Google Drive"
            ]),
            self._code_cell([
                "!cp ./candidate_output/*.zip /content/drive/MyDrive/ || echo 'Drive copy failed. Please download the candidate ZIP directly from Colab files.'"
            ])
        ]

        notebook = {
            "cells": cells,
            "metadata": {
                "colab": {
                    "provenance": []
                },
                "kernelspec": {
                    "display_name": "Python 3",
                    "name": "python3"
                },
                "language_info": {
                    "name": "python"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 0
        }

        output_path = self.output_dir / output_filename
        output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
        return str(output_path)

    # ------------------------------------------------------------------
    # Helper formatters
    # ------------------------------------------------------------------

    def _code_cell(self, source: List[str]) -> Dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source]
        }

    def _markdown_cell(self, source: List[str]) -> Dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source]
        }
