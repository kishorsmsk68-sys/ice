import argparse
from ice.lab.training.colab_train import _run_mock_training, StandaloneBundleImporter
import hashlib
import time
import os

args = argparse.Namespace(
    bundle_path=r"D:\ICE\data_pipeline\bundle\ice_training_bundle_v_real_experiment.zip",
    output_dir=r"D:\ICE\colab_output",
    candidate_dir=r"D:\ICE\colab_candidate",
    epochs=1,
    r=16,
    lora_alpha=32,
    seed=42
)

importer = StandaloneBundleImporter()
bundle_data = importer.load(args.bundle_path)
bundle_manifest = bundle_data["manifest"]

with open(args.bundle_path, "rb") as fh:
    bundle_hash = hashlib.sha256(fh.read()).hexdigest()

_run_mock_training(args, bundle_hash, bundle_manifest, train_count=10, val_count=2)
