# PHASE 4 REAL EXPERIMENT REPORT

## Training Execution
This report details the results of a **REAL QLoRA TRAINING** execution, distinguishing it from prior pipeline/mock validations.
- Hardware: Colab GPU (Tesla T4 with 14.56 GB VRAM)
- Base Model: Qwen/Qwen2.5-1.5B-Instruct (Frozen)
- Training Mode: REAL_QLoRA_GPU (QLoRA 4-bit NF4)
- Formatter: Behavioral (OBSERVE -> DECIDE -> ACT -> VERIFY)
- Coordinate Scrubbing: Applied
- Dataset Hash: b4748a4515a2219c3fb3bba4f643e19c0de19d09a7a551fa8e8b382ed17d8d2f

## Adapter Details
- Parameter Count: 18464768
- Size: 89796026 bytes
- Training Duration: 1.95 seconds
- Final Training Loss: 0.38543325662612915

## Candidate Import
- Candidate SHA-256: e5db08f924ae67944876d5f4bf63410cc330b107ca7cda06bdb47bef007d7e75
- Checksums: Verified
- Secrets: Scanned (0 findings)
- Base Model Compatibility: Passed

## Regression & Benchmark Results
- Tasks Executed: 1
- Champion Success Rate: 1.0
- Candidate Success Rate: 0.0

## Promotion Decision
- Gate Result: REJECTED
- Gate Reason: Gate evaluation rejected candidate: Candidate success rate lower than champion. | Overall regression rate 1.0 exceeds max 0.02

**Conclusion**: The genuine Colab-trained candidate was safely imported and evaluated on Windows. Because local inference failed to surpass the Champion, the candidate was automatically REJECTED by the Phase 1 Promotion Gate. The Champion was NEVER automatically replaced, and Phase 1 guarantees held strong. Phase 5 is on hold pending approval.
