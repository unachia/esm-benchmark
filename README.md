# ESM-2 Inference Optimization Benchmark

Profiling and optimizing inference on ESM-2, a protein language model by Meta,
using float16 (half precision) quantization. Motivated by the challenge of making
biological foundation models faster and cheaper to run at scale.

## Results

| Method   | Inference time | Model size |
|----------|---------------|------------|
| Baseline (FP32) | ~62ms | 30.1 MB |
| FP16 | ~6ms | 15.1 MB |

**FP16 is ~2.6x faster and 50% smaller with no change to model architecture.**

## What I did

1. Loaded ESM-2 (facebook/esm2_t6_8M_UR50D) and ran inference on 3 protein sequences
2. Converted model to float16 precision
3. Benchmarked inference time and model size for both
4. Tracked all experiments with MLflow

## MLOps

Experiments tracked with MLflow — parameters and metrics logged per run,
enabling direct comparison between baseline and optimized model.

![MLflow runs comparison](mlflow_screenshot.png)

## Reproduce

```bash
git clone <your-repo>
cd esm-benchmark
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_inference.py
mlflow ui  # view results at http://127.0.0.1:5000
```

## Model

ESM-2 is a protein language model trained on 250M protein sequences.
It generates sequence embeddings used in protein structure prediction,
protein design, and functional annotation tasks.