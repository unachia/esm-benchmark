import torch
import time
import mlflow
from transformers import AutoTokenizer, EsmModel

model_name = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = EsmModel.from_pretrained(model_name)
model.eval()

sequences = [
    "MKTAYIAKQRQISFVKSHFSRQ",
    "ACDEFGHIKLMNPQRSTVWY",
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT"
]

def run_benchmark(model, label):
    mlflow.start_run(run_name=label)
    mlflow.log_param("model", model_name)
    mlflow.log_param("type", label)

    for seq in sequences:
        inputs = tokenizer(seq, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            output = model(**inputs)
        elapsed = time.time() - t0
        mlflow.log_metric("inference_time_s", elapsed, step=len(seq))
        print(f"[{label}] seq_len={len(seq)}, time={elapsed:.3f}s")

    mlflow.end_run()

# Baseline
run_benchmark(model, "baseline")

# Float16
model_fp16 = EsmModel.from_pretrained(model_name).half().eval()
run_benchmark(model_fp16, "fp16")

print("Done! Run `mlflow ui` to see results.")


import os

torch.save(model.state_dict(), "baseline.pt")
torch.save(model_fp16.state_dict(), "fp16.pt")

baseline_size = os.path.getsize("baseline.pt") / 1e6
fp16_size = os.path.getsize("fp16.pt") / 1e6

print(f"Baseline size: {baseline_size:.1f} MB")
print(f"FP16 size: {fp16_size:.1f} MB")
print(f"Size reduction: {(1 - fp16_size/baseline_size)*100:.1f}%")