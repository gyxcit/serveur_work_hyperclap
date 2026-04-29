import sys
import torch
import numpy as np
import pandas as pd
import sklearn
import transformers

print(f"Python      : {sys.version.split()[0]}")
print(f"PyTorch     : {torch.__version__}")
print(f"NumPy       : {np.__version__}")
print(f"Pandas      : {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"Transformers: {transformers.__version__}")
print()
print(f"CUDA dispo  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"VRAM        : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} Go")
    print(f"CUDA version: {torch.version.cuda}")

# Test calcul GPU
x = torch.randn(5000, 5000, device="cuda" if torch.cuda.is_available() else "cpu")
print(f"\nCalcul matriciel OK : {(x @ x.T).shape}")