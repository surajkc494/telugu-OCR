import pickle
import torch

with open("checkpoints/telugu_model.pkl", "rb") as f:
    obj = pickle.load(f)

print(type(obj))
print(obj.keys() if isinstance(obj, dict) else dir(obj))