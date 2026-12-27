# run this as: python fix_checkpoint.py
import torch
import os

checkpoint_folder = "semihastakshar/checkpoints/epoch=110-step=129610-val_accuracy=84.0967-val_NED=96.4702"

# Load the unpacked archive
ckpt = torch.load(checkpoint_folder, map_location="cpu")

# Save as a proper .ckpt file
save_path = "semihastakshar/checkpoints/best.ckpt"
torch.save(ckpt, save_path)
print(f"Saved checkpoint to: {save_path}")
print(f"Keys found: {ckpt.keys() if isinstance(ckpt, dict) else type(ckpt)}")