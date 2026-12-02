"""Check that Hibou-B loads into transformers' native DINOv2-with-registers class (no remote code)."""
import json, os, sys

import torch
from huggingface_hub import hf_hub_download, login
from safetensors.torch import load_file
from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
REPO = "histai/hibou-b"
cfg = json.load(open(hf_hub_download(REPO, "config.json")))
c = Dinov2WithRegistersConfig(
    hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
    mlp_ratio=cfg["mlp_ratio"], layerscale_value=cfg["layerscale_value"], use_swiglu_ffn=cfg["use_swiglu_ffn"],
    num_register_tokens=cfg["num_register_tokens"], patch_size=cfg["patch_size"], image_size=cfg["image_size"],
    qkv_bias=cfg["qkv_bias"], layer_norm_eps=cfg["layer_norm_eps"], drop_path_rate=0.0, hidden_act=cfg["hidden_act"])
m = Dinov2WithRegistersModel(c)
sd = load_file(hf_hub_download(REPO, "model.safetensors"))
print("checkpoint tensors:", len(sd), "model params:", len(list(m.state_dict())))
sd = {k.removeprefix("dinov2."): v for k, v in sd.items()}
res = m.load_state_dict(sd, strict=False)
print("MISSING:", list(res.missing_keys)[:12], "(", len(res.missing_keys), ")")
print("UNEXPECTED:", list(res.unexpected_keys)[:12], "(", len(res.unexpected_keys), ")")
m.eval()
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    o = m(pixel_values=x)
print("pooler_output", tuple(o.pooler_output.shape), "finite", bool(torch.isfinite(o.pooler_output).all()),
      "std", float(o.pooler_output.std()))
print("RESULT", "OK" if not res.missing_keys and not res.unexpected_keys else "KEY MISMATCH")
