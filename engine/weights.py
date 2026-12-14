"""Copy Hugging Face Qwen3 weights into our model.

Our module names match Hugging Face's on purpose (embed_tokens, layers.N.self_attn.q_proj, ...),
so loading is just stripping the "model." prefix.
"""
import torch


def load_hf_weights(model: torch.nn.Module, hf_state_dict: dict) -> None:
    ours = {}
    for name, tensor in hf_state_dict.items():
        if name == "lm_head.weight":
            continue  # Qwen3-0.6B ties the output layer to embed_tokens, so there is nothing extra to load
        if name.startswith("model."):
            name = name[len("model."):]
        ours[name] = tensor
    # assign=True makes our parameters point at the SAME tensors (same device, same dtype),
    # so loading costs no extra memory and our model ends up wherever the HF weights are.
    missing, unexpected = model.load_state_dict(ours, strict=False, assign=True)
    # rotary inv_freq is a non-persistent buffer we compute ourselves, so it is never "missing"
    if missing or unexpected:
        raise ValueError(f"Weight names do not line up.\nMissing in checkpoint: {missing}\nUnexpected: {unexpected}")

    # buffers we compute ourselves (rotary inv_freq) are not in the checkpoint: move them next to the weights
    device = next(iter(ours.values())).device
    model.to(device)
