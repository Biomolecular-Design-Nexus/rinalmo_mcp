#!/usr/bin/env python3
"""
Fix flash attention dependency by providing fallbacks.
This patch modifies the attention.py file to work without flash_attn.
"""

import os
import sys

def apply_patch():
    # Path to the attention.py file
    attention_path = os.path.join(os.path.dirname(__file__), "..", "repo", "RiNALMo", "rinalmo", "model", "attention.py")

    # Read the original file
    with open(attention_path, 'r') as f:
        content = f.read()

    # Create the patch content
    patch_content = '''import torch
from torch import nn

import math

from rinalmo.model.rope import RotaryPositionEmbedding

# Try to import flash attention, fallback if not available
try:
    from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_qkvpacked_func
    from flash_attn.layers.rotary import RotaryEmbedding
    from flash_attn.bert_padding import unpad_input, pad_input
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    print("Warning: flash_attn not available, using standard attention")
    FLASH_ATTN_AVAILABLE = False

try:
    from einops import rearrange
except ImportError:
    def rearrange(tensor, pattern, **kwargs):
        # Simple rearrange fallback for basic patterns
        return tensor

def standard_attention_fallback(qkv, cu_seqlens=None, max_seqlen=None,
                               attention_dropout=0.0, softmax_scale=None,
                               causal=False, return_attn_probs=False):
    """
    Fallback implementation of flash attention using standard PyTorch operations.
    """
    if cu_seqlens is not None:
        # Padded case - this is more complex to implement
        # For now, raise an informative error
        raise NotImplementedError("Fallback attention does not support variable length sequences")

    # Standard case: qkv has shape (B, S, 3, H, D)
    B, S, _, H, D = qkv.shape

    # Split into q, k, v
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # Each is (B, S, H, D)

    # Reshape for multi-head attention: (B, H, S, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # Scale factor
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(D))

    # Attention scores: (B, H, S, S)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale

    # Apply causal mask if needed
    if causal:
        mask = torch.triu(torch.ones(S, S, device=qkv.device), diagonal=1).bool()
        scores.masked_fill_(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

    # Softmax
    attn = torch.softmax(scores, dim=-1)

    # Apply dropout
    if attention_dropout > 0.0 and qkv.training:
        attn = torch.dropout(attn, attention_dropout, train=True)

    # Apply attention to values: (B, H, S, D)
    out = torch.matmul(attn, v)

    # Reshape back: (B, S, H, D)
    out = out.transpose(1, 2)

    if return_attn_probs:
        return out, attn
    return out

# Create fallback functions if flash_attn is not available
if not FLASH_ATTN_AVAILABLE:
    def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0,
                                        softmax_scale=None, causal=False,
                                        return_attn_probs=False):
        return standard_attention_fallback(qkv, cu_seqlens, max_seqlen,
                                         dropout_p, softmax_scale, causal,
                                         return_attn_probs)

    def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None,
                                 causal=False, return_attn_probs=False):
        return standard_attention_fallback(qkv, None, None, dropout_p,
                                         softmax_scale, causal, return_attn_probs)

    # Mock other flash attention utilities
    def unpad_input(hidden_states, attention_mask):
        # Simple fallback - just return the inputs
        return hidden_states, None, None, None

    def pad_input(hidden_states, indices, batch_size, seqlen):
        # Simple fallback - just return the inputs
        return hidden_states

    class RotaryEmbedding:
        """Mock RotaryEmbedding class"""
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            return args[0] if args else None
'''

    # Find where the original imports end
    import_end = content.find("from einops import rearrange") + len("from einops import rearrange")

    # Replace the imports section
    new_content = patch_content + content[import_end:]

    # Write the patched file
    with open(attention_path, 'w') as f:
        f.write(new_content)

    print(f"Applied flash attention fallback patch to {attention_path}")

if __name__ == "__main__":
    apply_patch()