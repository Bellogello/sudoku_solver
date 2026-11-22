import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (faster & cleaner than LayerNorm)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 81, D]
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


class QKNormAttention(nn.Module):
    """Multi-Head Self-Attention with L2 QK-Normalization for recursive stability."""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Learnable temperature scale for normalized dot products
        self.scale = nn.Parameter(torch.ones(1, n_heads, 1, 1) * (self.head_dim ** -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape  # [Batch, 81, D]

        # Project and split into Q, K, V -> [B, n_heads, 81, head_dim]
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # QK-Norm: L2 normalize along head_dim so attention logits never explode across steps
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        # Scaled dot-product attention
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, 81, 81]
        attn_probs = F.softmax(attn_scores, dim=-1)

        out = (attn_probs @ v).transpose(1, 2).reshape(B, N, D)  # [B, 81, D]
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """Gated Feed-Forward Network for sharper logical candidate elimination."""
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_val = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 81, D]
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


class TransformerBlock(nn.Module):
    """Single Pre-Norm Transformer block (Attention + SwiGLU)."""
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = QKNormAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_model * mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x