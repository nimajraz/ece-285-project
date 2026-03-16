"""
Decoder-only Transformer (LLM) for autoregressive generation of
residential electricity load time series.

Supports multi-modal conditioning:
  - Categorical: day_type, season, month, zone_id (embedding lookups)
  - Continuous: weather/renewable features (MLP projection)

Supports context ablation via a mode dict that toggles feature groups.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    LLM_EMBED_DIM, LLM_NUM_HEADS, LLM_NUM_LAYERS, LLM_FFN_DIM,
    LLM_DROPOUT, LLM_CONTEXT_PROJ_DIM, SEQ_LEN, NUM_BINS,
    NUM_DAY_TYPES, NUM_SEASONS, NUM_MONTHS, MAX_NUM_ZONES,
    NUM_CONTINUOUS_FEATURES
)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / self.scale
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn = attn.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.resid_dropout(self.out_proj(out))


class TransformerBlock(nn.Module):
    """Single transformer decoder block with pre-norm."""

    def __init__(self, embed_dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ContextEncoder(nn.Module):
    """
    Multi-modal context encoder that combines categorical embeddings
    and continuous feature projections.

    Categorical: day_type, season, month, zone_id -> learned embeddings
    Continuous: weather/renewable features -> LayerNorm + MLP -> projection

    Supports ablation by zeroing out feature groups.
    """

    def __init__(self, embed_dim, num_continuous=NUM_CONTINUOUS_FEATURES,
                 proj_hidden=LLM_CONTEXT_PROJ_DIM):
        super().__init__()
        self.embed_dim = embed_dim

        # Categorical embeddings
        self.day_embed = nn.Embedding(NUM_DAY_TYPES, embed_dim)
        self.season_embed = nn.Embedding(NUM_SEASONS + 1, embed_dim)  # 1-indexed
        self.month_embed = nn.Embedding(NUM_MONTHS + 1, embed_dim)    # 1-indexed
        self.zone_embed = nn.Embedding(MAX_NUM_ZONES, embed_dim)

        # Continuous feature projection
        self.cont_norm = nn.LayerNorm(num_continuous)
        self.cont_proj = nn.Sequential(
            nn.Linear(num_continuous, proj_hidden),
            nn.GELU(),
            nn.Linear(proj_hidden, embed_dim),
        )

        # Default: all features active
        self.active_mode = {
            "day_type": True, "season": True, "month": True,
            "zone_id": True, "weather": True, "renewable": True,
        }

    def set_ablation_mode(self, mode_dict):
        """Set which context features are active."""
        self.active_mode = mode_dict

    def forward(self, cat_ctx, cont_ctx):
        """
        Args:
            cat_ctx:  (B, 4) long tensor [day_type, season, month, zone_id]
            cont_ctx: (B, C) float tensor of continuous features

        Returns:
            ctx_embed: (B, D) context embedding
        """
        ctx = torch.zeros(cat_ctx.shape[0], self.embed_dim,
                          device=cat_ctx.device)

        # Categorical
        if self.active_mode.get("day_type", True):
            ctx = ctx + self.day_embed(cat_ctx[:, 0])
        if self.active_mode.get("season", True):
            ctx = ctx + self.season_embed(cat_ctx[:, 1])
        if self.active_mode.get("month", True):
            ctx = ctx + self.month_embed(cat_ctx[:, 2])
        if self.active_mode.get("zone_id", True):
            ctx = ctx + self.zone_embed(cat_ctx[:, 3])

        # Continuous: split weather (indices 0-5) and renewable (6-7)
        use_weather = self.active_mode.get("weather", True)
        use_renewable = self.active_mode.get("renewable", True)

        if use_weather or use_renewable:
            cont_input = cont_ctx.clone()
            if not use_weather:
                cont_input[:, :6] = 0.0   # zero out weather features
            if not use_renewable:
                cont_input[:, 6:] = 0.0   # zero out renewable features
            cont_normed = self.cont_norm(cont_input)
            ctx = ctx + self.cont_proj(cont_normed)

        return ctx


class LoadLLM(nn.Module):
    """
    Decoder-only transformer for autoregressive load trajectory generation
    with multi-modal context conditioning.
    """

    def __init__(
        self,
        num_bins=NUM_BINS,
        seq_len=SEQ_LEN,
        embed_dim=LLM_EMBED_DIM,
        num_heads=LLM_NUM_HEADS,
        num_layers=LLM_NUM_LAYERS,
        ffn_dim=LLM_FFN_DIM,
        dropout=LLM_DROPOUT,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.seq_len = seq_len
        self.embed_dim = embed_dim

        # Token embedding
        self.tok_embed = nn.Embedding(num_bins, embed_dim)

        # Positional embedding
        self.pos_embed = nn.Embedding(seq_len, embed_dim)

        # Multi-modal context encoder
        self.context_encoder = ContextEncoder(embed_dim)

        # Start token embedding
        self.start_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Input dropout
        self.input_dropout = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm and output projection
        self.ln_f = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, num_bins)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def set_ablation_mode(self, mode_dict):
        """Set context ablation mode."""
        self.context_encoder.set_ablation_mode(mode_dict)

    def forward(self, tokens, cat_ctx, cont_ctx):
        """
        Forward pass for training.

        Args:
            tokens:   (B, T) bin indices
            cat_ctx:  (B, 4) categorical context
            cont_ctx: (B, C) continuous context

        Returns:
            logits: (B, T, K)
        """
        B, T = tokens.shape

        # Context embedding
        ctx_embed = self.context_encoder(cat_ctx, cont_ctx).unsqueeze(1)  # (B, 1, D)

        # Shifted input embeddings (prepend start token)
        tok_emb = self.tok_embed(tokens[:, :-1])  # (B, T-1, D)
        start = self.start_token.expand(B, -1, -1)
        tok_emb = torch.cat([start, tok_emb], dim=1)  # (B, T, D)

        # Positional embeddings
        positions = torch.arange(T, device=tokens.device)
        pos_emb = self.pos_embed(positions).unsqueeze(0)

        # Combine
        h = tok_emb + pos_emb + ctx_embed
        h = self.input_dropout(h)

        for block in self.blocks:
            h = block(h)

        h = self.ln_f(h)
        logits = self.output_proj(h)
        return logits

    def compute_loss(self, tokens, cat_ctx, cont_ctx):
        """Compute cross-entropy loss."""
        logits = self.forward(tokens, cat_ctx, cont_ctx)
        loss = F.cross_entropy(
            logits.reshape(-1, self.num_bins),
            tokens.reshape(-1)
        )
        return loss

    @torch.no_grad()
    def generate(self, cat_ctx, cont_ctx, temperature=1.0, top_p=None):
        """
        Autoregressively generate load trajectories.

        Args:
            cat_ctx:  (B, 4) categorical context
            cont_ctx: (B, C) continuous context
            temperature: sampling temperature
            top_p: nucleus sampling threshold

        Returns:
            tokens: (B, T) generated token sequences
        """
        self.eval()
        B = cat_ctx.shape[0]
        device = cat_ctx.device

        ctx_embed = self.context_encoder(cat_ctx, cont_ctx).unsqueeze(1)

        generated = []

        for t in range(self.seq_len):
            # Build input sequence
            if t == 0:
                tok_emb = self.start_token.expand(B, -1, -1)
            else:
                prev_tokens = torch.stack(generated, dim=1)
                prev_emb = self.tok_embed(prev_tokens)
                start = self.start_token.expand(B, -1, -1)
                tok_emb = torch.cat([start, prev_emb], dim=1)

            positions = torch.arange(t + 1, device=device)
            pos_emb = self.pos_embed(positions).unsqueeze(0)

            h = tok_emb + pos_emb + ctx_embed
            h = self.input_dropout(h)

            for block in self.blocks:
                h = block(h)

            h = self.ln_f(h)
            logits = self.output_proj(h[:, -1, :]) / temperature

            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits[mask] = float('-inf')
                logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).squeeze(-1)
            generated.append(next_token)

        return torch.stack(generated, dim=1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = LoadLLM()
    print(f"Model parameters: {model.count_parameters():,}")

    B = 4
    tokens = torch.randint(0, NUM_BINS, (B, SEQ_LEN))
    cat_ctx = torch.tensor([[0, 1, 1, 0], [1, 2, 6, 1], [0, 3, 8, 2], [1, 4, 12, 3]])
    cont_ctx = torch.randn(B, NUM_CONTINUOUS_FEATURES)

    logits = model(tokens, cat_ctx, cont_ctx)
    print(f"Logits shape: {logits.shape}")

    loss = model.compute_loss(tokens, cat_ctx, cont_ctx)
    print(f"Loss: {loss.item():.4f}")

    gen = model.generate(cat_ctx, cont_ctx, temperature=1.0, top_p=0.9)
    print(f"Generated shape: {gen.shape}")
