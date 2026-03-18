"""
Conditional Denoising Diffusion Probabilistic Model (DDPM) baseline for
residential electricity load time series generation.

Uses a 1D U-Net architecture with FiLM conditioning from multi-modal context
(categorical + continuous weather features) and sinusoidal timestep embeddings.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    DDPM_TIMESTEPS, DDPM_BETA_START, DDPM_BETA_END,
    DDPM_HIDDEN_DIM, DDPM_CONTEXT_DIM, SEQ_LEN,
    NUM_DAY_TYPES, NUM_SEASONS, NUM_MONTHS, MAX_NUM_ZONES,
    NUM_CONTINUOUS_FEATURES
)


class DiffusionContextEncoder(nn.Module):
    """
    Context encoder for the DDPM.
    Same structure as GANContextEncoder: 4 categorical embeddings +
    continuous MLP -> fixed-size context vector.
    """

    def __init__(self, output_dim=DDPM_CONTEXT_DIM, cat_embed_dim=16,
                 proj_hidden=64):
        super().__init__()
        self.output_dim = output_dim

        self.day_embed = nn.Embedding(NUM_DAY_TYPES, cat_embed_dim)
        self.season_embed = nn.Embedding(NUM_SEASONS + 1, cat_embed_dim)
        self.month_embed = nn.Embedding(NUM_MONTHS + 1, cat_embed_dim)
        self.zone_embed = nn.Embedding(MAX_NUM_ZONES, cat_embed_dim)

        self.cont_norm = nn.LayerNorm(NUM_CONTINUOUS_FEATURES)
        self.cont_proj = nn.Sequential(
            nn.Linear(NUM_CONTINUOUS_FEATURES, proj_hidden),
            nn.SiLU(),
            nn.Linear(proj_hidden, cat_embed_dim),
        )

        total_cat = 5 * cat_embed_dim  # 4 categorical + 1 continuous
        self.output_proj = nn.Sequential(
            nn.Linear(total_cat, output_dim),
            nn.SiLU(),
        )

        self.active_mode = {
            "day_type": True, "season": True, "month": True,
            "zone_id": True, "weather": True, "renewable": True,
        }

    def set_ablation_mode(self, mode_dict):
        self.active_mode = mode_dict

    def forward(self, cat_ctx, cont_ctx):
        parts = []

        if self.active_mode.get("day_type", True):
            parts.append(self.day_embed(cat_ctx[:, 0]))
        else:
            parts.append(torch.zeros_like(self.day_embed(cat_ctx[:, 0])))

        if self.active_mode.get("season", True):
            parts.append(self.season_embed(cat_ctx[:, 1]))
        else:
            parts.append(torch.zeros_like(self.season_embed(cat_ctx[:, 1])))

        if self.active_mode.get("month", True):
            parts.append(self.month_embed(cat_ctx[:, 2]))
        else:
            parts.append(torch.zeros_like(self.month_embed(cat_ctx[:, 2])))

        if self.active_mode.get("zone_id", True):
            parts.append(self.zone_embed(cat_ctx[:, 3]))
        else:
            parts.append(torch.zeros_like(self.zone_embed(cat_ctx[:, 3])))

        cont_input = cont_ctx.clone()
        if not self.active_mode.get("weather", True):
            cont_input[:, :6] = 0.0
        if not self.active_mode.get("renewable", True):
            cont_input[:, 6:] = 0.0

        cont_emb = self.cont_proj(self.cont_norm(cont_input))
        parts.append(cont_emb)

        combined = torch.cat(parts, dim=1)
        return self.output_proj(combined)


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal embedding for diffusion timestep."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)


class ResBlock1D(nn.Module):
    """
    1D residual block with FiLM conditioning from timestep + context.
    Conv1d -> GroupNorm -> FiLM(scale, shift) -> SiLU -> Conv1d -> residual
    """

    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)

        # FiLM: condition -> scale and shift
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)

        # Residual connection
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        """
        Args:
            x: (B, C, L) input features
            cond: (B, cond_dim) conditioning vector (timestep + context)
        """
        h = self.conv1(x)
        h = self.gn1(h)

        # FiLM conditioning
        scale_shift = self.cond_proj(cond)  # (B, 2*out_ch)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = h * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)

        h = F.silu(h)
        h = self.conv2(h)
        h = self.gn2(h)
        h = F.silu(h)

        return h + self.skip(x)


class ConditionalUNet1D(nn.Module):
    """
    1D U-Net for noise prediction in DDPM.
    Encoder-decoder with skip connections, conditioned on timestep + context.

    Input/Output: (B, 1, 24) noisy/predicted-noise trajectory
    """

    def __init__(self, hidden_dim=DDPM_HIDDEN_DIM, context_dim=DDPM_CONTEXT_DIM,
                 seq_len=SEQ_LEN):
        super().__init__()
        self.seq_len = seq_len

        # Timestep embedding
        time_dim = hidden_dim
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Combined conditioning dimension
        cond_dim = time_dim + context_dim

        # Encoder (down)
        self.enc1 = ResBlock1D(1, hidden_dim // 2, cond_dim)          # 24 -> 24
        self.down1 = nn.Conv1d(hidden_dim // 2, hidden_dim // 2, 3,
                               stride=2, padding=1)                     # 24 -> 12

        self.enc2 = ResBlock1D(hidden_dim // 2, hidden_dim, cond_dim)  # 12 -> 12
        self.down2 = nn.Conv1d(hidden_dim, hidden_dim, 3,
                               stride=2, padding=1)                     # 12 -> 6

        # Bottleneck
        self.mid1 = ResBlock1D(hidden_dim, hidden_dim * 2, cond_dim)   # 6
        self.mid2 = ResBlock1D(hidden_dim * 2, hidden_dim, cond_dim)   # 6

        # Decoder (up)
        self.up2 = nn.ConvTranspose1d(hidden_dim, hidden_dim, 4,
                                      stride=2, padding=1)             # 6 -> 12
        self.dec2 = ResBlock1D(hidden_dim * 2, hidden_dim // 2, cond_dim)  # skip

        self.up1 = nn.ConvTranspose1d(hidden_dim // 2, hidden_dim // 2, 4,
                                      stride=2, padding=1)             # 12 -> 24
        self.dec1 = ResBlock1D(hidden_dim, hidden_dim // 2, cond_dim)  # skip

        # Output
        self.out_conv = nn.Sequential(
            nn.GroupNorm(min(8, hidden_dim // 2), hidden_dim // 2),
            nn.SiLU(),
            nn.Conv1d(hidden_dim // 2, 1, 1),
        )

    def forward(self, x, t_emb, ctx_emb):
        """
        Args:
            x: (B, 1, 24) noisy trajectory
            t_emb: (B,) integer timesteps
            ctx_emb: (B, context_dim) context embedding
        """
        # Timestep embedding
        t = self.time_embed(t_emb)  # (B, time_dim)
        cond = torch.cat([t, ctx_emb], dim=1)  # (B, cond_dim)

        # Encoder
        h1 = self.enc1(x, cond)           # (B, C/2, 24)
        h2 = self.enc2(self.down1(h1), cond)  # (B, C, 12)
        h = self.down2(h2)                # (B, C, 6)

        # Bottleneck
        h = self.mid1(h, cond)
        h = self.mid2(h, cond)

        # Decoder with skip connections
        h = self.up2(h)                   # (B, C, 12)
        h = self.dec2(torch.cat([h, h2], dim=1), cond)  # (B, C/2, 12)

        h = self.up1(h)                   # (B, C/2, 24)
        h = self.dec1(torch.cat([h, h1], dim=1), cond)  # (B, C/2, 24)

        return self.out_conv(h)            # (B, 1, 24)


class ConditionalDDPM(nn.Module):
    """
    Conditional Denoising Diffusion Probabilistic Model wrapper.

    Combines:
      - Linear noise schedule
      - Context encoder (categorical + continuous)
      - 1D U-Net for noise prediction
      - Forward diffusion (q_sample)
      - Reverse diffusion (sample)
    """

    def __init__(self, timesteps=DDPM_TIMESTEPS, beta_start=DDPM_BETA_START,
                 beta_end=DDPM_BETA_END, hidden_dim=DDPM_HIDDEN_DIM,
                 context_dim=DDPM_CONTEXT_DIM, seq_len=SEQ_LEN):
        super().__init__()
        self.timesteps = timesteps
        self.seq_len = seq_len

        # Linear noise schedule
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bar', alpha_bar)
        self.register_buffer('sqrt_alpha_bar', torch.sqrt(alpha_bar))
        self.register_buffer('sqrt_one_minus_alpha_bar',
                             torch.sqrt(1.0 - alpha_bar))

        # Context encoder
        self.context_encoder = DiffusionContextEncoder(
            output_dim=context_dim)

        # Noise prediction network
        self.unet = ConditionalUNet1D(
            hidden_dim=hidden_dim, context_dim=context_dim, seq_len=seq_len)

    def set_ablation_mode(self, mode_dict):
        self.context_encoder.set_ablation_mode(mode_dict)

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bar[t].view(-1, 1)
        sqrt_1_ab = self.sqrt_one_minus_alpha_bar[t].view(-1, 1)
        return sqrt_ab * x0 + sqrt_1_ab * noise, noise

    def compute_loss(self, x0, cat_ctx, cont_ctx):
        """
        Training loss: MSE between predicted and actual noise.

        Args:
            x0: (B, 24) clean trajectories
            cat_ctx: (B, 4) categorical context
            cont_ctx: (B, C) continuous context
        """
        B = x0.shape[0]
        t = torch.randint(0, self.timesteps, (B,), device=x0.device)
        noise = torch.randn_like(x0)

        # Forward diffusion
        x_noisy, _ = self.q_sample(x0, t, noise)

        # Context encoding
        ctx_emb = self.context_encoder(cat_ctx, cont_ctx)

        # Predict noise
        noise_pred = self.unet(x_noisy.unsqueeze(1), t, ctx_emb).squeeze(1)

        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(self, cat_ctx, cont_ctx, n_steps=None):
        """
        Reverse diffusion: generate trajectories from noise.

        Args:
            cat_ctx: (B, 4) categorical context
            cont_ctx: (B, C) continuous context
            n_steps: number of diffusion steps (default: self.timesteps)
        """
        if n_steps is None:
            n_steps = self.timesteps

        B = cat_ctx.shape[0]
        device = cat_ctx.device

        ctx_emb = self.context_encoder(cat_ctx, cont_ctx)

        # Start from pure noise
        x = torch.randn(B, self.seq_len, device=device)

        for i in reversed(range(n_steps)):
            t = torch.full((B,), i, device=device, dtype=torch.long)

            # Predict noise
            noise_pred = self.unet(x.unsqueeze(1), t, ctx_emb).squeeze(1)

            # Reverse step
            alpha = self.alphas[i]
            alpha_bar_t = self.alpha_bar[i]
            beta = self.betas[i]

            # Mean of p(x_{t-1} | x_t)
            x = (1.0 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1.0 - alpha_bar_t)) * noise_pred
            )

            # Add noise for all steps except the last
            if i > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)

        return x

    def generate(self, cat_ctx, cont_ctx):
        """Convenience wrapper returning (B, 24) numpy-ready output."""
        self.eval()
        return self.sample(cat_ctx, cont_ctx)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    ddpm = ConditionalDDPM()
    print(f"DDPM Parameters: {ddpm.count_parameters():,}")

    B = 4
    cat_ctx = torch.tensor([[0, 1, 1, 0], [1, 2, 6, 1],
                             [0, 3, 8, 2], [1, 4, 12, 3]])
    cont_ctx = torch.randn(B, NUM_CONTINUOUS_FEATURES)
    x0 = torch.randn(B, SEQ_LEN)

    loss = ddpm.compute_loss(x0, cat_ctx, cont_ctx)
    print(f"Loss: {loss.item():.4f}")

    gen = ddpm.generate(cat_ctx, cont_ctx)
    print(f"Generated: {gen.shape}, range=[{gen.min():.4f}, {gen.max():.4f}]")
