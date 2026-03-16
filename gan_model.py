"""
Conditional GAN baseline for residential electricity load time series generation.
Uses 1D convolutional architecture with multi-modal context conditioning.
"""
import torch
import torch.nn as nn

from config import (
    GAN_LATENT_DIM, GAN_HIDDEN_DIM, GAN_CONTEXT_PROJ_DIM, SEQ_LEN,
    NUM_DAY_TYPES, NUM_SEASONS, NUM_MONTHS, MAX_NUM_ZONES,
    NUM_CONTINUOUS_FEATURES
)


class GANContextEncoder(nn.Module):
    """
    Context encoder for the GAN.
    Encodes categorical + continuous context into a fixed-size vector.
    """

    def __init__(self, output_dim, cat_embed_dim=16,
                 proj_hidden=GAN_CONTEXT_PROJ_DIM):
        super().__init__()
        self.output_dim = output_dim

        # Categorical embeddings (smaller than LLM since GAN context is concat'd)
        self.day_embed = nn.Embedding(NUM_DAY_TYPES, cat_embed_dim)
        self.season_embed = nn.Embedding(NUM_SEASONS + 1, cat_embed_dim)
        self.month_embed = nn.Embedding(NUM_MONTHS + 1, cat_embed_dim)
        self.zone_embed = nn.Embedding(MAX_NUM_ZONES, cat_embed_dim)

        # Continuous feature projection
        self.cont_norm = nn.LayerNorm(NUM_CONTINUOUS_FEATURES)
        self.cont_proj = nn.Sequential(
            nn.Linear(NUM_CONTINUOUS_FEATURES, proj_hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(proj_hidden, cat_embed_dim),
        )

        # Final projection to output_dim
        total_cat = 4 * cat_embed_dim + cat_embed_dim  # 4 categorical + 1 continuous
        self.output_proj = nn.Sequential(
            nn.Linear(total_cat, output_dim),
            nn.LeakyReLU(0.2),
        )

        self.active_mode = {
            "day_type": True, "season": True, "month": True,
            "zone_id": True, "weather": True, "renewable": True,
        }

    def set_ablation_mode(self, mode_dict):
        self.active_mode = mode_dict

    def forward(self, cat_ctx, cont_ctx):
        """
        Args:
            cat_ctx:  (B, 4) [day_type, season, month, zone_id]
            cont_ctx: (B, C) continuous features

        Returns:
            ctx: (B, output_dim)
        """
        parts = []

        # Categorical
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

        # Continuous
        cont_input = cont_ctx.clone()
        if not self.active_mode.get("weather", True):
            cont_input[:, :6] = 0.0
        if not self.active_mode.get("renewable", True):
            cont_input[:, 6:] = 0.0

        cont_emb = self.cont_proj(self.cont_norm(cont_input))
        parts.append(cont_emb)

        combined = torch.cat(parts, dim=1)
        return self.output_proj(combined)


class Generator(nn.Module):
    """Conditional generator with multi-modal context."""

    def __init__(self, latent_dim=GAN_LATENT_DIM, hidden_dim=GAN_HIDDEN_DIM,
                 seq_len=SEQ_LEN, context_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        self.context_encoder = GANContextEncoder(context_dim)

        input_dim = latent_dim + context_dim

        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * (seq_len // 4)),
            nn.BatchNorm1d(hidden_dim * (seq_len // 4)),
            nn.LeakyReLU(0.2),
        )

        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=4,
                               stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=4,
                               stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),

            nn.Conv1d(hidden_dim // 2, hidden_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.LeakyReLU(0.2),

            nn.Conv1d(hidden_dim // 4, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def set_ablation_mode(self, mode_dict):
        self.context_encoder.set_ablation_mode(mode_dict)

    def forward(self, z, cat_ctx, cont_ctx):
        B = z.shape[0]
        ctx = self.context_encoder(cat_ctx, cont_ctx)
        x = torch.cat([z, ctx], dim=1)
        x = self.fc(x)
        x = x.view(B, self.hidden_dim, self.seq_len // 4)
        x = self.conv_blocks(x)
        return x.squeeze(1)


class Discriminator(nn.Module):
    """Conditional discriminator with multi-modal context."""

    def __init__(self, hidden_dim=GAN_HIDDEN_DIM, seq_len=SEQ_LEN,
                 context_dim=64):
        super().__init__()
        self.seq_len = seq_len

        self.context_encoder = GANContextEncoder(context_dim)

        # Context is broadcast along time and concatenated channel-wise
        in_channels = 1 + context_dim

        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim // 2, kernel_size=4,
                      stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=4,
                      stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=4,
                      stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2),
        )

        self._flat_size = hidden_dim * 2 * (seq_len // 8)
        self.fc = nn.Sequential(
            nn.Linear(self._flat_size, 1),
            nn.Sigmoid(),
        )

    def set_ablation_mode(self, mode_dict):
        self.context_encoder.set_ablation_mode(mode_dict)

    def forward(self, x, cat_ctx, cont_ctx):
        B = x.shape[0]
        ctx = self.context_encoder(cat_ctx, cont_ctx)
        ctx_expanded = ctx.unsqueeze(2).expand(-1, -1, self.seq_len)
        x_in = torch.cat([x.unsqueeze(1), ctx_expanded], dim=1)
        h = self.conv_blocks(x_in)
        h = h.view(B, -1)
        return self.fc(h)


class ConditionalGAN(nn.Module):
    """Wrapper combining Generator and Discriminator."""

    def __init__(self, latent_dim=GAN_LATENT_DIM, hidden_dim=GAN_HIDDEN_DIM,
                 seq_len=SEQ_LEN):
        super().__init__()
        self.generator = Generator(latent_dim=latent_dim, hidden_dim=hidden_dim,
                                   seq_len=seq_len)
        self.discriminator = Discriminator(hidden_dim=hidden_dim, seq_len=seq_len)
        self.latent_dim = latent_dim

    def set_ablation_mode(self, mode_dict):
        self.generator.set_ablation_mode(mode_dict)
        self.discriminator.set_ablation_mode(mode_dict)

    def generate(self, cat_ctx, cont_ctx):
        self.generator.eval()
        B = cat_ctx.shape[0]
        device = cat_ctx.device
        z = torch.randn(B, self.latent_dim, device=device)
        with torch.no_grad():
            return self.generator(z, cat_ctx, cont_ctx)

    def count_parameters(self):
        g = sum(p.numel() for p in self.generator.parameters() if p.requires_grad)
        d = sum(p.numel() for p in self.discriminator.parameters() if p.requires_grad)
        return g, d


if __name__ == "__main__":
    gan = ConditionalGAN()
    g_p, d_p = gan.count_parameters()
    print(f"Generator: {g_p:,}, Discriminator: {d_p:,}")

    B = 4
    z = torch.randn(B, GAN_LATENT_DIM)
    cat_ctx = torch.tensor([[0, 1, 1, 0], [1, 2, 6, 1], [0, 3, 8, 2], [1, 4, 12, 3]])
    cont_ctx = torch.randn(B, NUM_CONTINUOUS_FEATURES)

    x_gen = gan.generator(z, cat_ctx, cont_ctx)
    print(f"Generated: {x_gen.shape}, range=[{x_gen.min():.4f}, {x_gen.max():.4f}]")

    prob = gan.discriminator(x_gen, cat_ctx, cont_ctx)
    print(f"Discriminator: {prob.shape}")
