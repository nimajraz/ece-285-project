"""
Tokenization and dequantization module for converting continuous load values
to discrete tokens for the LLM-based generative model.
"""
import numpy as np
import torch


class LoadTokenizer:
    """
    Binned quantization tokenizer for continuous load values.

    Converts normalized load values in [0, 1] to discrete bin indices
    in {0, 1, ..., K-1} and back.
    """

    def __init__(self, num_bins=128):
        """
        Args:
            num_bins: K, the number of quantization bins
        """
        self.num_bins = num_bins

    def encode(self, x):
        """
        Quantize normalized values to bin indices.

        Args:
            x: np.ndarray or torch.Tensor of normalized values in [0, 1]

        Returns:
            q: same type as input, bin indices in {0, ..., K-1}
        """
        if isinstance(x, torch.Tensor):
            q = torch.floor(x * self.num_bins).long()
            q = torch.clamp(q, 0, self.num_bins - 1)
        else:
            q = np.floor(x * self.num_bins).astype(np.int64)
            q = np.clip(q, 0, self.num_bins - 1)
        return q

    def decode(self, q):
        """
        Dequantize bin indices back to continuous values (bin centers).

        Args:
            q: np.ndarray or torch.Tensor of bin indices

        Returns:
            x_hat: same type as input, dequantized values in [0, 1]
        """
        if isinstance(q, torch.Tensor):
            x_hat = (q.float() + 0.5) / self.num_bins
        else:
            x_hat = (q.astype(np.float32) + 0.5) / self.num_bins
        return x_hat

    def quantization_error_bound(self):
        """Maximum quantization error (half bin width)."""
        return 0.5 / self.num_bins

    def encode_trajectories(self, trajectories):
        """
        Encode a batch of normalized trajectories.

        Args:
            trajectories: (N, T) array/tensor of normalized values

        Returns:
            tokens: (N, T) array/tensor of bin indices
        """
        return self.encode(trajectories)

    def decode_trajectories(self, tokens):
        """
        Decode a batch of token sequences back to normalized values.

        Args:
            tokens: (N, T) array/tensor of bin indices

        Returns:
            trajectories: (N, T) array/tensor of dequantized values
        """
        return self.decode(tokens)


if __name__ == "__main__":
    # Test tokenizer
    tokenizer = LoadTokenizer(num_bins=128)

    # Test with numpy
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    q = tokenizer.encode(x)
    x_hat = tokenizer.decode(q)
    print(f"Original:     {x}")
    print(f"Tokens:       {q}")
    print(f"Dequantized:  {x_hat}")
    print(f"Max error:    {np.abs(x - x_hat).max():.6f}")
    print(f"Error bound:  {tokenizer.quantization_error_bound():.6f}")

    # Test with torch
    x_t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    q_t = tokenizer.encode(x_t)
    x_hat_t = tokenizer.decode(q_t)
    print(f"\nTorch tokens: {q_t}")
    print(f"Torch deq:    {x_hat_t}")

    # Test batch
    batch = np.random.rand(10, 24).astype(np.float32)
    tokens = tokenizer.encode_trajectories(batch)
    recon = tokenizer.decode_trajectories(tokens)
    print(f"\nBatch shape: {batch.shape} -> tokens: {tokens.shape} -> recon: {recon.shape}")
    print(f"Batch max reconstruction error: {np.abs(batch - recon).max():.6f}")
