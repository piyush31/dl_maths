import numpy as np


class LayerNorm:
    """
    Layer Normalization.
    
    Normalizes inputs independently for each sample across features,
    unlike BatchNorm which normalizes across the batch dimension.
    
    Useful because:
    - Doesn't depend on batch statistics (works with batch size 1)
    - Deterministic (same normalization for train/test)
    - Essential for Transformers and RNNs
    """
    
    def __init__(self, num_features: int, epsilon: float = 1e-5):
        """
        Initialize LayerNorm.
        
        :param num_features: Number of features to normalize (typically last dimension)
        :param epsilon: Small constant for numerical stability
        """
        self.num_features = num_features
        self.epsilon = epsilon
        
        # Learnable parameters
        self.gamma = np.ones(num_features)  # Scale
        self.beta = np.zeros(num_features)  # Shift
        
        # Cache for backward pass
        self.cache = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass of LayerNorm.
        
        Normalizes across the last dimension (features).
        
        :param x: Input tensor of shape (..., num_features)
        :return: Normalized output with same shape
        """
        # Compute mean and variance across the feature dimension (last axis)
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        
        # Normalize
        x_hat = (x - mean) / np.sqrt(var + self.epsilon)
        
        # Scale and shift
        out = self.gamma * x_hat + self.beta
        
        # Cache for backward pass
        self.cache = (x, mean, var, x_hat)
        
        return out
    
    def backward(self, grad_output: np.ndarray) -> tuple:
        """
        Backward pass of LayerNorm.
        
        :param grad_output: Gradient of loss w.r.t. output
        :return: (grad_input, grad_gamma, grad_beta)
        """
        x, mean, var, x_hat = self.cache
        
        # Number of features
        N = self.num_features
        
        # Gradient w.r.t. scale and shift
        grad_gamma = np.sum(grad_output * x_hat, axis=tuple(range(grad_output.ndim - 1)))
        grad_beta = np.sum(grad_output, axis=tuple(range(grad_output.ndim - 1)))
        
        # Gradient w.r.t. normalized input
        grad_x_hat = grad_output * self.gamma
        
        # Gradient w.r.t. variance
        grad_var = np.sum(grad_x_hat * (x - mean) * -0.5 * (var + self.epsilon) ** -1.5, 
                         axis=-1, keepdims=True)
        
        # Gradient w.r.t. mean
        grad_mean = np.sum(grad_x_hat * -1 / np.sqrt(var + self.epsilon), axis=-1, keepdims=True) + \
                    grad_var * np.sum(-2 * (x - mean), axis=-1, keepdims=True) / N
        
        # Gradient w.r.t. input
        grad_input = grad_x_hat / np.sqrt(var + self.epsilon) + \
                     grad_var * 2 * (x - mean) / N + \
                     grad_mean / N
        
        return grad_input, grad_gamma, grad_beta
    
    def set_parameters(self, gamma: np.ndarray, beta: np.ndarray):
        """Set gamma and beta parameters."""
        self.gamma = gamma.copy()
        self.beta = beta.copy()


if __name__ == "__main__":
    print("=" * 70)
    print("Layer Normalization Implementation")
    print("=" * 70)
    
    # Example 1: Basic LayerNorm
    print("\n--- Example 1: Basic LayerNorm ---")
    ln1 = LayerNorm(num_features=3)
    
    x1 = np.array([
        [100.0, 200.0, 300.0],
        [110.0, 210.0, 310.0],
        [120.0, 220.0, 320.0]
    ], dtype=np.float32)
    
    print(f"Input shape: {x1.shape}")
    print(f"Input:\n{x1}")
    print(f"Input mean per sample: {x1.mean(axis=1)}")
    print(f"Input std per sample: {x1.std(axis=1)}")
    
    y1 = ln1.forward(x1)
    print(f"\nOutput after LayerNorm:\n{y1}")
    print(f"Output mean per sample: {y1.mean(axis=1)}")
    print(f"Output std per sample: {y1.std(axis=1)}")
    
    # Example 2: LayerNorm vs BatchNorm difference
    print("\n--- Example 2: LayerNorm Key Difference ---")
    ln2 = LayerNorm(num_features=4)
    
    # Example: different batch sizes
    x2_batch1 = np.random.randn(1, 4) * 10 + 5
    x2_batch4 = np.random.randn(4, 4) * 10 + 5
    
    y2_batch1 = ln2.forward(x2_batch1)
    y2_batch4 = ln2.forward(x2_batch4)
    
    print(f"Batch size 1: input {x2_batch1.shape} -> output {y2_batch1.shape}")
    print(f"  Input mean per sample: {x2_batch1.mean(axis=1)}")
    print(f"  Output mean per sample: {y2_batch1.mean(axis=1)} (normalized)")
    
    print(f"Batch size 4: input {x2_batch4.shape} -> output {y2_batch4.shape}")
    print(f"  Input mean per sample: {x2_batch4.mean(axis=1)}")
    print(f"  Output mean per sample: {y2_batch4.mean(axis=1)} (all normalized)")
    
    # Example 3: 3D input (sequence of samples)
    print("\n--- Example 3: 3D Input (Batch x Sequence x Features) ---")
    ln3 = LayerNorm(num_features=8)
    
    # Shape: (batch=2, sequence_length=5, features=8)
    x3 = np.random.randn(2, 5, 8) * 5
    
    print(f"Input shape: {x3.shape}")
    print(f"Input mean shape: {x3.mean(axis=-1).shape}")
    
    y3 = ln3.forward(x3)
    
    print(f"Output shape: {y3.shape}")
    print(f"Output mean per sample per timestep:\n{y3.mean(axis=-1)}")
    print(f"Output std per sample per timestep:\n{y3.std(axis=-1)}")
    
    # Example 4: 4D input (batch x height x width x channels)
    print("\n--- Example 4: 4D Input (Images) ---")
    ln4 = LayerNorm(num_features=3)
    
    # Shape: (batch=2, height=4, width=4, channels=3)
    x4 = np.random.randn(2, 4, 4, 3) * 10
    
    print(f"Input shape: {x4.shape}")
    y4 = ln4.forward(x4)
    print(f"Output shape: {y4.shape}")
    
    # Check normalization per image
    print(f"Per-image statistics:")
    for b in range(2):
        mean_b = y4[b].mean()
        std_b = y4[b].std()
        print(f"  Batch {b}: mean={mean_b:.6f}, std={std_b:.6f}")
    
    # Example 5: Learnable parameters
    print("\n--- Example 5: Learnable Parameters ---")
    ln5 = LayerNorm(num_features=2)
    ln5.gamma = np.array([2.0, 0.5])
    ln5.beta = np.array([1.0, -1.0])
    
    x5 = np.random.randn(3, 2) * 5
    y5 = ln5.forward(x5)
    
    print(f"Gamma (scale): {ln5.gamma}")
    print(f"Beta (shift): {ln5.beta}")
    print(f"Input: {x5}")
    print(f"Output: {y5}")
    
    # Example 6: Backward pass
    print("\n--- Example 6: Backward Pass ---")
    ln6 = LayerNorm(num_features=3)
    
    x6 = np.random.randn(4, 3)
    y6 = ln6.forward(x6)
    
    grad_output = np.random.randn(*y6.shape)
    grad_input, grad_gamma, grad_beta = ln6.backward(grad_output)
    
    print(f"Input shape: {x6.shape}")
    print(f"Output shape: {y6.shape}")
    print(f"Gradient w.r.t. output shape: {grad_output.shape}")
    print(f"Gradient w.r.t. input shape: {grad_input.shape}")
    print(f"Gradient w.r.t. gamma shape: {grad_gamma.shape}")
    print(f"Gradient w.r.t. beta shape: {grad_beta.shape}")
    
    # Example 7: Transformer use case
    print("\n--- Example 7: Transformer Use Case ---")
    ln7 = LayerNorm(num_features=64)
    
    # Batch of sequences from Transformer: (batch=8, seq_len=128, d_model=64)
    x7 = np.random.randn(8, 128, 64)
    
    print(f"Transformer input shape (batch, seq_len, d_model): {x7.shape}")
    y7 = ln7.forward(x7)
    print(f"After LayerNorm: {y7.shape}")
    print(f"Each position normalized independently across d_model dimension")
    print(f"Output stats per position (first 3):")
    for i in range(3):
        print(f"  Position {i}: mean={y7[:, i, :].mean():.6f}, std={y7[:, i, :].std():.6f}")
    
    # Example 8: Numerical stability with epsilon
    print("\n--- Example 8: Epsilon for Numerical Stability ---")
    x8 = np.ones((4, 2)) + np.random.randn(4, 2) * 1e-7  # Near constant
    
    ln_small_eps = LayerNorm(num_features=2, epsilon=1e-8)
    ln_large_eps = LayerNorm(num_features=2, epsilon=1e-2)
    
    y8_small = ln_small_eps.forward(x8)
    y8_large = ln_large_eps.forward(x8)
    
    print(f"Input variance (very small): {x8.var(axis=-1)}")
    print(f"Output with epsilon=1e-8:\n{y8_small}")
    print(f"Output with epsilon=1e-2:\n{y8_large}")
    
    # Example 9: Deterministic behavior
    print("\n--- Example 9: Deterministic Behavior ---")
    ln9 = LayerNorm(num_features=3)
    x9 = np.random.randn(2, 3)
    
    y9_first = ln9.forward(x9)
    y9_second = ln9.forward(x9)
    
    print(f"First forward pass:\n{y9_first}")
    print(f"Second forward pass (same input):\n{y9_second}")
    print(f"Outputs are identical: {np.allclose(y9_first, y9_second)}")
    print("LayerNorm is deterministic (no randomness)")
