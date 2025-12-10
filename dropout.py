import numpy as np


class Dropout:
    """
    Dropout Layer - Stochastic Regularization.
    
    During training: randomly sets activations to zero with probability p,
    and scales remaining activations by 1/(1-p) to maintain expected value.
    
    During inference: no dropout is applied (identity operation).
    
    This prevents co-adaptation of neurons and acts as an ensemble of networks.
    """
    
    def __init__(self, p: float = 0.5):
        """
        Initialize Dropout layer.
        
        :param p: Dropout probability (probability of dropping a neuron)
        """
        assert 0 <= p < 1, "Dropout probability must be in [0, 1)"
        self.p = p
        self.mask = None
    
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Forward pass of Dropout.
        
        :param x: Input tensor of any shape
        :param training: If True, apply dropout; if False, return input unchanged
        :return: Output tensor with same shape as input
        """
        if not training or self.p == 0:
            return x
        
        # Create dropout mask: 1 with probability (1-p), 0 with probability p
        self.mask = np.random.binomial(1, 1 - self.p, size=x.shape) / (1 - self.p)
        
        return x * self.mask
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass of Dropout.
        
        :param grad_output: Gradient of loss w.r.t. output
        :return: Gradient of loss w.r.t. input
        """
        if self.mask is None:
            return grad_output
        
        return grad_output * self.mask


if __name__ == "__main__":
    print("=" * 70)
    print("Dropout Layer Implementation")
    print("=" * 70)
    
    # Example 1: Dropout effect on activations
    print("\n--- Example 1: Dropout Effect on Activations ---")
    dropout = Dropout(p=0.5)
    
    x1 = np.ones((4, 8)) * 2.0
    print(f"Input shape: {x1.shape}")
    print(f"Input (constant 2.0):\n{x1}")
    
    y1_train = dropout.forward(x1, training=True)
    print(f"\nAfter dropout (training=True, p=0.5):\n{y1_train}")
    print(f"Proportion of zeros: {(y1_train == 0).mean():.1%}")
    print(f"Mean of non-zero values: {y1_train[y1_train != 0].mean():.3f} (should be ~2.0)")
    
    # Example 2: Training vs inference
    print("\n--- Example 2: Training vs Inference Mode ---")
    dropout2 = Dropout(p=0.5)
    x2 = np.random.randn(5, 10)
    
    y2_train = dropout2.forward(x2.copy(), training=True)
    y2_inference = dropout2.forward(x2.copy(), training=False)
    
    print(f"Input shape: {x2.shape}")
    print(f"Output (training=True) shape: {y2_train.shape}, sparsity: {(y2_train == 0).mean():.1%}")
    print(f"Output (training=False) shape: {y2_inference.shape}")
    print(f"Inference output equals input: {np.allclose(y2_inference, x2)}")
    
    # Example 3: Different dropout rates
    print("\n--- Example 3: Different Dropout Rates ---")
    x3 = np.ones((100, 100))
    
    rates = [0.0, 0.2, 0.5, 0.8]
    for rate in rates:
        dropout_rate = Dropout(p=rate)
        y3 = dropout_rate.forward(x3, training=True)
        sparsity = (y3 == 0).mean()
        mean_val = y3[y3 != 0].mean() if (y3 != 0).any() else 0
        print(f"p={rate}: sparsity={sparsity:.1%}, mean of non-zero={mean_val:.3f}")
    
    # Example 4: Scaling invariance
    print("\n--- Example 4: Scaling Maintains Expected Value ---")
    dropout4 = Dropout(p=0.5)
    x4 = np.random.randn(1000, 1000) * 5
    
    y4 = dropout4.forward(x4, training=True)
    
    print(f"Input mean: {x4.mean():.4f}")
    print(f"Input std: {x4.std():.4f}")
    print(f"Output mean (should be close to input): {y4.mean():.4f}")
    print(f"Output std (should be close to input): {y4.std():.4f}")
    
    # Example 5: Ensemble interpretation
    print("\n--- Example 5: Ensemble Interpretation ---")
    dropout5 = Dropout(p=0.3)
    x5 = np.array([[1.0, 2.0, 3.0]])
    
    print("Same input through dropout multiple times (different masks):")
    for i in range(5):
        y5 = dropout5.forward(x5.copy(), training=True)
        print(f"  Forward {i+1}: {y5[0]}")
    
    # Example 6: Backward pass
    print("\n--- Example 6: Backward Pass ---")
    dropout6 = Dropout(p=0.5)
    x6 = np.random.randn(3, 4)
    
    y6 = dropout6.forward(x6, training=True)
    grad_output = np.ones_like(y6)
    grad_input = dropout6.backward(grad_output)
    
    print(f"Input shape: {x6.shape}")
    print(f"Output shape: {y6.shape}")
    print(f"Gradient shape: {grad_input.shape}")
    print(f"Gradient matches mask: {np.allclose(grad_input, dropout6.mask)}")
    
    # Example 7: Higher dimensional inputs
    print("\n--- Example 7: Higher Dimensional Inputs (4D - Images) ---")
    dropout7 = Dropout(p=0.5)
    
    # Input shape: (batch=2, channels=3, height=4, width=4)
    x7 = np.random.randn(2, 3, 4, 4)
    
    y7 = dropout7.forward(x7, training=True)
    
    print(f"Input shape (batch, channels, height, width): {x7.shape}")
    print(f"Output shape: {y7.shape}")
    print(f"Sparsity: {(y7 == 0).mean():.1%}")
    
    # Example 8: Effect on signal flow
    print("\n--- Example 8: Signal Flow with Dropout ---")
    x8 = np.ones((1000,))
    dropout8 = Dropout(p=0.5)
    
    # Multiple dropout applications in sequence
    y8 = x8.copy()
    print("Applying dropout 5 times in sequence:")
    for layer in range(5):
        y8 = dropout8.forward(y8, training=True)
        active_fraction = (y8 != 0).mean()
        print(f"  Layer {layer+1}: {active_fraction:.1%} of units active")
    
    # Example 9: Practical usage in neural network
    print("\n--- Example 9: Practical Usage Pattern ---")
    print("Typical usage in a neural network layer:")
    print("  1. Linear transformation: x @ W + b")
    print("  2. Activation: relu(linear_output)")
    print("  3. Dropout: dropout(activated, p=0.5)")
    print("  4. During training: different masks each forward pass")
    print("  5. During inference: no dropout (output scales correctly)")
    
    # Simulate this pattern
    x9 = np.random.randn(32, 100)  # Batch of 32 samples, 100 features
    W9 = np.random.randn(100, 64)
    
    # Training
    linear_out = x9 @ W9
    relu_out = np.maximum(0, linear_out)
    dropout9 = Dropout(p=0.5)
    final_train = dropout9.forward(relu_out, training=True)
    
    # Inference
    final_inference = dropout9.forward(relu_out, training=False)
    
    print(f"Input: {x9.shape}")
    print(f"After linear: {linear_out.shape}")
    print(f"After ReLU: {relu_out.shape}")
    print(f"After Dropout (training): {final_train.shape}, sparsity={( final_train == 0).mean():.1%}")
    print(f"After Dropout (inference): {final_inference.shape}, sparsity={(final_inference == 0).mean():.1%}")
