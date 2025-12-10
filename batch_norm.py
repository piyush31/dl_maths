import numpy as np


class BatchNorm:
    """
    Batch Normalization layer.
    
    Normalizes inputs across the batch dimension to have mean 0 and variance 1,
    then applies learnable affine transformation (scale and shift).
    
    During training: normalizes using batch statistics
    During inference: normalizes using running statistics (exponential moving average)
    """
    
    def __init__(self, num_features: int, epsilon: float = 1e-5, momentum: float = 0.1):
        """
        Initialize BatchNorm layer.
        
        :param num_features: Number of features to normalize
        :param epsilon: Small constant for numerical stability
        :param momentum: Momentum for running statistics update (default: 0.1)
        """
        self.num_features = num_features
        self.epsilon = epsilon
        self.momentum = momentum
        
        # Learnable parameters
        self.gamma = np.ones(num_features)  # Scale (weight)
        self.beta = np.zeros(num_features)  # Shift (bias)
        
        # Running statistics (for inference)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        
        # Cache for backward pass
        self.cache = None
    
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Forward pass of BatchNorm.
        
        :param x: Input tensor of shape (..., num_features)
        :param training: If True, use batch statistics; if False, use running statistics
        :return: Normalized output with same shape as input
        """
        if training:
            # Compute batch statistics
            # Reshape to (batch_size, num_features) for easier computation
            if x.ndim == 2:
                batch_size = x.shape[0]
                x_flat = x
            else:
                # For higher dimensional inputs (e.g., 3D, 4D), compute mean/var over all dims except last
                batch_size = np.prod(x.shape[:-1])
                x_flat = x.reshape(-1, self.num_features)
            
            batch_mean = np.mean(x_flat, axis=0)
            batch_var = np.var(x_flat, axis=0)
            
            # Normalize
            x_hat = (x_flat - batch_mean) / np.sqrt(batch_var + self.epsilon)
            
            # Scale and shift
            out = self.gamma * x_hat + self.beta
            
            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            
            # Cache for backward pass
            self.cache = (x_flat, batch_mean, batch_var, x_hat)
            
            # Reshape back to original shape
            if x.ndim > 2:
                out = out.reshape(x.shape)
            
            return out
        else:
            # Use running statistics
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
            return self.gamma * x_hat + self.beta
    
    def backward(self, grad_output: np.ndarray) -> tuple:
        """
        Backward pass of BatchNorm.
        
        :param grad_output: Gradient of loss w.r.t. output
        :return: (grad_input, grad_gamma, grad_beta)
        """
        x_flat, batch_mean, batch_var, x_hat = self.cache
        batch_size = x_flat.shape[0]
        
        # Gradient w.r.t. scale and shift
        if grad_output.ndim > 2:
            grad_output_flat = grad_output.reshape(-1, self.num_features)
        else:
            grad_output_flat = grad_output
        
        grad_gamma = np.sum(grad_output_flat * x_hat, axis=0)
        grad_beta = np.sum(grad_output_flat, axis=0)
        
        # Gradient w.r.t. normalized input
        grad_x_hat = grad_output_flat * self.gamma
        
        # Gradient w.r.t. variance and mean
        grad_var = np.sum(grad_x_hat * (x_flat - batch_mean) * -0.5 * (batch_var + self.epsilon) ** -1.5, axis=0)
        grad_mean = np.sum(grad_x_hat * -1 / np.sqrt(batch_var + self.epsilon), axis=0) + \
                    grad_var * np.sum(-2 * (x_flat - batch_mean), axis=0) / batch_size
        
        # Gradient w.r.t. input
        grad_input = grad_x_hat / np.sqrt(batch_var + self.epsilon) + \
                     grad_var * 2 * (x_flat - batch_mean) / batch_size + \
                     grad_mean / batch_size
        
        return grad_input, grad_gamma, grad_beta
    
    def set_parameters(self, gamma: np.ndarray, beta: np.ndarray):
        """Set gamma and beta parameters."""
        self.gamma = gamma.copy()
        self.beta = beta.copy()


if __name__ == "__main__":
    print("=" * 70)
    print("Batch Normalization Implementation")
    print("=" * 70)
    
    # Example 1: Simple 2D batch normalization
    print("\n--- Example 1: Simple 2D Batch Normalization ---")
    batch_norm = BatchNorm(num_features=3)
    
    # Create input with different scales
    x1 = np.array([
        [100.0, 200.0, 300.0],
        [110.0, 210.0, 310.0],
        [120.0, 220.0, 320.0],
        [130.0, 230.0, 330.0]
    ], dtype=np.float32)  # shape: (4, 3)
    
    print(f"Input shape: {x1.shape}")
    print(f"Input mean: {x1.mean(axis=0)}")
    print(f"Input std: {x1.std(axis=0)}")
    
    y1 = batch_norm.forward(x1, training=True)
    print(f"\nOutput shape: {y1.shape}")
    print(f"Output mean: {y1.mean(axis=0)}")
    print(f"Output std: {y1.std(axis=0)}")
    print("Output is normalized (mean ≈ 0, std ≈ 1)")
    
    # Example 2: Effect of learnable parameters
    print("\n--- Example 2: Learnable Parameters (gamma and beta) ---")
    batch_norm2 = BatchNorm(num_features=2)
    batch_norm2.gamma = np.array([2.0, 0.5])  # Scale
    batch_norm2.beta = np.array([1.0, -1.0])   # Shift
    
    x2 = np.random.randn(5, 2) * 10 + 50
    y2 = batch_norm2.forward(x2, training=True)
    
    print(f"Input shape: {x2.shape}")
    print(f"Gamma (scale): {batch_norm2.gamma}")
    print(f"Beta (shift): {batch_norm2.beta}")
    print(f"Output after normalization and transformation:")
    print(f"  Mean: {y2.mean(axis=0)}")
    print(f"  Std: {y2.std(axis=0)}")
    
    # Example 3: Training vs Inference mode
    print("\n--- Example 3: Training vs Inference Mode ---")
    batch_norm3 = BatchNorm(num_features=3, momentum=0.1)
    
    # Training: use batch statistics
    x_train1 = np.random.randn(8, 3) * 5 + 10
    y_train1 = batch_norm3.forward(x_train1, training=True)
    
    x_train2 = np.random.randn(8, 3) * 5 + 10
    y_train2 = batch_norm3.forward(x_train2, training=True)
    
    print(f"After 2 training batches:")
    print(f"Running mean: {batch_norm3.running_mean}")
    print(f"Running var: {batch_norm3.running_var}")
    
    # Inference: use running statistics
    x_test = np.random.randn(4, 3) * 5 + 10
    y_test = batch_norm3.forward(x_test, training=False)
    print(f"\nInference output (using running statistics):")
    print(f"Output shape: {y_test.shape}")
    
    # Example 4: Batch normalization on high-dimensional input (4D like images)
    print("\n--- Example 4: Batch Normalization on 4D Input (Images) ---")
    batch_norm4 = BatchNorm(num_features=3)  # 3 channels (RGB)
    
    # Input shape: (batch=2, height=4, width=4, channels=3)
    x4 = np.random.randn(2, 4, 4, 3) * 10 + 50
    print(f"Input shape (batch, height, width, channels): {x4.shape}")
    
    y4 = batch_norm4.forward(x4, training=True)
    print(f"Output shape: {y4.shape}")
    print(f"Output normalized across batch and spatial dimensions")
    
    # Verify normalization
    y4_flat = y4.reshape(-1, 3)
    print(f"Output mean per channel: {y4_flat.mean(axis=0)}")
    print(f"Output std per channel: {y4_flat.std(axis=0)}")
    
    # Example 5: Effect of epsilon on numerical stability
    print("\n--- Example 5: Epsilon for Numerical Stability ---")
    # Input with very small variance
    x5 = np.ones((4, 2)) * 10.0
    x5 += np.random.randn(4, 2) * 1e-6  # Very small perturbations
    
    bn_small_eps = BatchNorm(num_features=2, epsilon=1e-8)
    bn_large_eps = BatchNorm(num_features=2, epsilon=1e-2)
    
    y5_small = bn_small_eps.forward(x5, training=True)
    y5_large = bn_large_eps.forward(x5, training=True)
    
    print(f"Input variance: {x5.var(axis=0)}")
    print(f"Output with epsilon=1e-8: {y5_small}")
    print(f"Output with epsilon=1e-2: {y5_large}")
    print("Larger epsilon helps with stability when variance is very small")
    
    # Example 6: Backward pass (gradient computation)
    print("\n--- Example 6: Backward Pass (Gradient Computation) ---")
    batch_norm6 = BatchNorm(num_features=2)
    
    x6 = np.random.randn(4, 2)
    y6 = batch_norm6.forward(x6, training=True)
    
    # Simulate gradient from loss
    grad_output = np.random.randn(*y6.shape)
    
    grad_input, grad_gamma, grad_beta = batch_norm6.backward(grad_output)
    
    print(f"Forward pass output shape: {y6.shape}")
    print(f"Gradient w.r.t. output shape: {grad_output.shape}")
    print(f"Gradient w.r.t. input shape: {grad_input.shape}")
    print(f"Gradient w.r.t. gamma shape: {grad_gamma.shape}")
    print(f"Gradient w.r.t. beta shape: {grad_beta.shape}")
    
    # Example 7: Multiple batch processing with momentum
    print("\n--- Example 7: Running Statistics with Momentum ---")
    batch_norm7 = BatchNorm(num_features=1, momentum=0.1)
    
    print(f"Initial running_mean: {batch_norm7.running_mean}")
    print(f"Initial running_var: {batch_norm7.running_var}")
    
    for i in range(5):
        x_batch = np.random.randn(8, 1) * (i + 1) + (i * 10)
        _ = batch_norm7.forward(x_batch, training=True)
        print(f"After batch {i+1}: running_mean={batch_norm7.running_mean[0]:.3f}, running_var={batch_norm7.running_var[0]:.3f}")
