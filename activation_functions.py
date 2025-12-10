import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    """
    Rectified Linear Unit (ReLU) activation function.
    
    ReLU(x) = max(0, x)
    Applies element-wise: any negative values are set to 0, positive values remain unchanged.
    
    :param x: Input tensor of any shape
    :return: Tensor with same shape as input, with ReLU applied
    """
    return np.maximum(0, x)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """
    Leaky Rectified Linear Unit (LeakyReLU) activation function.
    
    LeakyReLU(x) = x if x > 0 else alpha * x
    Similar to ReLU but allows a small negative gradient when x < 0, controlled by alpha.
    This helps mitigate the "dying ReLU" problem.
    
    :param x: Input tensor of any shape
    :param alpha: Small positive slope for negative values (default: 0.01)
    :return: Tensor with same shape as input, with LeakyReLU applied
    """
    return np.where(x > 0, x, alpha * x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """
    Derivative of ReLU activation function.
    
    ReLU'(x) = 1 if x > 0 else 0
    
    :param x: Input tensor of any shape
    :return: Derivative tensor with same shape as input
    """
    return (x > 0).astype(float)


def leaky_relu_derivative(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """
    Derivative of LeakyReLU activation function.
    
    LeakyReLU'(x) = 1 if x > 0 else alpha
    
    :param x: Input tensor of any shape
    :param alpha: Small positive slope (should match the alpha used in leaky_relu)
    :return: Derivative tensor with same shape as input
    """
    return np.where(x > 0, 1.0, alpha)


def tanh(x: np.ndarray) -> np.ndarray:
    """
    Hyperbolic Tangent (Tanh) activation function.
    
    tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    Maps input to range [-1, 1]. Zero-centered unlike sigmoid, often converges faster.
    
    :param x: Input tensor of any shape
    :return: Tensor with same shape as input, with tanh applied
    """
    return np.tanh(x)


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    """
    Derivative of Tanh activation function.
    
    tanh'(x) = 1 - tanh(x)^2
    
    :param x: Input tensor of any shape
    :return: Derivative tensor with same shape as input
    """
    tanh_x = np.tanh(x)
    return 1 - tanh_x ** 2


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Softmax activation function.
    
    softmax(x_i) = e^x_i / sum(e^x_j for all j)
    Converts logits to probability distribution. Output sums to 1 along specified axis.
    Uses numerical stability trick (subtract max) to prevent overflow.
    
    :param x: Input tensor of any shape
    :param axis: Axis along which to apply softmax (default: -1, last axis)
    :return: Tensor with same shape as input, probabilities summing to 1 along axis
    """
    # Subtract max for numerical stability
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def softmax_derivative(softmax_output: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Jacobian of Softmax activation function.
    
    For each output i: d(softmax_i)/d(input_j) = softmax_i * (δ_ij - softmax_j)
    where δ_ij is the Kronecker delta.
    
    Note: This returns the full Jacobian matrix for a single sample.
    For batched backpropagation, typically use cross-entropy loss derivative instead.
    
    :param softmax_output: Output from softmax function (should be probabilities summing to 1)
    :param axis: Axis along which softmax was applied (default: -1)
    :return: Jacobian matrix (for 1D input, returns 2D matrix; for higher dims, returns higher order tensor)
    """
    s = softmax_output
    # For 1D case: Jacobian[i,j] = s[i] * (1 if i==j else -s[j])
    # Generalized: Create diagonal and subtract outer products along the axis
    if s.ndim == 1:
        jacobian = np.diag(s) - np.outer(s, s)
        return jacobian
    else:
        raise NotImplementedError("Softmax derivative for multi-dimensional tensors requires custom implementation")


if __name__ == "__main__":
    print("=" * 60)
    print("ReLU and LeakyReLU Activation Functions Examples")
    print("=" * 60)
    
    # Example 1: Simple 1D array
    print("\n--- Example 1: Simple 1D Array ---")
    x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"Input: {x1}")
    print(f"ReLU output: {relu(x1)}")
    print(f"LeakyReLU output (α=0.01): {leaky_relu(x1, alpha=0.01)}")
    print(f"LeakyReLU output (α=0.2): {leaky_relu(x1, alpha=0.2)}")
    
    # Example 2: 2D array (batch of samples)
    print("\n--- Example 2: 2D Array (Batch) ---")
    x2 = np.array([
        [-2.0, -1.0, 0.5],
        [1.5, -0.5, 2.0],
        [-3.0, 0.0, 1.0]
    ])
    print(f"Input shape: {x2.shape}")
    print(f"Input:\n{x2}")
    print(f"\nReLU output:\n{relu(x2)}")
    print(f"\nLeakyReLU output (α=0.01):\n{leaky_relu(x2, alpha=0.01)}")
    
    # Example 3: Derivatives
    print("\n--- Example 3: Derivatives ---")
    print(f"Input: {x1}")
    print(f"ReLU derivative: {relu_derivative(x1)}")
    print(f"LeakyReLU derivative (α=0.01): {leaky_relu_derivative(x1, alpha=0.01)}")
    print(f"LeakyReLU derivative (α=0.2): {leaky_relu_derivative(x1, alpha=0.2)}")
    
    # Example 4: 3D array (batch with spatial dimensions)
    print("\n--- Example 4: 3D Array (e.g., from a Dense Layer) ---")
    x3 = np.random.randn(2, 3, 4) - 0.5  # Create data with mix of positive and negative
    print(f"Input shape: {x3.shape}")
    relu_out = relu(x3)
    leaky_out = leaky_relu(x3, alpha=0.1)
    print(f"ReLU output shape: {relu_out.shape}")
    print(f"LeakyReLU output shape: {leaky_out.shape}")
    print(f"Input min/max: {x3.min():.3f} / {x3.max():.3f}")
    print(f"ReLU min/max: {relu_out.min():.3f} / {relu_out.max():.3f}")
    print(f"LeakyReLU min/max: {leaky_out.min():.3f} / {leaky_out.max():.3f}")
    
    # Example 5: Integration with Dense Layer
    print("\n--- Example 5: Integration with Dense Layer ---")
    from dense_layer import dense_layer
    
    # Create sample data
    inputs = np.random.randn(3, 5)  # batch_size=3, input_features=5
    weights = np.random.randn(5, 4)  # 5 input features → 4 output features
    bias = np.random.randn(4)
    
    # Forward pass: Dense layer + ReLU activation
    dense_output = dense_layer(inputs, weights, bias)
    activated_relu = relu(dense_output)
    activated_leaky = leaky_relu(dense_output, alpha=0.1)
    
    print(f"Dense layer output shape: {dense_output.shape}")
    print(f"Dense output range: {dense_output.min():.3f} to {dense_output.max():.3f}")
    print(f"ReLU activated range: {activated_relu.min():.3f} to {activated_relu.max():.3f}")
    print(f"LeakyReLU activated range: {activated_leaky.min():.3f} to {activated_leaky.max():.3f}")
    
    # Example 6: Tanh Activation
    print("\n--- Example 6: Tanh Activation ---")
    x_tanh = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    print(f"Input: {x_tanh}")
    print(f"Tanh output: {tanh(x_tanh)}")
    print(f"Tanh output range: [{tanh(x_tanh).min():.3f}, {tanh(x_tanh).max():.3f}]")
    print(f"Tanh derivative: {tanh_derivative(x_tanh)}")
    
    # Tanh with 2D array
    x_tanh_2d = np.random.randn(3, 4) * 2  # Scaled to see wider range
    tanh_out = tanh(x_tanh_2d)
    print(f"\n2D Input shape: {x_tanh_2d.shape}")
    print(f"Tanh output range: [{tanh_out.min():.3f}, {tanh_out.max():.3f}]")
    print(f"Output sum per row (should be similar): {tanh_out.sum(axis=1)}")
    
    # Example 7: Softmax Activation
    print("\n--- Example 7: Softmax Activation ---")
    logits = np.array([1.0, 2.0, 3.0, 1.0])
    softmax_out = softmax(logits)
    print(f"Logits: {logits}")
    print(f"Softmax output: {softmax_out}")
    print(f"Sum of probabilities: {softmax_out.sum():.6f}")  # Should be ~1.0
    
    # Softmax with 2D array (batch of samples)
    print(f"\n--- Softmax with 2D batch ---")
    logits_2d = np.random.randn(3, 5) * 2  # 3 samples, 5 classes
    print(f"Logits shape: {logits_2d.shape}")
    softmax_2d = softmax(logits_2d, axis=-1)
    print(f"Softmax output shape: {softmax_2d.shape}")
    print(f"Sum of probabilities per sample (axis=-1):")
    print(softmax_2d.sum(axis=-1))  # Should be all 1.0
    print(f"Softmax output (first 2 samples):\n{softmax_2d[:2]}")
    
    # Example 8: Softmax Derivative (Jacobian for single sample)
    print(f"\n--- Softmax Derivative (Jacobian) ---")
    logits_single = np.array([1.0, 2.0, 3.0])
    softmax_single = softmax(logits_single)
    jacobian = softmax_derivative(softmax_single)
    print(f"Softmax output: {softmax_single}")
    print(f"Jacobian shape: {jacobian.shape}")
    print(f"Jacobian matrix:\n{jacobian}")
    print(f"Diagonal entries (should match softmax * (1 - softmax)):")
    print(np.diag(jacobian))
    print(f"Expected (softmax * (1 - softmax)): {softmax_single * (1 - softmax_single)}")
    
    # Example 9: Comparison of activations
    print("\n--- Example 9: Activation Comparison ---")
    x_compare = np.linspace(-3, 3, 7)
    print(f"Input: {x_compare}")
    print(f"ReLU:       {relu(x_compare)}")
    print(f"LeakyReLU:  {leaky_relu(x_compare, alpha=0.1)}")
    print(f"Tanh:       {tanh(x_compare)}")
    print(f"Softmax (normalized): {softmax(x_compare)}")  # Shows probability distribution
