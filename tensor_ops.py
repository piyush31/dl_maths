import numpy as np


class TensorOps:
    """
    Tensor Shape Manipulation Operations.
    
    These operations are fundamental for reshaping data flow in neural networks:
    - Flatten: Converts multi-dimensional tensors to 1D or 2D (for FC layers)
    - Reshape: Changes tensor shape while preserving element count
    - Permute: Reorders dimensions (transpose generalization)
    
    Important: These operations are differentiable and critical for understanding
    tensor transformations in deep learning pipelines.
    """
    
    @staticmethod
    def flatten(x: np.ndarray, start_dim: int = 1) -> np.ndarray:
        """
        Flatten tensor from start_dim onwards.
        
        Commonly used to convert CNN feature maps to flat input for FC layer.
        
        :param x: Input tensor of shape (batch, ...)
        :param start_dim: Dimension to start flattening from (default: 1 = keep batch)
        :return: Flattened tensor
        """
        shape = x.shape
        # Keep dimensions before start_dim, flatten everything else
        new_shape = shape[:start_dim] + (-1,)
        return x.reshape(new_shape)
    
    @staticmethod
    def reshape(x: np.ndarray, shape: tuple) -> np.ndarray:
        """
        Reshape tensor to new shape.
        
        :param x: Input tensor
        :param shape: Target shape
        :return: Reshaped tensor
        """
        return x.reshape(shape)
    
    @staticmethod
    def permute(x: np.ndarray, dims: tuple) -> np.ndarray:
        """
        Permute (transpose) tensor dimensions.
        
        Generalizes 2D transpose to arbitrary dimensions.
        
        :param x: Input tensor
        :param dims: New order of dimensions
        :return: Tensor with permuted dimensions
        """
        return np.transpose(x, dims)
    
    @staticmethod
    def squeeze(x: np.ndarray, dim: int = None) -> np.ndarray:
        """
        Remove dimensions of size 1.
        
        :param x: Input tensor
        :param dim: Specific dimension to squeeze (optional)
        :return: Squeezed tensor
        """
        if dim is None:
            return np.squeeze(x)
        else:
            return np.squeeze(x, axis=dim)
    
    @staticmethod
    def unsqueeze(x: np.ndarray, dim: int) -> np.ndarray:
        """
        Add a dimension of size 1 at specified position.
        
        :param x: Input tensor
        :param dim: Position to insert new dimension
        :return: Tensor with added dimension
        """
        return np.expand_dims(x, axis=dim)
    
    @staticmethod
    def transpose(x: np.ndarray) -> np.ndarray:
        """
        Transpose last two dimensions (2D transpose for 2D+).
        
        :param x: Input tensor
        :param :return: Transposed tensor
        """
        return np.swapaxes(x, -2, -1)


class Flatten:
    """Flatten layer for neural networks."""
    
    def __init__(self, start_dim: int = 1):
        """
        Initialize Flatten layer.
        
        :param start_dim: Dimension to start flattening from
        """
        self.start_dim = start_dim
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass of Flatten."""
        return TensorOps.flatten(x, start_dim=self.start_dim)
    
    def backward(self, grad_output: np.ndarray, input_shape: tuple) -> np.ndarray:
        """
        Backward pass of Flatten.
        
        :param grad_output: Gradient of loss w.r.t. output
        :param input_shape: Original input shape to restore
        :return: Reshaped gradient
        """
        return grad_output.reshape(input_shape)


class Reshape:
    """Reshape layer for neural networks."""
    
    def __init__(self, shape: tuple):
        """
        Initialize Reshape layer.
        
        :param shape: Target shape (should include batch dimension)
        """
        self.shape = shape
        self.input_shape = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass of Reshape."""
        self.input_shape = x.shape
        return TensorOps.reshape(x, self.shape)
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass of Reshape.
        
        :param grad_output: Gradient of loss w.r.t. output
        :return: Reshaped gradient
        """
        return grad_output.reshape(self.input_shape)


class Permute:
    """Permute (transpose) layer for neural networks."""
    
    def __init__(self, dims: tuple):
        """
        Initialize Permute layer.
        
        :param dims: New order of dimensions
        """
        self.dims = dims
        # Compute inverse permutation for backward pass
        self.inv_dims = tuple(np.argsort(dims))
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass of Permute."""
        return TensorOps.permute(x, self.dims)
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass of Permute.
        
        :param grad_output: Gradient of loss w.r.t. output
        :return: Permuted gradient using inverse permutation
        """
        return TensorOps.permute(grad_output, self.inv_dims)


if __name__ == "__main__":
    print("=" * 70)
    print("Tensor Shape Operations (Flatten, Reshape, Permute)")
    print("=" * 70)
    
    # Example 1: Flatten layer basics
    print("\n--- Example 1: Flatten Layer Basics ---")
    x1 = np.random.randn(4, 32, 32, 3)  # Batch of 4 images, 32x32 RGB
    
    flatten1 = Flatten(start_dim=1)
    y1 = flatten1.forward(x1)
    
    print(f"Input shape (batch, H, W, C): {x1.shape}")
    print(f"Flattened shape (batch, flattened): {y1.shape}")
    print(f"Flattened dimension: 32 * 32 * 3 = {32 * 32 * 3}")
    print(f"Ready for fully connected layer")
    
    # Example 2: Flatten keeps batch dimension
    print("\n--- Example 2: Flatten with Different start_dim ---")
    x2 = np.random.randn(2, 10, 5, 3)
    
    flatten_0 = Flatten(start_dim=0)  # Flatten everything
    flatten_1 = Flatten(start_dim=1)  # Keep batch
    flatten_2 = Flatten(start_dim=2)  # Keep batch and first dim
    
    y2_0 = flatten_0.forward(x2)
    y2_1 = flatten_1.forward(x2)
    y2_2 = flatten_2.forward(x2)
    
    print(f"Input shape: {x2.shape}")
    print(f"start_dim=0: {y2_0.shape} (flatten all)")
    print(f"start_dim=1: {y2_1.shape} (keep batch)")
    print(f"start_dim=2: {y2_2.shape} (keep batch + dim1)")
    
    # Example 3: Backward pass through Flatten
    print("\n--- Example 3: Backward Pass (Gradient Flow) ---")
    x3 = np.random.randn(2, 4, 4, 3)
    flatten3 = Flatten(start_dim=1)
    
    y3 = flatten3.forward(x3)
    grad_output = np.ones_like(y3)
    grad_input = flatten3.backward(grad_output, x3.shape)
    
    print(f"Input shape: {x3.shape}")
    print(f"Output shape: {y3.shape}")
    print(f"Gradient output shape: {grad_output.shape}")
    print(f"Gradient input shape (after backward): {grad_input.shape}")
    print(f"Gradients properly reshaped back to input dimensions")
    
    # Example 4: Reshape layer
    print("\n--- Example 4: Reshape Layer ---")
    x4 = np.random.randn(2, 8, 8, 3)
    
    reshape4 = Reshape((2, 16, 16, 3))  # Conceptual reshape (different layout)
    # Note: This would fail if elements don't match, so let's do valid reshape
    reshape4 = Reshape((2, 64, 3))
    
    y4 = reshape4.forward(x4)
    print(f"Input shape: {x4.shape}, total elements: {np.prod(x4.shape)}")
    print(f"Reshaped to: {y4.shape}, total elements: {np.prod(y4.shape)}")
    
    # Example 5: Reshape - fully connected to convolutional
    print("\n--- Example 5: Reshape - FC Output to Conv-like ---")
    x5_fc_output = np.random.randn(8, 256)  # Batch of 8, 256 features from FC
    
    reshape5 = Reshape((8, 16, 16, 1))  # Reshape to spatial format
    y5 = reshape5.forward(x5_fc_output)
    
    print(f"FC output shape (batch, features): {x5_fc_output.shape}")
    print(f"Reshaped to spatial (batch, H, W, C): {y5.shape}")
    print(f"Total elements preserved: {x5_fc_output.size} = {y5.size}")
    
    # Example 6: Permute - channel-first to channel-last
    print("\n--- Example 6: Permute - Channel Order Conversion ---")
    x6 = np.random.randn(4, 3, 32, 32)  # Channel-first (PyTorch style)
    
    # Convert to channel-last
    permute6 = Permute((0, 2, 3, 1))  # (batch, C, H, W) -> (batch, H, W, C)
    y6 = permute6.forward(x6)
    
    print(f"Channel-first (batch, C, H, W): {x6.shape}")
    print(f"Channel-last (batch, H, W, C): {y6.shape}")
    
    # Verify inverse
    y6_back = permute6.backward(np.zeros_like(y6))  # Gradient computation
    print(f"Using inverse permutation recovers original shape")
    
    # Example 7: Permute - transpose dimensions
    print("\n--- Example 7: Permute - General Transpose ---")
    x7 = np.random.randn(2, 3, 4, 5)  # 4D tensor
    
    # Various permutations
    perm1 = Permute((0, 1, 2, 3))  # Identity
    perm2 = Permute((3, 2, 1, 0))  # Reverse all dims
    perm3 = Permute((0, 3, 1, 2))  # Specific reordering
    
    y7_1 = perm1.forward(x7)
    y7_2 = perm2.forward(x7)
    y7_3 = perm3.forward(x7)
    
    print(f"Original: {x7.shape}")
    print(f"Identity (0,1,2,3): {y7_1.shape}")
    print(f"Reverse (3,2,1,0): {y7_2.shape}")
    print(f"Custom (0,3,1,2): {y7_3.shape}")
    
    # Example 8: Squeeze and unsqueeze
    print("\n--- Example 8: Squeeze and Unsqueeze ---")
    x8 = np.random.randn(4, 1, 32, 32)  # Has singleton dimension
    
    squeezed = TensorOps.squeeze(x8, dim=1)
    print(f"Original with singleton: {x8.shape}")
    print(f"After squeeze(dim=1): {squeezed.shape}")
    
    unsqueezed = TensorOps.unsqueeze(squeezed, dim=1)
    print(f"After unsqueeze(dim=1): {unsqueezed.shape}")
    
    # Example 9: Conv to FC transition in networks
    print("\n--- Example 9: Conv to FC Transition Pattern ---")
    print("Typical CNN -> FC transition:")
    print("  1. Conv layers: (batch, H, W, C)")
    print("  2. Global Average Pooling: (batch, C)")
    print("  3. Flatten (already flat): (batch, C)")
    print("  4. FC layers: (batch, features)")
    
    # Simulate
    conv_output = np.random.randn(32, 8, 8, 64)  # After conv
    gap_output = conv_output.mean(axis=(1, 2))  # Global average pool
    
    print(f"Conv output: {conv_output.shape}")
    print(f"After GAP: {gap_output.shape}")
    print(f"Can directly go to FC layer")
    
    # Example 10: Tensor operations in practice
    print("\n--- Example 10: Practical Tensor Operations ---")
    print("Common patterns in modern networks:")
    print("\n  Vision Transformer:")
    print("    Input: (batch, H, W, C)")
    print("    Patch embedding: flatten patches -> (batch, num_patches, patch_dim)")
    
    batch, H, W, C = 8, 32, 32, 3
    patch_size = 4
    num_patches = (H // patch_size) * (W // patch_size)
    patch_dim = patch_size * patch_size * C
    
    x10 = np.random.randn(batch, H, W, C)
    # Reshape to patches
    x10_patches = x10.reshape(batch, H // patch_size, patch_size, W // patch_size, patch_size, C)
    x10_patches = x10_patches.transpose(0, 1, 3, 2, 4, 5)
    x10_patches = x10_patches.reshape(batch, num_patches, patch_dim)
    
    print(f"Input image: {x10.shape}")
    print(f"After patching: {x10_patches.shape}")
    
    # Example with RNN
    print("\n  RNN processing:")
    print("    Input sequence: (batch, seq_len, features)")
    print("    Need to process time steps: iterate or transpose")
    
    x10_rnn = np.random.randn(32, 128, 50)  # batch, seq_len, features
    print(f"RNN input: {x10_rnn.shape}")
    
    # Transpose for time-major processing if needed
    x10_time_major = np.transpose(x10_rnn, (1, 0, 2))
    print(f"Time-major format: {x10_time_major.shape} (seq_len, batch, features)")
