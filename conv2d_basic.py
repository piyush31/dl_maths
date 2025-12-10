import numpy as np


def conv2d_basic(
    inputs: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray = None,
) -> np.ndarray:
    """
    2D Convolution operation (basic version without stride or padding).
    
    Performs a standard 2D convolution by sliding a kernel over the input.
    
    :param inputs: Input tensor of shape (batch, height, width, in_channels)
    :param kernel: Kernel (filter) of shape (kernel_h, kernel_w, in_channels, out_channels)
    :param bias: Optional bias of shape (out_channels,)
    :return: Output tensor of shape (batch, out_height, out_width, out_channels)
             where out_height = height - kernel_h + 1
             and   out_width = width - kernel_w + 1
    """
    batch_size, height, width, in_channels = inputs.shape
    kernel_h, kernel_w, _, out_channels = kernel.shape
    
    # Output dimensions (no padding, stride=1)
    out_height = height - kernel_h + 1
    out_width = width - kernel_w + 1
    
    # Initialize output
    output = np.zeros((batch_size, out_height, out_width, out_channels))
    
    # Perform convolution
    for b in range(batch_size):
        for h in range(out_height):
            for w in range(out_width):
                # Extract patch from input
                patch = inputs[b, h:h+kernel_h, w:w+kernel_w, :]  # (kernel_h, kernel_w, in_channels)
                
                # Reshape for matrix multiplication
                patch_reshaped = patch.reshape(-1, in_channels)  # (kernel_h*kernel_w, in_channels)
                kernel_reshaped = kernel.reshape(-1, in_channels, out_channels)  # (kernel_h*kernel_w, in_channels, out_channels)
                
                # Convolve: sum over spatial and channel dimensions
                for c_out in range(out_channels):
                    output[b, h, w, c_out] = np.sum(patch * kernel[:, :, :, c_out])
                
                # Add bias if provided
                if bias is not None:
                    output[b, h, w, :] += bias
    
    return output


def conv_transpose2d_basic(
    inputs: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray = None,
) -> np.ndarray:
    """
    2D Transposed Convolution operation (basic version without stride or padding).
    
    Also known as deconvolution or fractionally-strided convolution.
    Performs the transpose/inverse of a convolution operation.
    
    :param inputs: Input tensor of shape (batch, height, width, in_channels)
    :param kernel: Kernel (filter) of shape (kernel_h, kernel_w, out_channels, in_channels)
                   Note: order is reversed compared to conv2d
    :param bias: Optional bias of shape (out_channels,)
    :return: Output tensor of shape (batch, out_height, out_width, out_channels)
             where out_height = (height - 1) + kernel_h
             and   out_width = (width - 1) + kernel_w
    """
    batch_size, height, width, in_channels = inputs.shape
    kernel_h, kernel_w, out_channels, _ = kernel.shape
    
    # Output dimensions for transpose convolution
    out_height = (height - 1) + kernel_h
    out_width = (width - 1) + kernel_w
    
    # Initialize output
    output = np.zeros((batch_size, out_height, out_width, out_channels))
    
    # Perform transposed convolution
    for b in range(batch_size):
        for h in range(height):
            for w in range(width):
                # For each input position, place the kernel at the corresponding output position
                # scaled by the input value
                for c_in in range(in_channels):
                    value = inputs[b, h, w, c_in]
                    # Kernel has shape (kernel_h, kernel_w, out_channels, in_channels)
                    # We want to accumulate kernel[:, :, :, c_in] * value at output[h:h+kernel_h, w:w+kernel_w, :]
                    output[b, h:h+kernel_h, w:w+kernel_w, :] += kernel[:, :, :, c_in] * value
        
        # Add bias if provided
        if bias is not None:
            output[b, :, :, :] += bias
    
    return output


if __name__ == "__main__":
    print("=" * 70)
    print("Conv2D and ConvTranspose2D (Basic - No Stride/Padding)")
    print("=" * 70)
    
    # Example 1: Basic Conv2D
    print("\n--- Example 1: Basic Conv2D ---")
    # Simple 3x3 input, single channel, 2x2 kernel, 1 output channel
    inputs_1 = np.array([
        [[[1.0], [2.0], [3.0]],
         [[4.0], [5.0], [6.0]],
         [[7.0], [8.0], [9.0]]]
    ], dtype=np.float32)  # shape: (1, 3, 3, 1)
    
    kernel_1 = np.array([
        [[[0.5]], [[0.5]]],
        [[[0.5]], [[0.5]]]
    ], dtype=np.float32)  # shape: (2, 2, 1, 1)
    
    output_1 = conv2d_basic(inputs_1, kernel_1)
    print(f"Input shape: {inputs_1.shape}")
    print(f"Kernel shape: {kernel_1.shape}")
    print(f"Output shape: {output_1.shape}")
    print(f"Input:\n{inputs_1[0, :, :, 0]}")
    print(f"Output:\n{output_1[0, :, :, 0]}")
    
    # Example 2: Conv2D with multiple channels
    print("\n--- Example 2: Conv2D with Multiple Output Channels ---")
    # 5x5 input, 3 input channels (RGB-like), 3x3 kernel, 2 output channels
    inputs_2 = np.random.randn(1, 5, 5, 3)
    kernel_2 = np.random.randn(3, 3, 3, 2)  # 3x3 kernel, 3 in_channels, 2 out_channels
    bias_2 = np.array([0.1, 0.2])
    
    output_2 = conv2d_basic(inputs_2, kernel_2, bias_2)
    print(f"Input shape: {inputs_2.shape}")
    print(f"Kernel shape: {kernel_2.shape}")
    print(f"Bias shape: {bias_2.shape}")
    print(f"Output shape: {output_2.shape}")
    print(f"Output height: {5 - 3 + 1} (expected)")
    print(f"Output width: {5 - 3 + 1} (expected)")
    
    # Example 3: Conv2D with batch
    print("\n--- Example 3: Conv2D with Batch Processing ---")
    batch_size = 4
    inputs_3 = np.random.randn(batch_size, 6, 6, 3)
    kernel_3 = np.random.randn(3, 3, 3, 8)  # 3x3 kernel, 3 in_channels, 8 out_channels
    
    output_3 = conv2d_basic(inputs_3, kernel_3)
    print(f"Batch size: {batch_size}")
    print(f"Input shape: {inputs_3.shape}")
    print(f"Kernel shape: {kernel_3.shape}")
    print(f"Output shape: {output_3.shape}")
    print(f"Expected output shape: ({batch_size}, {6-3+1}, {6-3+1}, 8)")
    
    # Example 4: Basic ConvTranspose2D
    print("\n--- Example 4: Basic ConvTranspose2D ---")
    # 2x2 input, 1 channel, 3x3 kernel, 1 output channel (upsampling)
    inputs_4 = np.array([
        [[[1.0], [2.0]],
         [[3.0], [4.0]]]
    ], dtype=np.float32)  # shape: (1, 2, 2, 1)
    
    kernel_4 = np.ones((3, 3, 1, 1), dtype=np.float32)  # Simple averaging kernel
    
    output_4 = conv_transpose2d_basic(inputs_4, kernel_4)
    print(f"Input shape: {inputs_4.shape}")
    print(f"Kernel shape: {kernel_4.shape}")
    print(f"Output shape: {output_4.shape}")
    print(f"Input:\n{inputs_4[0, :, :, 0]}")
    print(f"Output:\n{output_4[0, :, :, 0]}")
    
    # Example 5: ConvTranspose2D with multiple channels
    print("\n--- Example 5: ConvTranspose2D with Multiple Channels ---")
    inputs_5 = np.random.randn(1, 3, 3, 2)  # 3x3 input, 2 input channels
    kernel_5 = np.random.randn(3, 3, 4, 2)  # 3x3 kernel, 4 output channels, 2 input channels
    bias_5 = np.array([0.1, 0.2, 0.3, 0.4])
    
    output_5 = conv_transpose2d_basic(inputs_5, kernel_5, bias_5)
    print(f"Input shape: {inputs_5.shape}")
    print(f"Kernel shape: {kernel_5.shape}")
    print(f"Output shape: {output_5.shape}")
    print(f"Output height: {(3-1) + 3} = 5 (expected)")
    print(f"Output width: {(3-1) + 3} = 5 (expected)")
    
    # Example 6: ConvTranspose2D with batch
    print("\n--- Example 6: ConvTranspose2D with Batch Processing ---")
    batch_size_6 = 2
    inputs_6 = np.random.randn(batch_size_6, 4, 4, 8)  # 4x4 input, 8 input channels
    kernel_6 = np.random.randn(3, 3, 16, 8)  # 3x3 kernel, 16 output channels, 8 input channels
    
    output_6 = conv_transpose2d_basic(inputs_6, kernel_6)
    print(f"Batch size: {batch_size_6}")
    print(f"Input shape: {inputs_6.shape}")
    print(f"Kernel shape: {kernel_6.shape}")
    print(f"Output shape: {output_6.shape}")
    print(f"Expected output shape: ({batch_size_6}, {(4-1)+3}, {(4-1)+3}, 16)")
    
    # Example 7: Understanding Conv-TransposeConv relationship
    print("\n--- Example 7: Understanding Conv-TransposeConv Relationship ---")
    # Small example showing inverse relationship
    small_input = np.array([[[[1.0], [2.0]], [[3.0], [4.0]]]], dtype=np.float32)  # (1, 2, 2, 1)
    small_kernel = np.ones((2, 2, 1, 1), dtype=np.float32)  # (2, 2, 1, 1)
    
    # Forward conv: 2x2 -> 1x1
    small_kernel_for_conv = np.ones((2, 2, 1, 1), dtype=np.float32)
    conv_result = conv2d_basic(small_input, small_kernel_for_conv)
    print(f"Conv2D: (1, 2, 2, 1) -> {conv_result.shape}")
    print(f"Conv2D result: {conv_result[0, :, :, 0]}")
    
    # Transpose conv: 1x1 -> 2x2 (approximately inverse)
    transpose_kernel = np.ones((2, 2, 1, 1), dtype=np.float32)
    transpose_result = conv_transpose2d_basic(conv_result, transpose_kernel)
    print(f"TransposeConv2D: {conv_result.shape} -> {transpose_result.shape}")
    print(f"TransposeConv2D result:\n{transpose_result[0, :, :, 0]}")
