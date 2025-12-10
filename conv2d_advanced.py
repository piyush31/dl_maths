import numpy as np


def pad_input(
    inputs: np.ndarray,
    padding: int | tuple,
) -> np.ndarray:
    """
    Apply padding to input tensor.
    
    :param inputs: Input tensor of shape (batch, height, width, channels)
    :param padding: Padding amount. If int, applies same padding on all sides.
                   If tuple (pad_h, pad_w), applies different padding on height and width.
    :return: Padded tensor
    """
    if isinstance(padding, int):
        pad_h = pad_w = padding
    else:
        pad_h, pad_w = padding
    
    return np.pad(
        inputs,
        ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)),
        mode='constant',
        constant_values=0
    )


def conv2d(
    inputs: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray = None,
    stride: int | tuple = 1,
    padding: int | tuple = 0,
) -> np.ndarray:
    """
    2D Convolution operation with stride and padding support.
    
    Performs 2D convolution with configurable stride and padding.
    
    :param inputs: Input tensor of shape (batch, height, width, in_channels)
    :param kernel: Kernel (filter) of shape (kernel_h, kernel_w, in_channels, out_channels)
    :param bias: Optional bias of shape (out_channels,)
    :param stride: Stride amount. If int, applies same stride in both dimensions.
                   If tuple (stride_h, stride_w), applies different strides.
    :param padding: Padding amount. If int, applies same padding on all sides.
                    If tuple (pad_h, pad_w), applies different padding.
    :return: Output tensor of shape (batch, out_height, out_width, out_channels)
    """
    # Parse stride and padding
    if isinstance(stride, int):
        stride_h = stride_w = stride
    else:
        stride_h, stride_w = stride
    
    # Apply padding if needed
    if padding != 0:
        inputs = pad_input(inputs, padding)
    
    batch_size, height, width, in_channels = inputs.shape
    kernel_h, kernel_w, _, out_channels = kernel.shape
    
    # Calculate output dimensions with stride
    out_height = (height - kernel_h) // stride_h + 1
    out_width = (width - kernel_w) // stride_w + 1
    
    # Initialize output
    output = np.zeros((batch_size, out_height, out_width, out_channels))
    
    # Perform convolution
    for b in range(batch_size):
        for h in range(out_height):
            for w in range(out_width):
                # Calculate input coordinates with stride
                h_start = h * stride_h
                w_start = w * stride_w
                
                # Extract patch from input
                patch = inputs[b, h_start:h_start+kernel_h, w_start:w_start+kernel_w, :]
                
                # Convolve: sum over spatial and channel dimensions
                for c_out in range(out_channels):
                    output[b, h, w, c_out] = np.sum(patch * kernel[:, :, :, c_out])
                
                # Add bias if provided
                if bias is not None:
                    output[b, h, w, :] += bias
    
    return output


def conv_transpose2d(
    inputs: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray = None,
    stride: int | tuple = 1,
    padding: int | tuple = 0,
    output_padding: int | tuple = 0,
) -> np.ndarray:
    """
    2D Transposed Convolution operation with stride and padding support.
    
    Also known as deconvolution or fractionally-strided convolution.
    Performs the transpose/inverse of a convolution operation.
    
    :param inputs: Input tensor of shape (batch, height, width, in_channels)
    :param kernel: Kernel (filter) of shape (kernel_h, kernel_w, out_channels, in_channels)
                   Note: order is reversed compared to conv2d
    :param bias: Optional bias of shape (out_channels,)
    :param stride: Stride amount. If int, applies same stride in both dimensions.
                   If tuple (stride_h, stride_w), applies different strides.
    :param padding: Padding amount to remove from output. If int, removes same padding on all sides.
                    If tuple (pad_h, pad_w), removes different padding.
    :param output_padding: Additional padding to add to output. If int, adds same padding.
                          If tuple (pad_h, pad_w), adds different padding.
    :return: Output tensor of shape (batch, out_height, out_width, out_channels)
    """
    # Parse stride, padding, and output_padding
    if isinstance(stride, int):
        stride_h = stride_w = stride
    else:
        stride_h, stride_w = stride
    
    if isinstance(padding, int):
        pad_h = pad_w = padding
    else:
        pad_h, pad_w = padding
    
    if isinstance(output_padding, int):
        out_pad_h = out_pad_w = output_padding
    else:
        out_pad_h, out_pad_w = output_padding
    
    batch_size, height, width, in_channels = inputs.shape
    kernel_h, kernel_w, out_channels, _ = kernel.shape
    
    # Calculate output dimensions for transposed convolution
    out_height = (height - 1) * stride_h - 2 * pad_h + kernel_h + out_pad_h
    out_width = (width - 1) * stride_w - 2 * pad_w + kernel_w + out_pad_w
    
    # Initialize output
    output = np.zeros((batch_size, out_height, out_width, out_channels))
    
    # Perform transposed convolution
    for b in range(batch_size):
        for h in range(height):
            for w in range(width):
                # Calculate output position with stride
                h_out = h * stride_h - pad_h
                w_out = w * stride_w - pad_w
                
                # For each input position and channel, place the kernel at the corresponding output position
                for c_in in range(in_channels):
                    value = inputs[b, h, w, c_in]
                    # Kernel has shape (kernel_h, kernel_w, out_channels, in_channels)
                    # We want to accumulate kernel[:, :, :, c_in] * value at output position
                    
                    # Calculate valid region for this kernel placement
                    h_start = max(0, h_out)
                    h_end = min(out_height, h_out + kernel_h)
                    w_start = max(0, w_out)
                    w_end = min(out_width, w_out + kernel_w)
                    
                    # Calculate offsets in kernel
                    k_h_start = max(0, -h_out)
                    k_w_start = max(0, -w_out)
                    k_h_end = k_h_start + (h_end - h_start)
                    k_w_end = k_w_start + (w_end - w_start)
                    
                    # Accumulate contributions
                    output[b, h_start:h_end, w_start:w_end, :] += \
                        kernel[k_h_start:k_h_end, k_w_start:k_w_end, :, c_in] * value
        
        # Add bias if provided
        if bias is not None:
            output[b, :, :, :] += bias
    
    return output


if __name__ == "__main__":
    print("=" * 70)
    print("Conv2D and ConvTranspose2D (Advanced - With Stride/Padding)")
    print("=" * 70)
    
    # Example 1: Conv2D with Padding
    print("\n--- Example 1: Conv2D with Padding ---")
    inputs_1 = np.random.randn(1, 5, 5, 1)
    kernel_1 = np.random.randn(3, 3, 1, 1)
    
    output_no_pad = conv2d(inputs_1, kernel_1, padding=0)
    output_pad1 = conv2d(inputs_1, kernel_1, padding=1)
    output_pad2 = conv2d(inputs_1, kernel_1, padding=2)
    
    print(f"Input shape: {inputs_1.shape}")
    print(f"Kernel shape: {kernel_1.shape}")
    print(f"Output shape (padding=0): {output_no_pad.shape}")
    print(f"Output shape (padding=1): {output_pad1.shape}")
    print(f"Output shape (padding=2): {output_pad2.shape}")
    
    # Example 2: Conv2D with Stride
    print("\n--- Example 2: Conv2D with Stride ---")
    inputs_2 = np.random.randn(1, 8, 8, 1)
    kernel_2 = np.random.randn(3, 3, 1, 1)
    
    output_stride1 = conv2d(inputs_2, kernel_2, stride=1)
    output_stride2 = conv2d(inputs_2, kernel_2, stride=2)
    output_stride3 = conv2d(inputs_2, kernel_2, stride=3)
    
    print(f"Input shape: {inputs_2.shape}")
    print(f"Output shape (stride=1): {output_stride1.shape}")
    print(f"Output shape (stride=2): {output_stride2.shape}")
    print(f"Output shape (stride=3): {output_stride3.shape}")
    
    # Example 3: Conv2D with Stride and Padding
    print("\n--- Example 3: Conv2D with Stride and Padding (keeping size) ---")
    inputs_3 = np.random.randn(1, 8, 8, 3)
    kernel_3 = np.random.randn(3, 3, 3, 16)
    
    output_3 = conv2d(inputs_3, kernel_3, stride=1, padding=1)
    
    print(f"Input shape: {inputs_3.shape}")
    print(f"Kernel shape: {kernel_3.shape}")
    print(f"Output shape (stride=1, padding=1): {output_3.shape}")
    print("Note: With padding=1 and stride=1, output height/width matches input")
    
    # Example 4: Conv2D with batch and multiple channels
    print("\n--- Example 4: Conv2D with Batch and Multiple Channels ---")
    inputs_4 = np.random.randn(4, 32, 32, 3)  # Batch of 4, RGB input
    kernel_4 = np.random.randn(5, 5, 3, 64)   # 5x5 kernel, 64 output channels
    bias_4 = np.zeros(64)
    
    output_4 = conv2d(inputs_4, kernel_4, bias=bias_4, stride=2, padding=2)
    print(f"Input shape: {inputs_4.shape}")
    print(f"Kernel shape: {kernel_4.shape}")
    print(f"Output shape (stride=2, padding=2): {output_4.shape}")
    expected_h = (32 + 2*2 - 5) // 2 + 1
    print(f"Expected output height: {expected_h}")
    
    # Example 5: ConvTranspose2D with Stride
    print("\n--- Example 5: ConvTranspose2D with Stride (upsampling) ---")
    inputs_5 = np.random.randn(1, 4, 4, 16)
    kernel_5 = np.random.randn(3, 3, 32, 16)
    
    output_stride1 = conv_transpose2d(inputs_5, kernel_5, stride=1, padding=0)
    output_stride2 = conv_transpose2d(inputs_5, kernel_5, stride=2, padding=0)
    
    print(f"Input shape: {inputs_5.shape}")
    print(f"Kernel shape: {kernel_5.shape}")
    print(f"Output shape (stride=1, padding=0): {output_stride1.shape}")
    print(f"Output shape (stride=2, padding=0): {output_stride2.shape}")
    
    # Example 6: ConvTranspose2D with Padding
    print("\n--- Example 6: ConvTranspose2D with Stride and Padding ---")
    inputs_6 = np.random.randn(1, 8, 8, 32)
    kernel_6 = np.random.randn(4, 4, 16, 32)
    
    output_6 = conv_transpose2d(inputs_6, kernel_6, stride=2, padding=1)
    
    print(f"Input shape: {inputs_6.shape}")
    print(f"Output shape (stride=2, padding=1): {output_6.shape}")
    expected_h = (8 - 1) * 2 - 2 * 1 + 4
    print(f"Expected output height: {expected_h}")
    
    # Example 7: ConvTranspose2D with Output Padding
    print("\n--- Example 7: ConvTranspose2D with Output Padding ---")
    inputs_7 = np.random.randn(1, 3, 3, 8)
    kernel_7 = np.random.randn(3, 3, 16, 8)
    
    output_no_out_pad = conv_transpose2d(inputs_7, kernel_7, stride=2, padding=0, output_padding=0)
    output_with_out_pad = conv_transpose2d(inputs_7, kernel_7, stride=2, padding=0, output_padding=1)
    
    print(f"Input shape: {inputs_7.shape}")
    print(f"Output shape (output_padding=0): {output_no_out_pad.shape}")
    print(f"Output shape (output_padding=1): {output_with_out_pad.shape}")
    
    # Example 8: Practical example - downsampling and upsampling
    print("\n--- Example 8: Practical Example - Downsample then Upsample ---")
    original_input = np.random.randn(1, 32, 32, 3)
    
    # Downsampling layer
    down_kernel = np.random.randn(3, 3, 3, 16)
    downsampled = conv2d(original_input, down_kernel, stride=2, padding=1)
    print(f"Original shape: {original_input.shape}")
    print(f"Downsampled shape (stride=2, padding=1): {downsampled.shape}")
    
    # Upsampling layer
    up_kernel = np.random.randn(3, 3, 3, 16)
    upsampled = conv_transpose2d(downsampled, up_kernel, stride=2, padding=1, output_padding=0)
    print(f"Upsampled shape (stride=2, padding=1): {upsampled.shape}")
    
    # Example 9: Different strides in height and width
    print("\n--- Example 9: Asymmetric Stride (height != width) ---")
    inputs_9 = np.random.randn(1, 16, 32, 1)
    kernel_9 = np.random.randn(3, 3, 1, 1)
    
    output_9 = conv2d(inputs_9, kernel_9, stride=(2, 1), padding=1)
    print(f"Input shape: {inputs_9.shape}")
    print(f"Stride: (2, 1) - different for height and width")
    print(f"Output shape: {output_9.shape}")
