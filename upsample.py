import numpy as np


class Upsample:
    """
    Upsampling Layer - Increases spatial dimensions.
    
    Supports two interpolation methods:
    1. Nearest Neighbor: Simple, fast, creates blocky artifacts
    2. Bilinear: Smoother results, more computation
    
    Used in:
    - Segmentation networks (decoders)
    - Super-resolution
    - Generative models (GANs, VAE decoders)
    """
    
    def __init__(self, scale_factor: int, mode: str = "nearest"):
        """
        Initialize Upsample layer.
        
        :param scale_factor: Integer scaling factor (e.g., 2x upsampling)
        :param mode: Interpolation method - "nearest" or "bilinear"
        """
        assert mode in ["nearest", "bilinear"], "Mode must be 'nearest' or 'bilinear'"
        assert scale_factor > 0, "Scale factor must be positive"
        
        self.scale_factor = scale_factor
        self.mode = mode
    
    def _upsample_nearest(self, x: np.ndarray) -> np.ndarray:
        """
        Nearest neighbor upsampling.
        
        Each pixel is repeated scale_factor times in both dimensions.
        
        :param x: Input of shape (batch, height, width, channels)
        :return: Upsampled tensor of shape (batch, height*scale, width*scale, channels)
        """
        batch, height, width, channels = x.shape
        scale = self.scale_factor
        
        # Repeat along height
        upsampled = np.repeat(x, scale, axis=1)
        # Repeat along width
        upsampled = np.repeat(upsampled, scale, axis=2)
        
        return upsampled
    
    def _upsample_bilinear(self, x: np.ndarray) -> np.ndarray:
        """
        Bilinear interpolation upsampling.
        
        Interpolates pixel values based on 4 nearest neighbors.
        
        :param x: Input of shape (batch, height, width, channels)
        :return: Upsampled tensor of shape (batch, height*scale, width*scale, channels)
        """
        batch, height, width, channels = x.shape
        scale = self.scale_factor
        
        new_height = height * scale
        new_width = width * scale
        
        output = np.zeros((batch, new_height, new_width, channels))
        
        # For each position in output
        for b in range(batch):
            for h_out in range(new_height):
                for w_out in range(new_width):
                    # Map back to input coordinates
                    h_in = h_out / scale
                    w_in = w_out / scale
                    
                    # Get surrounding pixel coordinates
                    h1 = int(np.floor(h_in))
                    h2 = min(h1 + 1, height - 1)
                    w1 = int(np.floor(w_in))
                    w2 = min(w1 + 1, width - 1)
                    
                    # Interpolation weights
                    h_weight = h_in - h1
                    w_weight = w_in - w1
                    
                    # Bilinear interpolation
                    for c in range(channels):
                        v00 = x[b, h1, w1, c]
                        v01 = x[b, h1, w2, c]
                        v10 = x[b, h2, w1, c]
                        v11 = x[b, h2, w2, c]
                        
                        # Interpolate
                        v0 = v00 * (1 - w_weight) + v01 * w_weight
                        v1 = v10 * (1 - w_weight) + v11 * w_weight
                        output[b, h_out, w_out, c] = v0 * (1 - h_weight) + v1 * h_weight
        
        return output
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass of Upsample layer.
        
        :param x: Input tensor of shape (batch, height, width, channels)
        :return: Upsampled tensor
        """
        if self.mode == "nearest":
            return self._upsample_nearest(x)
        else:  # bilinear
            return self._upsample_bilinear(x)


class UpSample2d:
    """
    Alternative implementation for 2D upsampling with size specification.
    """
    
    def __init__(self, size: tuple = None, scale_factor: int = None, mode: str = "nearest"):
        """
        Initialize UpSample2d.
        
        :param size: Target output size (height, width)
        :param scale_factor: Scaling multiplier
        :param mode: "nearest" or "bilinear"
        """
        assert (size is None) != (scale_factor is None), \
            "Either size or scale_factor must be specified"
        
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass with flexible sizing.
        
        :param x: Input tensor of shape (batch, height, width, channels)
        :return: Upsampled tensor
        """
        batch, height, width, channels = x.shape
        
        # Determine output size
        if self.size is not None:
            target_h, target_w = self.size
        else:
            target_h = height * self.scale_factor
            target_w = width * self.scale_factor
        
        if self.mode == "nearest":
            return self._upsample_nearest_to_size(x, target_h, target_w)
        else:
            return self._upsample_bilinear_to_size(x, target_h, target_w)
    
    def _upsample_nearest_to_size(self, x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Nearest neighbor upsampling to specific size."""
        batch, height, width, channels = x.shape
        output = np.zeros((batch, target_h, target_w, channels))
        
        for b in range(batch):
            for h_out in range(target_h):
                for w_out in range(target_w):
                    # Map to input
                    h_in = int(h_out * height / target_h)
                    w_in = int(w_out * width / target_w)
                    output[b, h_out, w_out, :] = x[b, h_in, w_in, :]
        
        return output
    
    def _upsample_bilinear_to_size(self, x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Bilinear interpolation to specific size."""
        batch, height, width, channels = x.shape
        output = np.zeros((batch, target_h, target_w, channels))
        
        for b in range(batch):
            for h_out in range(target_h):
                for w_out in range(target_w):
                    # Map to input coordinates
                    h_in = h_out * height / target_h
                    w_in = w_out * width / target_w
                    
                    h1 = int(np.floor(h_in))
                    h2 = min(h1 + 1, height - 1)
                    w1 = int(np.floor(w_in))
                    w2 = min(w1 + 1, width - 1)
                    
                    h_weight = h_in - h1
                    w_weight = w_in - w1
                    
                    for c in range(channels):
                        v00 = x[b, h1, w1, c]
                        v01 = x[b, h1, w2, c]
                        v10 = x[b, h2, w1, c]
                        v11 = x[b, h2, w2, c]
                        
                        v0 = v00 * (1 - w_weight) + v01 * w_weight
                        v1 = v10 * (1 - w_weight) + v11 * w_weight
                        output[b, h_out, w_out, c] = v0 * (1 - h_weight) + v1 * h_weight
        
        return output


if __name__ == "__main__":
    print("=" * 70)
    print("Upsampling Implementation (Nearest & Bilinear)")
    print("=" * 70)
    
    # Example 1: Nearest neighbor upsampling
    print("\n--- Example 1: Nearest Neighbor Upsampling ---")
    x1 = np.array([
        [[[1.0], [2.0]],
         [[3.0], [4.0]]]
    ], dtype=np.float32)  # shape: (1, 2, 2, 1)
    
    upsample_nearest = Upsample(scale_factor=2, mode="nearest")
    y1 = upsample_nearest.forward(x1)
    
    print(f"Input shape: {x1.shape}")
    print(f"Input (2x2):\n{x1[0, :, :, 0]}")
    print(f"Output shape: {y1.shape}")
    print(f"Output (4x4) with 2x nearest neighbor:\n{y1[0, :, :, 0]}")
    
    # Example 2: Bilinear upsampling
    print("\n--- Example 2: Bilinear Upsampling ---")
    upsample_bilinear = Upsample(scale_factor=2, mode="bilinear")
    y2 = upsample_bilinear.forward(x1)
    
    print(f"Input (2x2):\n{x1[0, :, :, 0]}")
    print(f"Output (4x4) with 2x bilinear:\n{y2[0, :, :, 0]}")
    
    # Example 3: Multiple channels (RGB image)
    print("\n--- Example 3: Multi-Channel (RGB) Input ---")
    x3 = np.random.randint(0, 256, size=(1, 4, 4, 3)).astype(np.float32)
    
    upsample3 = Upsample(scale_factor=2, mode="nearest")
    y3 = upsample3.forward(x3)
    
    print(f"Input shape (batch, H, W, channels): {x3.shape}")
    print(f"Output shape after 2x upsampling: {y3.shape}")
    
    # Example 4: Batch processing
    print("\n--- Example 4: Batch Processing ---")
    x4 = np.random.randn(4, 8, 8, 3)
    
    upsample4 = Upsample(scale_factor=2, mode="nearest")
    y4 = upsample4.forward(x4)
    
    print(f"Batch input shape: {x4.shape}")
    print(f"Batch output shape (2x upsampling): {y4.shape}")
    
    # Example 5: Different scale factors
    print("\n--- Example 5: Different Scale Factors ---")
    x5 = np.random.randn(1, 8, 8, 1)
    
    scales = [2, 3, 4]
    for scale in scales:
        upsample5 = Upsample(scale_factor=scale, mode="nearest")
        y5 = upsample5.forward(x5)
        print(f"Scale {scale}x: input {x5.shape} -> output {y5.shape}")
    
    # Example 6: Nearest vs Bilinear comparison
    print("\n--- Example 6: Nearest vs Bilinear Comparison ---")
    # Create a gradient image
    x6 = np.zeros((1, 4, 4, 1))
    for i in range(4):
        for j in range(4):
            x6[0, i, j, 0] = i * 4 + j
    
    upsample_nn = Upsample(scale_factor=2, mode="nearest")
    upsample_bl = Upsample(scale_factor=2, mode="bilinear")
    
    y6_nn = upsample_nn.forward(x6)
    y6_bl = upsample_bl.forward(x6)
    
    print(f"Input (gradient image) (4x4):\n{x6[0, :, :, 0]}")
    print(f"\nNearest neighbor (8x8) - blocky:")
    print(y6_nn[0, :, :, 0])
    print(f"\nBilinear (8x8) - smoother:")
    print(y6_bl[0, :, :, 0])
    
    # Example 7: Using UpSample2d with size
    print("\n--- Example 7: UpSample2d with Target Size ---")
    x7 = np.random.randn(1, 4, 4, 3)
    
    upsample_size = UpSample2d(size=(16, 16), mode="nearest")
    y7 = upsample_size.forward(x7)
    
    print(f"Input shape: {x7.shape}")
    print(f"Target size: (16, 16)")
    print(f"Output shape: {y7.shape}")
    
    # Example 8: Non-uniform upsampling
    print("\n--- Example 8: Non-Uniform Upsampling (Different H and W) ---")
    x8 = np.random.randn(2, 4, 8, 1)
    
    upsample8 = UpSample2d(size=(12, 24), mode="bilinear")
    y8 = upsample8.forward(x8)
    
    print(f"Input shape (batch, H, W, C): {x8.shape}")
    print(f"Output shape (upsampled to 12x24): {y8.shape}")
    
    # Example 9: Segmentation use case
    print("\n--- Example 9: Segmentation Decoder Pattern ---")
    print("Typical segmentation network decoder:")
    print("  1. Conv + Activation")
    print("  2. Upsample (2x)")
    print("  3. Concatenate with skip connection")
    print("  4. Conv + Activation")
    print("  5. Repeat until original resolution")
    
    # Simulate decoder
    features = np.random.randn(2, 16, 16, 64)  # encoder features
    upsample_seg = Upsample(scale_factor=2, mode="bilinear")
    
    upsampled = upsample_seg.forward(features)
    print(f"Encoder features: {features.shape}")
    print(f"After upsample: {upsampled.shape}")
    
    # Example 10: Super-resolution demonstration
    print("\n--- Example 10: Super-Resolution Demonstration ---")
    # Simulated low-res image
    lr_image = np.random.randn(1, 16, 16, 3)
    
    upsample_sr = Upsample(scale_factor=4, mode="bilinear")
    sr_image = upsample_sr.forward(lr_image)
    
    print(f"Low-resolution image: {lr_image.shape}")
    print(f"Upsampled 4x: {sr_image.shape}")
    print(f"Scale factor: 4x")
    print(f"(Note: In real SR, these upsampled images would be refined by a CNN)")
