import numpy as np


class MultiHeadAttention:
    """
    Multi-Head Attention (Forward Pass Only).
    
    Performs scaled dot-product attention with multiple heads:
    
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
    
    Where:
    - Q, K, V are split into multiple heads
    - Each head attends independently
    - Results are concatenated
    
    This is the core mechanism of Transformers.
    """
    
    def __init__(self, d_model: int, num_heads: int):
        """
        Initialize Multi-Head Attention.
        
        :param d_model: Model dimension (total embedding dimension)
        :param num_heads: Number of attention heads
        """
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        # Weight matrices
        self.W_q = np.random.randn(d_model, d_model) * (1 / np.sqrt(d_model))
        self.W_k = np.random.randn(d_model, d_model) * (1 / np.sqrt(d_model))
        self.W_v = np.random.randn(d_model, d_model) * (1 / np.sqrt(d_model))
        self.W_o = np.random.randn(d_model, d_model) * (1 / np.sqrt(d_model))
    
    def _split_heads(self, x: np.ndarray, batch_size: int, seq_len: int) -> np.ndarray:
        """
        Split tensor into multiple heads.
        
        :param x: Tensor of shape (batch_size * num_heads, seq_len, d_k)
        :return: Reshaped tensor
        """
        # x shape: (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k)
        return x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
    
    def _combine_heads(self, x: np.ndarray, batch_size: int, seq_len: int) -> np.ndarray:
        """
        Combine multiple heads back.
        
        :param x: Tensor of shape (batch_size, seq_len, num_heads, d_k)
        :return: Reshaped tensor of shape (batch_size, seq_len, d_model)
        """
        return x.reshape(batch_size, seq_len, self.d_model)
    
    def forward(self, query: np.ndarray, key: np.ndarray, value: np.ndarray, 
                mask: np.ndarray = None) -> np.ndarray:
        """
        Forward pass of Multi-Head Attention.
        
        :param query: Query tensor of shape (batch_size, seq_len_q, d_model)
        :param key: Key tensor of shape (batch_size, seq_len_k, d_model)
        :param value: Value tensor of shape (batch_size, seq_len_v, d_model)
        :param mask: Optional mask of shape (batch_size, seq_len_q, seq_len_k)
        :return: Attention output of shape (batch_size, seq_len_q, d_model)
        """
        batch_size = query.shape[0]
        seq_len_q = query.shape[1]
        seq_len_k = key.shape[1]
        
        # Linear transformations
        Q = query @ self.W_q  # (batch_size, seq_len_q, d_model)
        K = key @ self.W_k    # (batch_size, seq_len_k, d_model)
        V = value @ self.W_v  # (batch_size, seq_len_v, d_model)
        
        # Reshape for multi-head attention
        Q = self._split_heads(Q, batch_size, seq_len_q)  # (batch_size, seq_len_q, num_heads, d_k)
        K = self._split_heads(K, batch_size, seq_len_k)  # (batch_size, seq_len_k, num_heads, d_k)
        V = self._split_heads(V, batch_size, seq_len_k)  # (batch_size, seq_len_v, num_heads, d_k)
        
        # Reshape for efficient batch matrix multiplication
        # (batch_size, num_heads, seq_len, d_k)
        Q = np.transpose(Q, (0, 2, 1, 3))
        K = np.transpose(K, (0, 2, 1, 3))
        V = np.transpose(V, (0, 2, 1, 3))
        
        # Reshape to (batch_size * num_heads, seq_len, d_k)
        Q = Q.reshape(batch_size * self.num_heads, seq_len_q, self.d_k)
        K = K.reshape(batch_size * self.num_heads, seq_len_k, self.d_k)
        V = V.reshape(batch_size * self.num_heads, seq_len_k, self.d_k)
        
        # Scaled dot-product attention
        # scores: (batch_size * num_heads, seq_len_q, seq_len_k)
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(self.d_k)
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask for all heads
            mask_expanded = np.tile(mask, (self.num_heads, 1, 1))
            scores = scores + mask_expanded  # Typically mask is -inf for positions to mask
        
        # Softmax
        scores_exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))  # Numerical stability
        attn_weights = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)
        
        # Apply attention to values
        # attn_output: (batch_size * num_heads, seq_len_q, d_k)
        attn_output = attn_weights @ V
        
        # Reshape back
        attn_output = attn_output.reshape(batch_size, self.num_heads, seq_len_q, self.d_k)
        attn_output = np.transpose(attn_output, (0, 2, 1, 3))
        attn_output = self._combine_heads(attn_output, batch_size, seq_len_q)
        
        # Final linear transformation
        output = attn_output @ self.W_o
        
        return output


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Head Attention (Forward Pass Only)")
    print("=" * 70)
    
    # Example 1: Basic self-attention
    print("\n--- Example 1: Basic Self-Attention ---")
    mha1 = MultiHeadAttention(d_model=64, num_heads=8)
    
    # Batch size 2, sequence length 10, embedding dimension 64
    x1 = np.random.randn(2, 10, 64)
    
    print(f"Model dimension: {mha1.d_model}")
    print(f"Number of heads: {mha1.num_heads}")
    print(f"Dimension per head: {mha1.d_k}")
    print(f"Input shape (batch, seq_len, d_model): {x1.shape}")
    
    # Self-attention: Q = K = V
    output1 = mha1.forward(x1, x1, x1)
    print(f"Output shape: {output1.shape}")
    
    # Example 2: Self-attention mechanism
    print("\n--- Example 2: Understanding Self-Attention ---")
    mha2 = MultiHeadAttention(d_model=32, num_heads=4)
    
    # Small sequence for easier understanding
    x2 = np.random.randn(1, 4, 32)  # batch=1, seq_len=4, d_model=32
    
    print(f"Input shape: {x2.shape}")
    print("In self-attention:")
    print("  - Each position attends to all positions in the sequence")
    print("  - Position learns to weight combinations of all positions")
    print("  - This allows information flow across the sequence")
    
    output2 = mha2.forward(x2, x2, x2)
    print(f"Output shape: {output2.shape}")
    print(f"Same shape as input (information aggregated per position)")
    
    # Example 3: Cross-attention (encoder-decoder)
    print("\n--- Example 3: Cross-Attention (Encoder-Decoder) ---")
    mha3 = MultiHeadAttention(d_model=48, num_heads=6)
    
    # Encoder output: (batch=2, encoder_seq_len=15, d_model=48)
    encoder_output = np.random.randn(2, 15, 48)
    # Decoder output: (batch=2, decoder_seq_len=10, d_model=48)
    decoder_output = np.random.randn(2, 10, 48)
    
    print(f"Encoder output shape: {encoder_output.shape}")
    print(f"Decoder output shape: {decoder_output.shape}")
    
    # Decoder attends to encoder outputs
    # Q from decoder, K and V from encoder
    cross_attn_output = mha3.forward(decoder_output, encoder_output, encoder_output)
    
    print(f"Cross-attention output shape: {cross_attn_output.shape}")
    print("Each decoder position attends to all encoder positions")
    
    # Example 4: Different dimensions for Q, K, V (rare but possible)
    print("\n--- Example 4: Masking (e.g., Causal Mask for Autoregressive) ---")
    mha4 = MultiHeadAttention(d_model=32, num_heads=4)
    
    seq_len = 5
    x4 = np.random.randn(1, seq_len, 32)
    
    # Causal mask: future positions cannot attend to past
    # Mask shape: (batch=1, seq_len_q=5, seq_len_k=5)
    causal_mask = np.zeros((1, seq_len, seq_len))
    for i in range(seq_len):
        causal_mask[0, i, i+1:] = -np.inf  # Mask future positions
    
    print(f"Input shape: {x4.shape}")
    print(f"Causal mask shape: {causal_mask.shape}")
    print("Causal mask prevents attending to future positions")
    
    output4 = mha4.forward(x4, x4, x4, mask=causal_mask)
    print(f"Output shape with causal masking: {output4.shape}")
    
    # Example 5: Attention heads analysis
    print("\n--- Example 5: Multi-Head Decomposition ---")
    mha5 = MultiHeadAttention(d_model=64, num_heads=8)
    
    print(f"Total dimension: {mha5.d_model}")
    print(f"Number of heads: {mha5.num_heads}")
    print(f"Each head operates on dimension: {mha5.d_k}")
    print(f"Total: {mha5.num_heads} × {mha5.d_k} = {mha5.num_heads * mha5.d_k}")
    
    x5 = np.random.randn(4, 20, 64)
    output5 = mha5.forward(x5, x5, x5)
    print(f"\nInput shape: {x5.shape}")
    print(f"Output shape: {output5.shape}")
    print("Each head can specialize in different attention patterns")
    
    # Example 6: Batch processing
    print("\n--- Example 6: Batch Processing ---")
    mha6 = MultiHeadAttention(d_model=128, num_heads=8)
    
    batch_sizes = [1, 8, 32, 64]
    for bs in batch_sizes:
        x6 = np.random.randn(bs, 20, 128)
        output6 = mha6.forward(x6, x6, x6)
        print(f"Batch size {bs:2d}: input {x6.shape} -> output {output6.shape}")
    
    # Example 7: Different sequence lengths for encoder-decoder
    print("\n--- Example 7: Variable Sequence Lengths (Encoder-Decoder) ---")
    mha7 = MultiHeadAttention(d_model=256, num_heads=16)
    
    # Encoder processes variable source length
    source_lens = [10, 20, 50]
    target_len = 15
    batch = 4
    
    for src_len in source_lens:
        enc_out = np.random.randn(batch, src_len, 256)
        dec_out = np.random.randn(batch, target_len, 256)
        
        cross_attn = mha7.forward(dec_out, enc_out, enc_out)
        print(f"Source len {src_len:2d}: encoder {enc_out.shape} -> cross-attn {cross_attn.shape}")
    
    # Example 8: Transformer block pattern
    print("\n--- Example 8: Typical Transformer Block Usage ---")
    print("Standard Transformer block:")
    print("  1. Self-Attention:")
    print("       output = MultiHeadAttention(x, x, x)")
    print("  2. Add & Norm:")
    print("       output = LayerNorm(x + output)")
    print("  3. Feed-Forward:")
    print("       output = FFN(output)")
    print("  4. Add & Norm:")
    print("       output = LayerNorm(output + FFN(output))")
    
    # Example 9: Attention in encoder vs decoder
    print("\n--- Example 9: Encoder vs Decoder Attention Patterns ---")
    print("Encoder: Self-Attention")
    print("  - Each position attends to all positions")
    print("  - Fully connected attention")
    print("\nDecoder: Causal Self-Attention + Cross-Attention")
    print("  - Self-Attention: masked to prevent attending to future")
    print("  - Cross-Attention: attends to encoder outputs")
    print("  - Allows parallel decoding with proper masking")
    
    # Example 10: Output properties
    print("\n--- Example 10: Attention Output Properties ---")
    mha10 = MultiHeadAttention(d_model=64, num_heads=8)
    
    x10 = np.random.randn(2, 10, 64) * 0.1  # Small values
    output10 = mha10.forward(x10, x10, x10)
    
    print(f"Input range: [{x10.min():.4f}, {x10.max():.4f}]")
    print(f"Input mean: {x10.mean():.4f}")
    print(f"Output range: [{output10.min():.4f}, {output10.max():.4f}]")
    print(f"Output mean: {output10.mean():.4f}")
    print("Output values depend on learned weights and input")
