import numpy as np


class PositionalEncoding:
    """
    Sinusoidal Positional Encoding.
    
    Provides position information to Transformers since attention doesn't
    naturally encode sequential order.
    
    Uses sine and cosine functions at different frequencies:
    PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    
    This allows the model to easily learn relative positions.
    """
    
    def __init__(self, d_model: int, max_seq_length: int = 5000):
        """
        Initialize Positional Encoding.
        
        :param d_model: Model dimension (embedding dimension)
        :param max_seq_length: Maximum sequence length to precompute
        """
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        
        # Precompute positional encodings
        self.pe = self._compute_positional_encoding(max_seq_length, d_model)
    
    def _compute_positional_encoding(self, max_seq_length: int, d_model: int) -> np.ndarray:
        """
        Compute sinusoidal positional encodings.
        
        :param max_seq_length: Maximum sequence length
        :param d_model: Model dimension
        :return: Positional encoding matrix of shape (max_seq_length, d_model)
        """
        pe = np.zeros((max_seq_length, d_model))
        
        # Position indices: [0, 1, 2, ..., max_seq_length-1]
        position = np.arange(max_seq_length).reshape(-1, 1)  # (max_seq_length, 1)
        
        # Dimension indices for computing frequencies
        # i in formula: PE(pos, 2i) and PE(pos, 2i+1)
        dim_indices = np.arange(0, d_model, 2).reshape(1, -1)  # (1, d_model//2)
        
        # Compute angle rates: 1 / 10000^(2i / d_model)
        angle_rates = 1 / np.power(10000, (2 * dim_indices) / np.float32(d_model))
        
        # Compute angle ratios
        angle_rads = position * angle_rates  # (max_seq_length, d_model//2)
        
        # Apply sine to even indices
        pe[:, 0::2] = np.sin(angle_rads)
        
        # Apply cosine to odd indices
        pe[:, 1::2] = np.cos(angle_rads)
        
        return pe
    
    def forward(self, seq_length: int) -> np.ndarray:
        """
        Get positional encodings for given sequence length.
        
        :param seq_length: Sequence length needed
        :return: Positional encoding of shape (seq_length, d_model)
        """
        assert seq_length <= self.max_seq_length, \
            f"Sequence length {seq_length} exceeds max {self.max_seq_length}"
        
        return self.pe[:seq_length, :]
    
    def forward_batch(self, batch_size: int, seq_length: int) -> np.ndarray:
        """
        Get positional encodings for a batch.
        
        :param batch_size: Batch size
        :param seq_length: Sequence length
        :return: Positional encoding of shape (batch_size, seq_length, d_model)
        """
        pe = self.forward(seq_length)
        # Expand for batch
        return np.tile(pe[np.newaxis, :, :], (batch_size, 1, 1))
    
    @staticmethod
    def add_positional_encoding(embeddings: np.ndarray, pe: np.ndarray) -> np.ndarray:
        """
        Add positional encoding to embeddings.
        
        :param embeddings: Embedding tensor of shape (batch_size, seq_length, d_model)
        :param pe: Positional encoding of shape (seq_length, d_model)
        :return: Embeddings with positional encoding added
        """
        return embeddings + pe[np.newaxis, :, :]


if __name__ == "__main__":
    print("=" * 70)
    print("Sinusoidal Positional Encoding Implementation")
    print("=" * 70)
    
    # Example 1: Basic positional encoding
    print("\n--- Example 1: Basic Positional Encoding ---")
    pe1 = PositionalEncoding(d_model=8, max_seq_length=100)
    
    encoding1 = pe1.forward(seq_length=4)
    print(f"Model dimension: {pe1.d_model}")
    print(f"Sequence length: 4")
    print(f"Encoding shape: {encoding1.shape}")
    print(f"Positional encodings:\n{encoding1}")
    
    # Example 2: Properties of sinusoidal encoding
    print("\n--- Example 2: Properties of Sinusoidal Encoding ---")
    pe2 = PositionalEncoding(d_model=64, max_seq_length=1000)
    
    encoding2 = pe2.forward(seq_length=512)
    
    print(f"Encoding shape: {encoding2.shape}")
    print(f"Encoding range: [{encoding2.min():.4f}, {encoding2.max():.4f}]")
    print(f"Mean: {encoding2.mean():.6f}")
    print(f"Std: {encoding2.std():.6f}")
    print("Sinusoidal encodings are bounded in [-1, 1]")
    
    # Example 3: Different positions have different encodings
    print("\n--- Example 3: Position Uniqueness ---")
    pe3 = PositionalEncoding(d_model=16, max_seq_length=200)
    
    # Compare encodings at different positions
    pos0 = pe3.forward(seq_length=10)[0]  # Position 0
    pos5 = pe3.forward(seq_length=10)[5]  # Position 5
    pos9 = pe3.forward(seq_length=10)[9]  # Position 9
    
    sim_0_5 = np.dot(pos0, pos5) / (np.linalg.norm(pos0) * np.linalg.norm(pos5) + 1e-8)
    sim_5_9 = np.dot(pos5, pos9) / (np.linalg.norm(pos5) * np.linalg.norm(pos9) + 1e-8)
    sim_0_9 = np.dot(pos0, pos9) / (np.linalg.norm(pos0) * np.linalg.norm(pos9) + 1e-8)
    
    print(f"Similarity between pos 0 and pos 5: {sim_0_5:.4f}")
    print(f"Similarity between pos 5 and pos 9: {sim_5_9:.4f}")
    print(f"Similarity between pos 0 and pos 9: {sim_0_9:.4f}")
    print("Different positions have different encodings")
    
    # Example 4: Relative position encoding
    print("\n--- Example 4: Relative Position Information ---")
    pe4 = PositionalEncoding(d_model=32, max_seq_length=500)
    
    encoding = pe4.forward(seq_length=100)
    
    # Distances between positions
    distances = [1, 5, 10, 50, 99]
    print("Cosine similarity between encodings separated by distance d:")
    
    for d in distances:
        pos_diff_sim = np.dot(encoding[0], encoding[d]) / \
                       (np.linalg.norm(encoding[0]) * np.linalg.norm(encoding[d]) + 1e-8)
        print(f"  Distance {d:2d}: similarity = {pos_diff_sim:.4f}")
    
    # Example 5: Frequencies in positional encoding
    print("\n--- Example 5: Multiple Frequencies ---")
    pe5 = PositionalEncoding(d_model=8, max_seq_length=100)
    
    encoding5 = pe5.forward(seq_length=50)
    
    print("Different dimensions encode at different frequencies:")
    for d in range(0, 8, 2):
        freq = encoding5[:, d]
        # Count zero crossings as proxy for frequency
        zero_crossings = np.sum(np.abs(np.diff(np.sign(freq))))
        print(f"  Dimension {d}: {zero_crossings} zero crossings (high frequency)")
        print(f"  Dimension {d+1}: (cosine counterpart)")
    
    # Example 6: Batch usage
    print("\n--- Example 6: Batch Processing ---")
    pe6 = PositionalEncoding(d_model=64, max_seq_length=1000)
    
    batch_size = 4
    seq_length = 20
    
    pe_batch = pe6.forward_batch(batch_size, seq_length)
    print(f"Batch size: {batch_size}")
    print(f"Sequence length: {seq_length}")
    print(f"Positional encoding batch shape: {pe_batch.shape}")
    print("All samples in batch share the same positional encodings")
    
    # Example 7: Adding to embeddings
    print("\n--- Example 7: Adding to Token Embeddings ---")
    pe7 = PositionalEncoding(d_model=64, max_seq_length=512)
    
    # Simulated token embeddings
    batch_size = 2
    seq_length = 10
    token_embeddings = np.random.randn(batch_size, seq_length, 64) * 0.1
    
    pe_seq = pe7.forward(seq_length)
    embeddings_with_pe = PositionalEncoding.add_positional_encoding(token_embeddings, pe_seq)
    
    print(f"Token embeddings shape: {token_embeddings.shape}")
    print(f"Positional encodings shape: {pe_seq.shape}")
    print(f"Combined shape: {embeddings_with_pe.shape}")
    print(f"Token embedding range: [{token_embeddings.min():.4f}, {token_embeddings.max():.4f}]")
    print(f"Combined embedding range: [{embeddings_with_pe.min():.4f}, {embeddings_with_pe.max():.4f}]")
    
    # Example 8: Why positional encoding is needed
    print("\n--- Example 8: Why Positional Encoding is Needed ---")
    print("Transformer attention is permutation-invariant:")
    print("  - Without positional info, 'cat dog' and 'dog cat' give same result")
    print("  - Positional encoding adds sequence order information")
    print("  - Model learns to attend based on content AND position")
    
    pe8 = PositionalEncoding(d_model=32, max_seq_length=256)
    
    # Two sequences with same tokens in different order
    seq1_encoding = pe8.forward(seq_length=3)[0]  # "cat" at position 0
    seq2_encoding = pe8.forward(seq_length=3)[1]  # "cat" at position 1
    
    sim = np.dot(seq1_encoding, seq2_encoding) / \
          (np.linalg.norm(seq1_encoding) * np.linalg.norm(seq2_encoding) + 1e-8)
    
    print(f"Position 0 encoding and Position 1 encoding similarity: {sim:.4f}")
    print("Different positions produce different signals to the model")
    
    # Example 9: Wavelength interpretation
    print("\n--- Example 9: Wavelength Interpretation ---")
    print("Each dimension pair oscillates at different wavelengths:")
    print("  - Dimensions 0-1: short wavelength (high frequency)")
    print("  - Dimensions 2-3: longer wavelength")
    print("  - Dimensions 4-5: even longer")
    print("  - ...: longest wavelength")
    print("This creates a binary-like representation of position")
    
    # Example 10: Comparison with learnable embeddings
    print("\n--- Example 10: Sinusoidal vs Learnable Embeddings ---")
    print("Sinusoidal Positional Encoding:")
    print("  ✓ Fixed, deterministic")
    print("  ✓ Can generalize to unseen sequence lengths")
    print("  ✓ No parameters to learn")
    print("  ✓ Explicit relative position structure")
    print("\nLearnable Positional Embeddings:")
    print("  ✓ Adapted during training")
    print("  ✓ Limited to max sequence length during training")
    print("  ✓ Can learn arbitrary position patterns")
    print("  ✓ More flexible but less structured")
    
    # Show that sinusoidal can extrapolate
    pe10 = PositionalEncoding(d_model=64, max_seq_length=1000)
    
    print(f"\nSinusoidal encoding precomputed for up to {pe10.max_seq_length} positions")
    print("Can handle sequences up to that length without retraining")
