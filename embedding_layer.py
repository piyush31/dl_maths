import numpy as np


class Embedding:
    """
    Embedding Layer - Lookup Table for Token Representations.
    
    Maps discrete tokens (integers) to continuous dense vectors.
    Commonly used for:
    - Word embeddings in NLP
    - Token embeddings in Transformers
    - Positional indices
    
    The embedding matrix is typically learned during training.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int):
        """
        Initialize Embedding layer.
        
        :param vocab_size: Number of unique tokens (vocabulary size)
        :param embedding_dim: Dimension of each embedding vector
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # Initialize embedding matrix (vocab_size, embedding_dim)
        # Using small random values
        self.weight = np.random.randn(vocab_size, embedding_dim) * 0.01
        
        # Cache for backward pass
        self.cache = None
    
    def forward(self, indices: np.ndarray) -> np.ndarray:
        """
        Forward pass of Embedding layer.
        
        :param indices: Integer indices of shape (...,) containing values in [0, vocab_size)
        :return: Embedded output of shape (..., embedding_dim)
        """
        original_shape = indices.shape
        
        # Flatten indices
        indices_flat = indices.flatten()
        
        # Look up embeddings
        embeddings = self.weight[indices_flat]  # (num_indices, embedding_dim)
        
        # Reshape to original shape with embedding dimension appended
        output_shape = original_shape + (self.embedding_dim,)
        output = embeddings.reshape(output_shape)
        
        # Cache for backward pass
        self.cache = (indices, original_shape)
        
        return output
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass of Embedding layer.
        
        Accumulates gradients for each embedding that was used.
        
        :param grad_output: Gradient of loss w.r.t. output, shape (..., embedding_dim)
        :return: Gradient w.r.t. weight matrix
        """
        indices, original_shape = self.cache
        
        # Flatten gradient and indices
        grad_output_flat = grad_output.reshape(-1, self.embedding_dim)
        indices_flat = indices.flatten()
        
        # Initialize gradient w.r.t. weight
        grad_weight = np.zeros_like(self.weight)
        
        # Accumulate gradients
        np.add.at(grad_weight, indices_flat, grad_output_flat)
        
        return grad_weight
    
    def set_weight(self, weight: np.ndarray):
        """Set the embedding weight matrix."""
        assert weight.shape == self.weight.shape
        self.weight = weight.copy()


if __name__ == "__main__":
    print("=" * 70)
    print("Embedding Layer Implementation")
    print("=" * 70)
    
    # Example 1: Basic embedding lookup
    print("\n--- Example 1: Basic Embedding Lookup ---")
    embed1 = Embedding(vocab_size=10, embedding_dim=4)
    
    # Single token
    indices1 = np.array([0])
    output1 = embed1.forward(indices1)
    
    print(f"Vocabulary size: {embed1.vocab_size}")
    print(f"Embedding dimension: {embed1.embedding_dim}")
    print(f"Embedding weight shape: {embed1.weight.shape}")
    print(f"\nInput indices: {indices1}")
    print(f"Output shape: {output1.shape}")
    print(f"Embedding for token 0: {output1[0]}")
    
    # Example 2: Batch of tokens
    print("\n--- Example 2: Batch of Tokens ---")
    embed2 = Embedding(vocab_size=100, embedding_dim=8)
    
    # Batch of sequences: (batch_size=4, seq_length=10)
    indices2 = np.array([
        [5, 12, 3, 8, 15, 20, 1, 9, 6, 11],
        [2, 7, 14, 4, 18, 9, 13, 22, 5, 10],
        [10, 15, 3, 25, 8, 12, 19, 4, 7, 6],
        [1, 9, 16, 5, 20, 14, 11, 8, 22, 3]
    ])
    
    print(f"Input shape (batch_size, seq_length): {indices2.shape}")
    output2 = embed2.forward(indices2)
    print(f"Output shape (batch_size, seq_length, embedding_dim): {output2.shape}")
    
    # Verify same token gets same embedding
    token_3_locations = np.where(indices2 == 3)
    print(f"Token 3 appears at: {list(zip(token_3_locations[0], token_3_locations[1]))}")
    print(f"All embeddings of token 3 are identical: {np.allclose(output2[token_3_locations[0], token_3_locations[1]], output2[0, 2])}")
    
    # Example 3: 3D input (batch with variable length consideration)
    print("\n--- Example 3: 3D Input ---")
    embed3 = Embedding(vocab_size=50, embedding_dim=6)
    
    # 3D indices: (batch=2, height=3, width=4)
    indices3 = np.array([
        [[1, 2, 3, 4],
         [5, 6, 7, 8],
         [9, 10, 11, 12]],
        [[13, 14, 15, 16],
         [17, 18, 19, 20],
         [21, 22, 23, 24]]
    ])
    
    print(f"Input shape: {indices3.shape}")
    output3 = embed3.forward(indices3)
    print(f"Output shape: {output3.shape}")
    print(f"Expected: {indices3.shape + (embed3.embedding_dim,)}")
    
    # Example 4: Learning embeddings (weights)
    print("\n--- Example 4: Learning Embeddings ---")
    embed4 = Embedding(vocab_size=5, embedding_dim=3)
    print(f"Initial embedding weight:\n{embed4.weight}")
    
    # Tokens that appear in data
    indices4 = np.array([[0, 1, 2, 0, 1, 3, 4, 2]])
    output4 = embed4.forward(indices4)
    
    print(f"\nTokens in sequence: {indices4[0]}")
    print(f"Embeddings:\n{output4[0]}")
    
    # Example 5: Backward pass (gradient computation)
    print("\n--- Example 5: Backward Pass (Gradient Computation) ---")
    embed5 = Embedding(vocab_size=6, embedding_dim=4)
    
    indices5 = np.array([0, 1, 2, 1, 0])  # Note: tokens 0, 1 appear twice
    output5 = embed5.forward(indices5)
    
    # Simulate loss gradient
    grad_output = np.random.randn(*output5.shape)
    
    grad_weight = embed5.backward(grad_output)
    
    print(f"Input indices: {indices5}")
    print(f"Output shape: {output5.shape}")
    print(f"Gradient w.r.t. output shape: {grad_output.shape}")
    print(f"Gradient w.r.t. weight shape: {grad_weight.shape}")
    print(f"Gradient only non-zero for used tokens: {(grad_weight[3:] == 0).all()}")
    
    # Example 6: Embedding accumulation with repeated tokens
    print("\n--- Example 6: Gradient Accumulation for Repeated Tokens ---")
    embed6 = Embedding(vocab_size=4, embedding_dim=2)
    
    # Sequence with repeated tokens
    indices6 = np.array([0, 1, 0, 1, 0])
    output6 = embed6.forward(indices6)
    
    grad_output_unit = np.ones_like(output6)  # Simple unit gradients
    grad_weight6 = embed6.backward(grad_output_unit)
    
    print(f"Indices: {indices6}")
    print(f"Token 0 appears {np.sum(indices6 == 0)} times")
    print(f"Token 1 appears {np.sum(indices6 == 1)} times")
    print(f"Gradient accumulated for token 0: {np.linalg.norm(grad_weight6[0]):.3f}")
    print(f"Gradient accumulated for token 1: {np.linalg.norm(grad_weight6[1]):.3f}")
    print(f"Gradient for token 2: {np.linalg.norm(grad_weight6[2]):.3f} (not used)")
    
    # Example 7: NLP use case
    print("\n--- Example 7: NLP Use Case (Word Embeddings) ---")
    embed7 = Embedding(vocab_size=1000, embedding_dim=50)
    
    # Sentence represented as token IDs
    # E.g., "the cat sat on the mat" -> [1, 5, 12, 3, 1, 8]
    sentence = np.array([1, 5, 12, 3, 1, 8])  # shape: (6,)
    
    print(f"Sentence tokens: {sentence}")
    embeddings = embed7.forward(sentence)
    print(f"Embedded shape: {embeddings.shape}")
    print(f"Each token now has a {embed7.embedding_dim}-dimensional representation")
    print(f"Same token (1) gets same embedding everywhere: {np.allclose(embeddings[0], embeddings[4])}")
    
    # Example 8: Batch of sentences
    print("\n--- Example 8: Batch of Sentences ---")
    embed8 = Embedding(vocab_size=100, embedding_dim=16)
    
    # Batch of 32 sentences, each of length 20
    batch_sentences = np.random.randint(0, embed8.vocab_size, size=(32, 20))
    
    print(f"Batch sentences shape: {batch_sentences.shape}")
    batch_embeddings = embed8.forward(batch_sentences)
    print(f"Batch embeddings shape: {batch_embeddings.shape}")
    print(f"This can feed into Transformer or RNN models")
    
    # Example 9: Positional encoding use case
    print("\n--- Example 9: Positional Encoding Use Case ---")
    embed9 = Embedding(vocab_size=512, embedding_dim=64)  # Typical PE vocab
    
    # Positional indices 0 to 127 in a sequence
    positions = np.arange(128)
    
    print(f"Positional indices (0-127): shape {positions.shape}")
    pe_embeddings = embed9.forward(positions)
    print(f"Positional embeddings shape: {pe_embeddings.shape}")
    print(f"Can be added to token embeddings to add position information")
    
    # Example 10: Embedding similarity
    print("\n--- Example 10: Embedding Similarity ---")
    embed10 = Embedding(vocab_size=10, embedding_dim=5)
    
    # Get embeddings for multiple tokens
    tokens = np.array([2, 5, 2])
    embeddings = embed10.forward(tokens)
    
    # Compute cosine similarity
    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    
    sim_same = cosine_similarity(embeddings[0], embeddings[2])
    sim_diff = cosine_similarity(embeddings[0], embeddings[1])
    
    print(f"Similarity between token 2 and token 2: {sim_same:.3f} (same token)")
    print(f"Similarity between token 2 and token 5: {sim_diff:.3f} (different tokens)")
    print(f"Same tokens always have similarity 1.0 (identical embedding)")
