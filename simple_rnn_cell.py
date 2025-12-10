import numpy as np


class SimpleRNNCell:
    """
    Simple RNN Cell (Vanilla RNN).
    
    Performs one time step of RNN computation:
    h_t = tanh(W_ih @ x_t + W_hh @ h_{t-1} + b)
    
    Where:
    - x_t: input at time t
    - h_{t-1}: hidden state from previous time step
    - h_t: hidden state at current time step
    - W_ih: weight matrix for input to hidden
    - W_hh: weight matrix for hidden to hidden (recurrent)
    - b: bias
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize SimpleRNNCell.
        
        :param input_size: Dimension of input at each time step
        :param hidden_size: Dimension of hidden state
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Initialize weights with small random values
        self.W_ih = np.random.randn(hidden_size, input_size) * 0.01  # (hidden_size, input_size)
        self.W_hh = np.random.randn(hidden_size, hidden_size) * 0.01  # (hidden_size, hidden_size)
        self.b = np.zeros(hidden_size)  # (hidden_size,)
        
        # Cache for backward pass
        self.cache = None
    
    def forward(self, x: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        """
        Forward pass of SimpleRNNCell for one time step.
        
        :param x: Input at current time step, shape (batch_size, input_size)
        :param h_prev: Hidden state from previous time step, shape (batch_size, hidden_size)
        :return: Hidden state at current time step, shape (batch_size, hidden_size)
        """
        # Compute pre-activation
        h = np.tanh(x @ self.W_ih.T + h_prev @ self.W_hh.T + self.b)
        
        # Cache for backward pass
        self.cache = (x, h_prev, h)
        
        return h
    
    def backward(self, dh: np.ndarray) -> tuple:
        """
        Backward pass of SimpleRNNCell for one time step.
        
        :param dh: Gradient of loss w.r.t. hidden state
        :return: (dx, dh_prev, dW_ih, dW_hh, db)
        """
        x, h_prev, h = self.cache
        batch_size = x.shape[0]
        
        # Gradient through tanh: tanh'(z) = 1 - tanh(z)^2 = 1 - h^2
        dz = dh * (1 - h ** 2)
        
        # Gradients w.r.t. weights and bias
        dW_ih = (dz.T @ x) / batch_size
        dW_hh = (dz.T @ h_prev) / batch_size
        db = np.sum(dz, axis=0) / batch_size
        
        # Gradients w.r.t. inputs
        dx = dz @ self.W_ih
        dh_prev = dz @ self.W_hh
        
        return dx, dh_prev, dW_ih, dW_hh, db
    
    def set_parameters(self, W_ih: np.ndarray, W_hh: np.ndarray, b: np.ndarray):
        """Set weight and bias parameters."""
        self.W_ih = W_ih.copy()
        self.W_hh = W_hh.copy()
        self.b = b.copy()


class SimpleRNN:
    """
    Simple RNN layer that processes a sequence.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize SimpleRNN.
        
        :param input_size: Dimension of input at each time step
        :param hidden_size: Dimension of hidden state
        """
        self.cell = SimpleRNNCell(input_size, hidden_size)
        self.hidden_size = hidden_size
    
    def forward(self, x: np.ndarray, h0: np.ndarray = None) -> tuple:
        """
        Forward pass through the entire sequence.
        
        :param x: Input sequence, shape (batch_size, sequence_length, input_size)
        :param h0: Initial hidden state, shape (batch_size, hidden_size). If None, initialized to zeros.
        :return: (outputs, hidden_state)
                 outputs: shape (batch_size, sequence_length, hidden_size)
                 hidden_state: shape (batch_size, hidden_size)
        """
        batch_size, seq_length, input_size = x.shape
        
        # Initialize hidden state
        if h0 is None:
            h = np.zeros((batch_size, self.hidden_size))
        else:
            h = h0.copy()
        
        # Store outputs and hidden states for backward pass
        outputs = np.zeros((batch_size, seq_length, self.hidden_size))
        
        # Process sequence
        for t in range(seq_length):
            h = self.cell.forward(x[:, t, :], h)
            outputs[:, t, :] = h
        
        return outputs, h


if __name__ == "__main__":
    print("=" * 70)
    print("SimpleRNNCell and SimpleRNN Implementation")
    print("=" * 70)
    
    # Example 1: Single time step forward pass
    print("\n--- Example 1: SimpleRNNCell - Single Time Step ---")
    rnn_cell = SimpleRNNCell(input_size=3, hidden_size=4)
    
    x_t = np.random.randn(2, 3)  # (batch_size=2, input_size=3)
    h_prev = np.random.randn(2, 4)  # (batch_size=2, hidden_size=4)
    
    h_t = rnn_cell.forward(x_t, h_prev)
    
    print(f"Input shape: {x_t.shape}")
    print(f"Previous hidden state shape: {h_prev.shape}")
    print(f"Current hidden state shape: {h_t.shape}")
    print(f"Hidden state values (bounded by tanh): min={h_t.min():.3f}, max={h_t.max():.3f}")
    
    # Example 2: Backward pass through single time step
    print("\n--- Example 2: SimpleRNNCell - Backward Pass ---")
    dh = np.random.randn(2, 4)  # Gradient w.r.t. hidden state
    
    dx, dh_prev, dW_ih, dW_hh, db = rnn_cell.backward(dh)
    
    print(f"Gradient w.r.t. input shape: {dx.shape}")
    print(f"Gradient w.r.t. previous hidden state shape: {dh_prev.shape}")
    print(f"Gradient w.r.t. W_ih shape: {dW_ih.shape}")
    print(f"Gradient w.r.t. W_hh shape: {dW_hh.shape}")
    print(f"Gradient w.r.t. bias shape: {db.shape}")
    
    # Example 3: Processing a sequence
    print("\n--- Example 3: SimpleRNN - Sequence Processing ---")
    rnn = SimpleRNN(input_size=5, hidden_size=8)
    
    # Create a sequence: (batch_size=3, sequence_length=10, input_size=5)
    x_seq = np.random.randn(3, 10, 5)
    
    outputs, final_hidden = rnn.forward(x_seq)
    
    print(f"Input sequence shape: {x_seq.shape}")
    print(f"Output sequence shape: {outputs.shape}")
    print(f"Final hidden state shape: {final_hidden.shape}")
    print(f"Output is same as final hidden state: {np.allclose(outputs[:, -1, :], final_hidden)}")
    
    # Example 4: Using initial hidden state
    print("\n--- Example 4: SimpleRNN with Initial Hidden State ---")
    rnn_with_init = SimpleRNN(input_size=4, hidden_size=6)
    
    x_seq2 = np.random.randn(2, 8, 4)
    h0 = np.ones((2, 6)) * 0.5  # Custom initial hidden state
    
    outputs2, final_h2 = rnn_with_init.forward(x_seq2, h0)
    
    print(f"Input sequence shape: {x_seq2.shape}")
    print(f"Initial hidden state shape: {h0.shape}")
    print(f"Output shape: {outputs2.shape}")
    print(f"All hidden states are in range [-1, 1] due to tanh: {np.all(np.abs(outputs2) <= 1.0)}")
    
    # Example 5: Sequence encoding (encoder pattern)
    print("\n--- Example 5: Sequence Encoding Pattern ---")
    rnn_encoder = SimpleRNN(input_size=10, hidden_size=16)
    
    # Variable-length sequences
    seq_length = 12
    x_encoder = np.random.randn(4, seq_length, 10)
    
    outputs_enc, final_encoding = rnn_encoder.forward(x_encoder)
    
    print(f"Input sequence shape: {x_encoder.shape}")
    print(f"Encoded representation (final hidden state) shape: {final_encoding.shape}")
    print("This is useful for tasks like sentiment analysis, sequence classification, etc.")
    
    # Example 6: Teacher forcing simulation
    print("\n--- Example 6: Sequence Processing with Attention to Time Steps ---")
    rnn_time = SimpleRNN(input_size=3, hidden_size=4)
    
    x_time = np.random.randn(1, 5, 3)  # Single sample, 5 time steps
    outputs_time, _ = rnn_time.forward(x_time)
    
    print(f"Input sequence shape: {x_time.shape}")
    print("Hidden states at each time step:")
    for t in range(outputs_time.shape[1]):
        print(f"  t={t}: {outputs_time[0, t, :]}")
    
    # Example 7: Vanishing gradient effect visualization
    print("\n--- Example 7: Hidden State Dynamics Over Time ---")
    rnn_dynamics = SimpleRNN(input_size=1, hidden_size=1)
    
    # Use constant input to see dynamics
    x_const = np.ones((1, 20, 1)) * 0.5
    outputs_dynamics, _ = rnn_dynamics.forward(x_const)
    
    hidden_trajectory = outputs_dynamics[0, :, 0]
    
    print(f"Hidden state trajectory with constant input:")
    print(f"Initial hidden: {hidden_trajectory[0]:.4f}")
    print(f"Hidden states over time: {hidden_trajectory}")
    print(f"Final hidden: {hidden_trajectory[-1]:.4f}")
    
    # Example 8: Batch processing
    print("\n--- Example 8: Batch Processing ---")
    rnn_batch = SimpleRNN(input_size=7, hidden_size=12)
    
    batch_sizes = [1, 4, 16]
    for bs in batch_sizes:
        x_batch = np.random.randn(bs, 15, 7)
        outputs_batch, final_batch = rnn_batch.forward(x_batch)
        print(f"Batch size {bs:2d}: input {x_batch.shape} -> output {outputs_batch.shape} -> final {final_batch.shape}")
