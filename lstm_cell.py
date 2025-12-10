import numpy as np


class LSTMCell:
    """
    LSTM Cell (Long Short-Term Memory).
    
    Performs one time step of LSTM computation:
    i_t = sigmoid(W_ii @ x_t + W_hi @ h_{t-1} + b_i)  # Input gate
    f_t = sigmoid(W_if @ x_t + W_hf @ h_{t-1} + b_f)  # Forget gate
    g_t = tanh(W_ig @ x_t + W_hg @ h_{t-1} + b_g)     # Cell gate (candidate)
    o_t = sigmoid(W_io @ x_t + W_ho @ h_{t-1} + b_o)  # Output gate
    c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t                    # Cell state
    h_t = o_t ⊙ tanh(c_t)                              # Hidden state
    
    Where ⊙ denotes element-wise multiplication.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize LSTMCell.
        
        :param input_size: Dimension of input at each time step
        :param hidden_size: Dimension of hidden state and cell state
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Initialize weights for input gate
        self.W_ii = np.random.randn(hidden_size, input_size) * 0.01
        self.W_hi = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b_i = np.zeros(hidden_size)
        
        # Initialize weights for forget gate
        self.W_if = np.random.randn(hidden_size, input_size) * 0.01
        self.W_hf = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b_f = np.zeros(hidden_size)
        
        # Initialize weights for cell gate (candidate)
        self.W_ig = np.random.randn(hidden_size, input_size) * 0.01
        self.W_hg = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b_g = np.zeros(hidden_size)
        
        # Initialize weights for output gate
        self.W_io = np.random.randn(hidden_size, input_size) * 0.01
        self.W_ho = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b_o = np.zeros(hidden_size)
        
        # Cache for backward pass
        self.cache = None
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def _sigmoid_derivative(self, sig: np.ndarray) -> np.ndarray:
        """Derivative of sigmoid given sigmoid output."""
        return sig * (1 - sig)
    
    def forward(self, x: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray) -> tuple:
        """
        Forward pass of LSTMCell for one time step.
        
        :param x: Input at current time step, shape (batch_size, input_size)
        :param h_prev: Hidden state from previous time step, shape (batch_size, hidden_size)
        :param c_prev: Cell state from previous time step, shape (batch_size, hidden_size)
        :return: (h_t, c_t) where both have shape (batch_size, hidden_size)
        """
        # Input gate
        i_t = self._sigmoid(x @ self.W_ii.T + h_prev @ self.W_hi.T + self.b_i)
        
        # Forget gate
        f_t = self._sigmoid(x @ self.W_if.T + h_prev @ self.W_hf.T + self.b_f)
        
        # Cell gate (candidate values)
        g_t = np.tanh(x @ self.W_ig.T + h_prev @ self.W_hg.T + self.b_g)
        
        # Output gate
        o_t = self._sigmoid(x @ self.W_io.T + h_prev @ self.W_ho.T + self.b_o)
        
        # Cell state
        c_t = f_t * c_prev + i_t * g_t
        
        # Hidden state
        h_t = o_t * np.tanh(c_t)
        
        # Cache for backward pass
        self.cache = (x, h_prev, c_prev, i_t, f_t, g_t, o_t, c_t, h_t)
        
        return h_t, c_t
    
    def backward(self, dh: np.ndarray, dc: np.ndarray) -> tuple:
        """
        Backward pass of LSTMCell for one time step.
        
        :param dh: Gradient of loss w.r.t. hidden state
        :param dc: Gradient of loss w.r.t. cell state
        :return: (dx, dh_prev, dc_prev, dW_ii, dW_hi, db_i, dW_if, dW_hf, db_f, dW_ig, dW_hg, db_g, dW_io, dW_ho, db_o)
        """
        x, h_prev, c_prev, i_t, f_t, g_t, o_t, c_t, h_t = self.cache
        batch_size = x.shape[0]
        
        # Gradient through output gate
        dc_from_h = dh * o_t * (1 - np.tanh(c_t) ** 2)
        dc += dc_from_h
        
        # Gradients w.r.t. gates
        di_t = dc * g_t * self._sigmoid_derivative(i_t)
        df_t = dc * c_prev * self._sigmoid_derivative(f_t)
        dg_t = dc * i_t * (1 - g_t ** 2)
        do_t = dh * np.tanh(c_t) * self._sigmoid_derivative(o_t)
        
        # Gradients w.r.t. weights and biases (input gate)
        dW_ii = (di_t.T @ x) / batch_size
        dW_hi = (di_t.T @ h_prev) / batch_size
        db_i = np.sum(di_t, axis=0) / batch_size
        
        # Gradients w.r.t. weights and biases (forget gate)
        dW_if = (df_t.T @ x) / batch_size
        dW_hf = (df_t.T @ h_prev) / batch_size
        db_f = np.sum(df_t, axis=0) / batch_size
        
        # Gradients w.r.t. weights and biases (cell gate)
        dW_ig = (dg_t.T @ x) / batch_size
        dW_hg = (dg_t.T @ h_prev) / batch_size
        db_g = np.sum(dg_t, axis=0) / batch_size
        
        # Gradients w.r.t. weights and biases (output gate)
        dW_io = (do_t.T @ x) / batch_size
        dW_ho = (do_t.T @ h_prev) / batch_size
        db_o = np.sum(do_t, axis=0) / batch_size
        
        # Gradients w.r.t. inputs
        dx = di_t @ self.W_ii + df_t @ self.W_if + dg_t @ self.W_ig + do_t @ self.W_io
        dh_prev = di_t @ self.W_hi + df_t @ self.W_hf + dg_t @ self.W_hg + do_t @ self.W_ho
        dc_prev = dc * f_t
        
        return dx, dh_prev, dc_prev, dW_ii, dW_hi, db_i, dW_if, dW_hf, db_f, dW_ig, dW_hg, db_g, dW_io, dW_ho, db_o


class LSTM:
    """
    LSTM layer that processes a sequence.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize LSTM.
        
        :param input_size: Dimension of input at each time step
        :param hidden_size: Dimension of hidden state and cell state
        """
        self.cell = LSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size
    
    def forward(self, x: np.ndarray, h0: np.ndarray = None, c0: np.ndarray = None) -> tuple:
        """
        Forward pass through the entire sequence.
        
        :param x: Input sequence, shape (batch_size, sequence_length, input_size)
        :param h0: Initial hidden state, shape (batch_size, hidden_size). If None, initialized to zeros.
        :param c0: Initial cell state, shape (batch_size, hidden_size). If None, initialized to zeros.
        :return: (outputs, (final_hidden, final_cell))
                 outputs: shape (batch_size, sequence_length, hidden_size)
                 final_hidden: shape (batch_size, hidden_size)
                 final_cell: shape (batch_size, hidden_size)
        """
        batch_size, seq_length, input_size = x.shape
        
        # Initialize hidden and cell states
        if h0 is None:
            h = np.zeros((batch_size, self.hidden_size))
        else:
            h = h0.copy()
        
        if c0 is None:
            c = np.zeros((batch_size, self.hidden_size))
        else:
            c = c0.copy()
        
        # Store outputs
        outputs = np.zeros((batch_size, seq_length, self.hidden_size))
        
        # Process sequence
        for t in range(seq_length):
            h, c = self.cell.forward(x[:, t, :], h, c)
            outputs[:, t, :] = h
        
        return outputs, (h, c)


if __name__ == "__main__":
    print("=" * 70)
    print("LSTMCell and LSTM Implementation")
    print("=" * 70)
    
    # Example 1: Single time step forward pass
    print("\n--- Example 1: LSTMCell - Single Time Step ---")
    lstm_cell = LSTMCell(input_size=4, hidden_size=6)
    
    x_t = np.random.randn(2, 4)  # (batch_size=2, input_size=4)
    h_prev = np.random.randn(2, 6)  # (batch_size=2, hidden_size=6)
    c_prev = np.random.randn(2, 6)  # (batch_size=2, hidden_size=6)
    
    h_t, c_t = lstm_cell.forward(x_t, h_prev, c_prev)
    
    print(f"Input shape: {x_t.shape}")
    print(f"Previous hidden state shape: {h_prev.shape}")
    print(f"Previous cell state shape: {c_prev.shape}")
    print(f"Current hidden state shape: {h_t.shape}")
    print(f"Current cell state shape: {c_t.shape}")
    print(f"Hidden state range: [{h_t.min():.3f}, {h_t.max():.3f}] (bounded by tanh)")
    
    # Example 2: LSTM processes a sequence
    print("\n--- Example 2: LSTM - Sequence Processing ---")
    lstm = LSTM(input_size=5, hidden_size=8)
    
    x_seq = np.random.randn(3, 10, 5)  # (batch_size=3, sequence_length=10, input_size=5)
    
    outputs, (final_h, final_c) = lstm.forward(x_seq)
    
    print(f"Input sequence shape: {x_seq.shape}")
    print(f"Output sequence shape: {outputs.shape}")
    print(f"Final hidden state shape: {final_h.shape}")
    print(f"Final cell state shape: {final_c.shape}")
    print(f"Output at last time step equals final hidden: {np.allclose(outputs[:, -1, :], final_h)}")
    
    # Example 3: Cell state and hidden state dynamics
    print("\n--- Example 3: Cell State vs Hidden State ---")
    lstm_dynamics = LSTM(input_size=1, hidden_size=3)
    
    x_const = np.ones((1, 15, 1)) * 0.3
    outputs_dyn, (final_h_dyn, final_c_dyn) = lstm_dynamics.forward(x_const)
    
    print(f"Constant input sequence: {x_const[0, :, 0]}")
    print(f"Hidden states over time (sample):")
    print(f"  {outputs_dyn[0, :, 0]}")
    print(f"Final hidden state: {final_h_dyn[0, :]}")
    print(f"Final cell state: {final_c_dyn[0, :]}")
    print("Cell state can have larger magnitude than hidden state")
    
    # Example 4: LSTM with custom initial states
    print("\n--- Example 4: LSTM with Initial Hidden and Cell States ---")
    lstm_init = LSTM(input_size=4, hidden_size=5)
    
    x_seq2 = np.random.randn(2, 8, 4)
    h0 = np.ones((2, 5)) * 0.2
    c0 = np.ones((2, 5)) * 0.1
    
    outputs2, (final_h2, final_c2) = lstm_init.forward(x_seq2, h0, c0)
    
    print(f"Input shape: {x_seq2.shape}")
    print(f"Initial hidden state: {h0[0, :]}")
    print(f"Initial cell state: {c0[0, :]}")
    print(f"Output shape: {outputs2.shape}")
    
    # Example 5: LSTM gates behavior
    print("\n--- Example 5: Understanding LSTM Gates ---")
    lstm_gates = LSTMCell(input_size=2, hidden_size=3)
    
    # Create simple inputs to understand gate behavior
    x_gate = np.array([[0.5, 0.3]])
    h_gate = np.zeros((1, 3))
    c_gate = np.zeros((1, 3))
    
    h_out, c_out = lstm_gates.forward(x_gate, h_gate, c_gate)
    
    print("When initialized to zero:")
    print(f"  Hidden state: {h_out[0]}")
    print(f"  Cell state: {c_out[0]}")
    print("LSTM gates control the flow of information")
    
    # Example 6: Long sequence processing
    print("\n--- Example 6: Processing Long Sequences ---")
    lstm_long = LSTM(input_size=10, hidden_size=16)
    
    seq_lengths = [5, 20, 50, 100]
    for seq_len in seq_lengths:
        x_long = np.random.randn(2, seq_len, 10)
        outputs_long, _ = lstm_long.forward(x_long)
        print(f"Sequence length {seq_len:3d}: input {x_long.shape} -> output {outputs_long.shape}")
    
    # Example 7: Batch processing with different sizes
    print("\n--- Example 7: Batch Processing ---")
    lstm_batch = LSTM(input_size=7, hidden_size=12)
    
    batch_sizes = [1, 4, 8, 16]
    for bs in batch_sizes:
        x_batch = np.random.randn(bs, 15, 7)
        outputs_batch, (final_h_batch, final_c_batch) = lstm_batch.forward(x_batch)
        print(f"Batch size {bs:2d}: input {x_batch.shape} -> output {outputs_batch.shape}")
    
    # Example 8: Comparing LSTM to SimpleRNN memory
    print("\n--- Example 8: LSTM Memory Capacity Demo ---")
    lstm_mem = LSTM(input_size=1, hidden_size=1)
    
    # Create input with pattern
    x_pattern = np.array([[[0.5]] * 5 + [[0.0]] * 5 + [[0.3]] * 5])  # Pattern: signal, quiet, signal
    outputs_pattern, (h_final, c_final) = lstm_mem.forward(x_pattern)
    
    print(f"Input pattern: first 5 steps = 0.5, next 5 = 0.0, last 5 = 0.3")
    print(f"Hidden states: {outputs_pattern[0, :, 0]}")
    print(f"Final hidden: {h_final[0, 0]:.4f}, Final cell: {c_final[0, 0]:.4f}")
    print("Cell state can preserve information over longer periods")
    
    # Example 9: Backward pass
    print("\n--- Example 9: LSTM Backward Pass ---")
    lstm_backward = LSTMCell(input_size=3, hidden_size=4)
    
    x_back = np.random.randn(2, 3)
    h_prev_back = np.random.randn(2, 4)
    c_prev_back = np.random.randn(2, 4)
    
    h_out_back, c_out_back = lstm_backward.forward(x_back, h_prev_back, c_prev_back)
    
    dh = np.random.randn(2, 4)
    dc = np.random.randn(2, 4)
    
    gradients = lstm_backward.backward(dh, dc)
    
    print(f"Forward pass - hidden shape: {h_out_back.shape}, cell shape: {c_out_back.shape}")
    print(f"Number of gradient outputs: {len(gradients)}")
    print(f"Gradient w.r.t. input shape: {gradients[0].shape}")
    print(f"Gradient w.r.t. hidden shape: {gradients[1].shape}")
    print(f"Gradient w.r.t. cell shape: {gradients[2].shape}")
