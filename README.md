# Deep Learning Mathematics Repository

A hands-on implementation of fundamental deep learning concepts from scratch using NumPy.

## Purpose

This repository provides detailed mathematical implementations of core neural network and deep learning primitives. Each module focuses on understanding *how* these components work at a mathematical level, rather than using high-level frameworks.

**Goal**: Build intuition for the mathematical foundations underlying modern deep learning.

## Repository Structure

### Core Layers
- **`dense_layer.py`** - Fully connected layer (matrix multiplication + bias)
- **`conv2d_basic.py`** - 2D convolution without stride/padding
- **`conv2d_advanced.py`** - 2D convolution with stride and padding support
- **`embedding_layer.py`** - Token-to-vector lookup table

### Activation Functions
- **`activation_functions.py`** - ReLU, LeakyReLU, Tanh, Softmax and their derivatives

### Normalization
- **`batch_norm.py`** - Batch normalization (training and inference modes)
- **`layer_norm.py`** - Layer normalization (independent per sample)

### Regularization
- **`dropout.py`** - Stochastic regularization with inverted dropout

### Recurrent Architectures
- **`simple_rnn_cell.py`** - SimpleRNNCell and sequential RNN
- **`lstm_cell.py`** - LSTM with input, forget, cell, and output gates

### Transformer Components
- **`multi_head_attention.py`** - Scaled dot-product multi-head attention (forward pass)
- **`positional_encoding.py`** - Sinusoidal positional encoding

### Vision Operations
- **`upsample.py`** - Nearest neighbor and bilinear interpolation
- **`tensor_ops.py`** - Flatten, reshape, permute operations

## How to Use

Each file is standalone and executable:

```bash
uv run dropout.py
uv run multi_head_attention.py
uv run lstm_cell.py
# ... etc
```

Each module includes:
- **Class implementations** with forward and backward passes (where applicable)
- **Mathematical explanations** in docstrings
- **10+ examples** demonstrating behavior and practical patterns

## Key Insights

- **Activations**: Understand why non-linearity matters and how different activation functions shape gradients
- **Normalization**: See the difference between normalizing across batches (BatchNorm) vs features (LayerNorm)
- **Attention**: Multi-head attention demystifies Transformers by showing it's just weighted aggregation
- **Positional Encoding**: Learn why Transformers need position information despite attention being permutation-invariant
- **Convolution**: Understand how kernels slide across spatial dimensions
- **Recurrence**: See how LSTM gates control information flow over time

## Requirements

```
numpy==2.2
```

Install with:
```bash
pip install -r requirements.txt
```

## Learning Path

Suggested order for understanding:
1. `dense_layer.py` - Foundation
2. `activation_functions.py` - Non-linearity
3. `batch_norm.py` / `layer_norm.py` - Normalization tricks
4. `conv2d_basic.py` - Spatial patterns
5. `simple_rnn_cell.py` - Temporal patterns
6. `multi_head_attention.py` - Self-attention
7. `positional_encoding.py` - Position info in Transformers

## Mathematical Rigor

Each implementation prioritizes clarity over performance:
- Forward passes are explicit (no hidden abstractions)
- Backward passes show gradient flow
- Shape transformations are visible
- Numerical stability techniques (epsilon, clipping) are explained

## Note

These implementations use NumPy for educational clarity. Production systems use optimized frameworks (PyTorch, TensorFlow) for performance and automatic differentiation.
