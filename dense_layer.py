import numpy as np

def dense_layer(inputs: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    Implements a fully connected dense layer operation.
    
    :param inputs: Input tensor (Shape: batch_size x input_features) for 2D, 
    or (batch_size* seq_length x input_features) for 3D,
    or (batch_size x height x width x input_features) for 4D.

    :param weights: Weights matrix. (Shape: input_features x output_features)
        
    :param bias: Bias tensor. (Shape: output_features)
    
    :return: np.ndarray
    Same shape as inputs but with last dimension changed to output_features.

    
    """
    y = inputs @ weights + bias
    return y

# Example usage:
if __name__ == "__main__":
    # Example 1: Single sample (1D input)
    x = np.array([[1.0, 2.0, 3.0]])          # shape (1, 3)
    W = np.random.randn(3, 4)                # 3 input features → 4 output features
    b = np.random.randn(4)                   # bias for each output unit

    y = dense_layer(x, W, b)
    print(y.shape)  # (1, 4)

    # 2D example
    inputs_2d = np.random.rand(5, 10)  # batch_size=5, input_features=10
    weights_2d = np.random.rand(10, 8)  # input_features=10, output_features=8
    bias_2d = np.random.rand(8)         # output_features=8
    output_2d = dense_layer(inputs_2d, weights_2d, bias_2d)
    print("2D Output Shape:", output_2d.shape)  # Expected: (5, 8)

    # 3D example
    inputs_3d = np.random.rand(4, 6, 10)  # batch_size=4, seq_length=6, input_features=10
    weights_3d = np.random.rand(10, 12)   # input_features=10, output_features=12
    bias_3d = np.random.rand(12)           # output_features=12
    output_3d = dense_layer(inputs_3d.reshape(-1, 10), weights_3d, bias_3d).reshape(4, 6, 12)
    print("3D Output Shape:", output_3d.shape)  # Expected: (4, 6, 12)

    # 4D example
    inputs_4d = np.random.rand(2, 5, 5, 10)  # batch_size=2, height=5, width=5, input_features=10
    weights_4d = np.random.rand(10, 15)      # input_features=10, output_features=15
    bias_4d = np.random.rand(15)              # output_features=15
    output_4d = dense_layer(inputs_4d.reshape(-1, 10), weights_4d, bias_4d).reshape(2, 5, 5, 15)
    print("4D Output Shape:", output_4d.shape)  # Expected: (2, 5, 5, 15)