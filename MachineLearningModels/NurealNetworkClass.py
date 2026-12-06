import numpy as np
import pandas as pd
from DataPreProcess import data_preprocess, apply_mapping, clean_df
from sklearn.model_selection import train_test_split
class NeuralNetwork:
    def __init__(self):
        self.layers = []
        self.input_layer = None
        self.addlayer = -1
        self.weights = []
        self.biases = []
        self.activations = []
        self.Z = []
        self.A = []

    def input_layer_add(self, neurons):
        """
        Adds the input layer to the neural network.

        Parameters:
        neurons: int
            The number of neurons in the input layer.

        Returns:
        str
            Message confirming the input layer addition.
        """
        # make sure the input layer is not added before
        if self.addlayer == 0:
            raise ValueError("Input layer already added")
        # make sure the input layer has at least 1 neuron
        if neurons <= 0:
            raise ValueError("neurons must be greater than 0")
        # add the input layer
        self.input_layer = neurons
        self.addlayer = 0
        return "Input layer added"

    def add(self, layer):
        """
        Adds a layer to the neural network.

        Parameters:
        layer: tuple
            A tuple with the number of neurons and the activation function.

        Returns:
        str
            Message confirming the layer addition.
        """
        # make sure the layer is tuple and has 2 elements 1 is number 2nd is a string (activation function) either "Linear" or "relu"
        if not isinstance(layer, tuple) or not isinstance(layer[0], int) or not isinstance(layer[1], str):
            raise ValueError("Layer must be a tuple of 2 elements (int, str) current activation function supported are Linear and relu and input for the input layer")
        # make sure the first layer is input layer and no other layer is input layer
        neurons, activation = layer
        if activation.lower() not in ["linear", "relu"]:
            raise ValueError("activation function must be either Linear or relu")
        if self.addlayer == -1:
            raise ValueError("You must add input layer first")
        # make sure the number of neurons is greater than 0
        if neurons <= 0:
            raise ValueError("neurons must be greater than 0")
        # add the layer
        if len(self.layers) == 0:
            previous_neurons = self.input_layer
        else:
            previous_neurons = self.layers[-1]
        self.layers.append(neurons)
        self.activations.append(activation.lower())
        if activation.lower() == "relu":
            scale = np.sqrt(2.0 / previous_neurons)  # He init
        else:  # "linear"
            scale = np.sqrt(1.0 / previous_neurons)  # Xavier (fan_in)

        self.weights.append(np.random.randn(neurons, previous_neurons) * scale)
        self.biases.append(np.zeros((neurons, 1)))
        return f"Hidden layer number {len(self.layers)} added with {neurons} neurons and {activation} activation weights shape: {self.weights[-1].shape} biases shape: {self.biases[-1].shape}"

    def linear(self, x):
        """
        Linear activation function.
        """
        return x

    def relu(self, x):
        """
        ReLU activation function.
        """
        return np.maximum(0, x)

    def mean_absolute_error(self, y_true, y_pred):
        """
        Mean absolute error loss function.

        Parameters:
        y_true: numpy array
            The true target values.
        y_pred: numpy array
            The predicted target values.

        Returns:
        float
            The mean absolute error.
        """
        return np.mean(np.abs(y_true - y_pred))

    def mean_squared_error(self, y_true, y_pred):
        """
        Mean squared error loss function.

        Parameters:
        y_true: numpy array
            The true target values.
        y_pred: numpy array
            The predicted target values.

        Returns:
        float
            The mean squared error.
        """
        return np.mean((y_true - y_pred) ** 2)

    def relu_derivative(self, x):
        """
        Derivative of the ReLU activation function.

        Parameters:
        x: numpy array
            The input data.

        Returns:
        numpy array
            The derivative of the ReLU activation function.
        """
        return (x > 0).astype(x.dtype)

    def mse_derivative(self, y_true, y_pred):
        """
        Derivative of the mean squared error loss function.

        Parameters:
        y_true: numpy array
            The true target values.
        y_pred: numpy array
            The predicted target values.
        n: number of samples

        Returns:
        numpy array
            The derivative of the mean squared error loss function.
        """
        return 2.0 * (y_pred - y_true) / y_true.size  # average over samples×outputs

    def mae_derivative(self, y_true, y_pred):
        """
        Derivative of the mean absolute error loss function.

        Parameters:
        y_true: numpy array
            The true target values.
        y_pred: numpy array
            The predicted target values.
        n: number of samples

        Returns:
        numpy array
            The derivative of the mean absolute error loss function.
        """
        return np.sign(y_pred - y_true) / y_true.size


    def forward_propagation(self, X):
        """
        Forward pass with cached A[0] = X.T so all layers are uniform.
        Shapes:
          X: (N, D)
          A[0]: (D, N)
          For layer i (0-based):
            W[i]: (n_i, n_{i-1})
            Z[i]: (n_i, N)
            A[i+1]: (n_i, N)
        """
        if self.weights and self.weights[0].shape[1] != X.shape[1]:
            raise ValueError(f"Input dim mismatch: expected {self.weights[0].shape[1]}, got {X.shape[1]}")
        A = [X.T]  # A[0] is the input (D, N)
        Z = []

        for i in range(len(self.layers)):
            W = self.weights[i]
            b = self.biases[i]
            Zi = W.dot(A[-1]) + b  # (n_i, N)
            Z.append(Zi)

            act = self.activations[i]
            if act == "linear":
                Ai = Zi
            elif act == "relu":
                Ai = np.maximum(0, Zi)
            else:
                raise ValueError(f"Unsupported activation: {act}")

            A.append(Ai)

        self.Z = Z  # length L: Z[0]..Z[L-1]
        self.A = A  # length L+1: A[0]=X.T, A[1]..A[L]
        return A[-1]  # (n_L, N)

    def backward_propagation(self, y, learning_rate, loss_function):
        """
        Backward pass using cached A[0]=X.T; no i==0 special case.
        We average gradients once here (dW/db /= N).
        """

        # dL/dA_L (use your helpers which no longer divide by N)
        lf = loss_function.lower()
        if lf == "mae":
            dA = self.mae_derivative(y, self.A[-1])  # sign(yhat - y)
        elif lf == "mse":
            dA = self.mse_derivative(y, self.A[-1])  # 2*(yhat - y)
        else:
            raise ValueError("loss function must be mae or mse")

        # backprop layers: L-1 .. 0
        for i in range(len(self.layers) - 1, -1, -1):
            act = self.activations[i]

            # dZ = dA ⊙ g'(Z)
            if act == "linear":
                dZ = dA
            elif act == "relu":
                dZ = dA * (self.Z[i] > 0).astype(self.Z[i].dtype)
            else:
                raise ValueError(f"Unsupported activation: {act}")

            # grads (A[i] is the previous activation; A[0] = X.T)
            dW = dZ.dot(self.A[i].T)
            dB = np.sum(dZ, axis=1, keepdims=True)

            # SGD step
            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * dB

            # propagate to previous activation unless we're at input
            if i > 0:
                dA = self.weights[i].T.dot(dZ)

    def train(self, X, y, epochs, learning_rate, loss_function, verbose=100, batch_size=1):
        """
        Trains the neural network.

        Parameters:
        X: numpy array
            The input data.
        y: numpy array
            The target values.
        epochs: int
            The number of epochs to train the model.
        learning_rate: float
            The learning rate for the optimizer.
        loss_function: str
            The loss function to use ("mae" or "mse").
        verbose: int
            The frequency of logging the loss (every 'verbose' epochs).
        batch_size: int or None
            The size of mini-batches for training. If None or >= N, uses full batch.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        loss_function = loss_function.lower()

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        if len(self.layers) < 1:
            raise ValueError("You must add at least one layer (after the input layer)")
        if loss_function not in ["mae", "mse"]:
            raise ValueError("loss function must be mae or mse for now")

        Y_full = y.reshape(1, -1) if y.ndim == 1 else y.T
        if self.layers[-1] != Y_full.shape[0]:
            raise ValueError(f"Output layer size {self.layers[-1]} doesn't match target dim {Y_full.shape[0]}")

        N = X.shape[0]
        history = []

        for epoch in range(epochs):
            # log loss on the full set BEFORE updates this epoch
            Y_hat_full = self.forward_propagation(X)
            loss = (self.mean_absolute_error(Y_full, Y_hat_full) if loss_function == "mae"
                    else self.mean_squared_error(Y_full, Y_hat_full))
            history.append(loss)

            # choose batch iterator
            if batch_size is None or batch_size >= N:
                # single full batch (current behavior)
                _ = self.forward_propagation(X)
                self.backward_propagation(Y_full, learning_rate, loss_function)
            else:
                # shuffled mini-batches
                idx = np.random.permutation(N)
                for start in range(0, N, batch_size):
                    batch_idx = idx[start:start + batch_size]
                    Xb = X[batch_idx]
                    yb = y[batch_idx]
                    Yb = yb.reshape(1, -1) if yb.ndim == 1 else yb.T

                    _ = self.forward_propagation(Xb)  # caches A/Z for this batch
                    self.backward_propagation(Yb, learning_rate, loss_function)

            if verbose and ((epoch + 1) % verbose == 0 or epoch == 0 or epoch + 1 == epochs):
                print(f"Epoch {epoch + 1}/{epochs} - {loss_function.upper()}: {loss:.6f}")

        return {"loss_history": np.array(history), "final_loss": history[-1]}

    def predict(self, X):
        Y_hat = self.forward_propagation(np.asarray(X, dtype=np.float64))
        return Y_hat.T  # (N, out_dim)

    def evaluate(self, X, y, loss_function="mse"):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        Y = y.reshape(1, -1) if y.ndim == 1 else y.T
        Y_hat = self.forward_propagation(X)
        if loss_function.lower() == "mae":
            return self.mean_absolute_error(Y, Y_hat)
        elif loss_function.lower() == "mse":
            return self.mean_squared_error(Y, Y_hat)
        else:
            raise ValueError("loss function must be mae or mse")


if __name__ == '__main__':
    nn = NeuralNetwork()
    # seed for reproducibility
    np.random.seed(42)
    # 0) raw load
    df = pd.read_csv('processes_datasets.csv')
    cols = ['SubmitTime', 'WaitTime', 'AverageCPUTimeUsed', 'Used Memory', 'ReqTime: ', 'ReqMemory', 'Status', 'UserID',
            'RunTime ']
    df = pd.read_csv('processes_datasets.csv')[cols]

    # 1) clean BEFORE sampling
    df = clean_df(df, cols_to_check=cols, treat_zero_as_missing=True)

    # 2) sample 100, then split
    df_s = df.copy()
    X, y = df_s.drop('RunTime ', axis=1), df_s[['RunTime ']]
    X_tr_df, X_te_df, y_tr_df, y_te_df = train_test_split(X, y, test_size=0.2, random_state=42)
    train_df = pd.concat([X_tr_df, y_tr_df], axis=1)
    test_df = pd.concat([X_te_df, y_te_df], axis=1)

    # 3) fit preprocessing on TRAIN ONLY (no more row dropping here)
    train_proc, mapping = data_preprocess(train_df, drop_nonpositive=False)
    test_proc = apply_mapping(test_df, mapping)

    # 4) to numpy
    X_train = train_proc.drop('RunTime ', axis=1).to_numpy(dtype='float64')
    y_train = train_proc['RunTime '].to_numpy(dtype='float64')
    X_test = test_proc.drop('RunTime ', axis=1).to_numpy(dtype='float64')
    y_test = test_proc['RunTime '].to_numpy(dtype='float64')
    # reshape y to be a column vector
    print(X_train.shape[1])
    print(nn.input_layer_add(X_train.shape[1]))  # after preprocessing
    print(nn.add((64, "relu")))
    print(nn.add((32, "relu")))
    print(nn.add((16, "relu")))
    print(nn.add((8, "relu")))
    print(nn.add((1, "linear")))
    print(nn.layers)
    print(nn.activations)
    print(X_train.shape)
    print(y_train.shape[0])
    result = nn.train(X_train, y_train, epochs=2000, learning_rate=1e-3, loss_function="mse", verbose=5, batch_size=64)
    print("Final train loss:", result["final_loss"])

    y_pred_test = nn.predict(X_test)
    test_loss = nn.evaluate(X_test, y_test, loss_function="mse")
    print("Final test loss:", test_loss)

# TODO NEVER DO THIS AGAIN