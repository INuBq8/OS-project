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
        self.activations.append(activation)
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
        return 2.0 * (y_pred - y_true)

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
        return np.sign(y_pred - y_true)

    def forward_propagation(self, X):
        """
        Forward propagation of the neural network.

        Parameters:
        X: numpy array
            The input data.

        Returns:
        numpy array
            The output of the neural network.
        """
        self.Z = [] # Store the Z (not activated) values for backpropagation
        self.A = [] # Store the A (activated) values for backpropagation
        for i in range(0, len(self.layers)):
            if i == 0:
                W = self.weights[i]
                b = self.biases[i]
                activation = self.activations[i]
                Z = W.dot(X.T) + b
                self.Z.append(Z)
                if activation.lower() == "linear":
                    self.A.append(self.linear(Z))
                elif activation.lower() == "relu":
                    self.A.append(self.relu(Z))
            else:
                W = self.weights[i]
                b = self.biases[i]
                activation = self.activations[i]
                #print(f"Layer {i+1} W shape: {W.shape}, b shape: {b.shape} activation: {activation} previous layer: {self.A[i-1].shape}")
                Z = W.dot(self.A[i-1]) + b
                #Store the Z values for backpropagation in the corresponding layer
                self.Z.append(Z)
                #print(f"Layer {i+1} Z shape: {Z.shape}")
                if activation.lower() == "linear":
                    self.A.append(self.linear(Z))
                elif activation.lower() == "relu":
                    self.A.append(self.relu(Z))
        return self.A[-1]

    def backward_propagation(self, X, y, learning_rate, loss_function):
        """
        Backward propagation of the neural network.
        :param X:
        :param y:
        :param loss_function:
        :param learning_rate:
        :return: updated weights and biases
        """
        # number of samples (columns)
        N = y.shape[1]
        for i in range(len(self.layers) - 1, -1, -1):
            #print(f"layer {i + 1} shape: {self.weights[i].shape}")
            # handle output layer
            if i == len(self.layers) - 1:
                # 1) loss gradient
                if loss_function.lower() == "mae":
                    dZ = self.mae_derivative(y, self.A[-1])
                elif loss_function.lower() == "mse":
                    dZ = self.mse_derivative(y, self.A[-1])
                else:
                    raise ValueError("loss function must be mae or mse")

                # 2) chain the output activation derivative
                act_last = self.activations[i].lower()
                if act_last == "relu":
                    dZ = dZ * self.relu_derivative(self.Z[i])
                elif act_last == "linear":
                    pass  # derivative = 1
                else:
                    raise ValueError(f"Unsupported output activation: {act_last}")

                # 3) grads
                dw = dZ.dot(self.A[i - 1].T) / N
                db = np.sum(dZ, axis=1, keepdims=True) / N

                # step
                self.weights[i] -= learning_rate * dw
                self.biases[i] -= learning_rate * db

            # handle hidden layer after the input layer
            elif i == 0:
                if self.activations[i].lower() == "linear":
                    dZ = self.weights[i + 1].T.dot(dZ)
                elif self.activations[i].lower() == "relu":
                    dZ = self.weights[i + 1].T.dot(dZ) * self.relu_derivative(self.Z[i])
                dw = dZ.dot(X) / N  # X is (N, D)
                db = np.sum(dZ, axis=1, keepdims=True) / N

                self.weights[i] -= learning_rate * dw
                self.biases[i] -= learning_rate * db
            # handle hidden layers
            else:
                if self.activations[i].lower() == "linear":
                    dZ = self.weights[i + 1].T.dot(dZ)
                elif self.activations[i].lower() == "relu":
                    dZ = self.weights[i + 1].T.dot(dZ) * self.relu_derivative(self.Z[i])
                dw = dZ.dot(self.A[i - 1].T) / N
                db = np.sum(dZ, axis=1, keepdims=True) / N

                self.weights[i] -= learning_rate * dw
                self.biases[i] -= learning_rate * db
        #print(f"Layer {i + 1} dw shape: {dw.shape}, db shape: {db.shape}, dz shape: {dZ.shape}")







    def train(self, X, y, epochs, learning_rate, loss_function, verbose=100):
        """
        Trains the neural network.

        Parameters:
        X: numpy array
            The input data.
        y: numpy array
            The target data.
        epochs: int
            The number of epochs to train the neural network.
        learning_rate: float
            The learning rate of the neural network.
        """
        # force numeric arrays
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        if len(self.layers) < 2:
            raise ValueError("You must add at least Two layer to the neural network")
        if loss_function.lower() not in ["mae", "mse"]:
            raise ValueError("loss function must be mae or mse for now")

        Y = y.reshape(1, -1) if y.ndim == 1 else y.T

        for epoch in range(epochs):
            # 1) forward (fresh activations)
            Y_hat = self.forward_propagation(X)

            # 2) compute loss BEFORE update (matches these activations)
            loss = (self.mean_absolute_error(Y, Y_hat) if loss_function.lower() == "mae"
                    else self.mean_squared_error(Y, Y_hat))

            # 3) backward + update (uses the same Y_hat stored in self.A)
            self.backward_propagation(X, Y, learning_rate, loss_function)

            # 4) logging (print every k epochs)
            if verbose and ((epoch + 1) % verbose == 0 or epoch == 0 or epoch + 1 == epochs):
                print(f"Epoch {epoch + 1}/{epochs} - {loss_function.upper()}: {loss:.6f}")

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
    df_s = df.sample(n=100, random_state=42)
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
    print(nn.train(X_train, y_train, 10000, 0.001, "mse"))
    y_pred_test = nn.forward_propagation(X_test)
    test_loss = nn.mean_squared_error(y_test.reshape(1, -1), y_pred_test)
    print("Final test loss:", test_loss)
# TODO NEVER DO THIS AGAIN