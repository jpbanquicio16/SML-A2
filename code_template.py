
import numpy as np

class Module:
    def forward(self, input):
        raise NotImplementedError("Forward pass not implemented.")

    def backward(self, grad_output):
        raise NotImplementedError("Backward pass not implemented.")


class Linear(Module):
    def __init__(self, in_features, out_features, weight_scale=0.01):

        self.W = np.random.randn(out_features, in_features) * 0.01
        self.b = np.zeros((out_features, 1))
        self.x = None  # Store input for backward

        # grads
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        """
        x: (in_features, batch_size)
        Returns: (out_features, batch_size)
        """
        self.x = x
        return self.W @ x + self.b

    def backward(self, grad_output):
        """
        grad_output: (out_features, batch_size)
        Returns: (in_features, batch_size)
        Also computes gradients w.r.t W and b (stored in self.dW, self.db)
        """
        # dL/dW = grad_output @ x^T
        self.dW = grad_output @ self.x.T
        # dL/db = sum over batch of grad_output
        self.db = np.sum(grad_output, axis=1, keepdims=True)
        # dL/dx = W^T @ grad_output
        grad_input = self.W.T @ grad_output
        return grad_input


class ReLU(Module):
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return np.maximum(0, x)

    def backward(self, grad_output):
        return grad_output * self.mask


class CrossEntropy(Module):
    def __init__(self):
        self.y_pred = None  # softmax probabilities
        self.y_true = None  # one-hot labels

    def forward(self, logits, labels):
        # Numerically stable softmax via max-shift
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)

        self.y_pred = probs
        self.y_true = labels

        batch_size = logits.shape[1]
        loss = -np.sum(labels * np.log(probs)) / batch_size
        return loss

    def backward(self):
        batch_size = self.y_pred.shape[1]
        return (self.y_pred - self.y_true) / batch_size



