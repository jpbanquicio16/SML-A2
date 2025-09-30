import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------
# Base modules
# ---------------------------
class Module:
    def forward(self, input):
        raise NotImplementedError("Forward pass not implemented.")

    def backward(self, grad_output):
        raise NotImplementedError("Backward pass not implemented.")


class Linear(Module):
    def __init__(self, in_features, out_features, weight_scale=0.01):
        self.W = np.random.randn(out_features, in_features) * weight_scale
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
        eps = 1e-12
        loss = -np.sum(labels * np.log(probs + eps)) / batch_size
        return loss

    def backward(self):
        batch_size = self.y_pred.shape[1]
        return (self.y_pred - self.y_true) / batch_size


# ---------------------------
# Utility helpers
# ---------------------------

def one_hot(y, num_classes):
    """y: (N,) integer labels → (num_classes, N) one-hot"""
    N = y.shape[0]
    out = np.zeros((num_classes, N), dtype=np.float64)
    out[y, np.arange(N)] = 1.0
    return out


def accuracy(logits, y):
    """logits: (C, N), y: (N,) int labels"""
    preds = np.argmax(logits, axis=0)
    return np.mean(preds == y)


# ---------------------------
# Two-layer network
# ---------------------------
class TwoLayerNet:
    def __init__(self, in_features, hidden_size, num_classes, weight_scale=0.01, reg=0.0):
        self.lin1 = Linear(in_features, hidden_size, weight_scale=weight_scale)
        self.relu = ReLU()
        self.lin2 = Linear(hidden_size, num_classes, weight_scale=weight_scale)
        self.crit = CrossEntropy()
        self.reg = reg  # L2 regularization strength

    def forward(self, x, y_onehot=None):
        """
        x: (D, N)
        y_onehot: (C, N) if provided we compute loss
        returns logits if y_onehot is None, else (loss, logits)
        """
        h1 = self.lin1.forward(x)
        a1 = self.relu.forward(h1)
        logits = self.lin2.forward(a1)
        if y_onehot is None:
            return logits
        # Cross-entropy loss
        data_loss = self.crit.forward(logits, y_onehot)
        # L2 regularization
        reg_loss = 0.0
        if self.reg > 0:
            reg_loss = 0.5 * self.reg * (np.sum(self.lin1.W**2) + np.sum(self.lin2.W**2))
        return data_loss + reg_loss, logits

    def backward(self):
        # dL/dlogits
        dlogits = self.crit.backward()
        # Backprop through second linear
        da1 = self.lin2.backward(dlogits)
        # Backprop through ReLU
        dh1 = self.relu.backward(da1)
        # Backprop through first linear
        _ = self.lin1.backward(dh1)
        # Add L2 gradients
        if self.reg > 0:
            self.lin1.dW += self.reg * self.lin1.W
            self.lin2.dW += self.reg * self.lin2.W

    def step(self, lr=1e-1):
        # SGD parameter update
        self.lin1.W -= lr * self.lin1.dW
        self.lin1.b -= lr * self.lin1.db
        self.lin2.W -= lr * self.lin2.dW
        self.lin2.b -= lr * self.lin2.db

    def predict(self, x):
        return self.forward(x, y_onehot=None)


# ---------------------------
# Training loop with validation & best-weight restore
# ---------------------------

def train(
    X,
    y,
    hidden_size=64,
    lr=1e-1,
    reg=1e-4,
    batch_size=64,
    epochs=20,
    weight_scale=0.01,
    seed=42,
    X_val=None,
    y_val=None,
):
    """
    X: (N, D) features (row-major)
    y: (N,) integer labels in [0, C)
    X_val/y_val: optional validation set (row-major)

    Returns: trained model, history dict
    """
    rng = np.random.default_rng(seed)

    N, D = X.shape
    C = int(np.max(y)) + 1

    # Column-major for layers: (D, N)
    X_col = X.T  # (D, N)
    y_oh = one_hot(y, C)  # (C, N)

    model = TwoLayerNet(D, hidden_size, C, weight_scale=weight_scale, reg=reg)

    steps_per_epoch = int(np.ceil(N / batch_size))

    history = {
        "loss": [],
        "acc": [],
        "val_loss": [],
        "val_acc": [],
        "best_val_acc": 0.0,
    }

    indices = np.arange(N)

    # Track best model by validation accuracy (if provided)
    best = {
        "val_acc": -np.inf,
        "lin1_W": model.lin1.W.copy(),
        "lin1_b": model.lin1.b.copy(),
        "lin2_W": model.lin2.W.copy(),
        "lin2_b": model.lin2.b.copy(),
        "epoch": 0,
    }

    for epoch in range(epochs):
        # Shuffle for SGD
        rng.shuffle(indices)

        # Mini-batch training
        for s in range(steps_per_epoch):
            start = s * batch_size
            end = min((s + 1) * batch_size, N)
            batch_idx = indices[start:end]

            xb = X_col[:, batch_idx]  # (D, B)
            yb_oh = y_oh[:, batch_idx]  # (C, B)

            # Forward + loss
            loss, logits = model.forward(xb, yb_oh)
            # Backward
            model.backward()
            # Update
            model.step(lr=lr)

        # End-of-epoch metrics on full training set
        logits_full = model.predict(X_col)
        acc = accuracy(logits_full, y)
        loss_full, _ = model.forward(X_col, y_oh)

        history["loss"].append(loss_full)
        history["acc"].append(acc)

        # Validation metrics (if provided)
        if X_val is not None and y_val is not None:
            Xv_col = X_val.T
            Cv = int(np.max(y_val)) + 1
            yv_oh = one_hot(y_val, Cv)
            logits_val = model.predict(Xv_col)
            val_acc = accuracy(logits_val, y_val)
            val_loss, _ = model.forward(Xv_col, yv_oh)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best["val_acc"]:
                best.update({
                    "val_acc": val_acc,
                    "lin1_W": model.lin1.W.copy(),
                    "lin1_b": model.lin1.b.copy(),
                    "lin2_W": model.lin2.W.copy(),
                    "lin2_b": model.lin2.b.copy(),
                    "epoch": epoch + 1,
                })

            print(f"Epoch {epoch+1:3d}/{epochs} | loss={loss_full:.4f} | acc={acc*100:.2f}% | val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%")
        else:
            print(f"Epoch {epoch+1:3d}/{epochs} | loss={loss_full:.4f} | acc={acc*100:.2f}%")

    # If validation was used, restore best weights
    if X_val is not None and y_val is not None and best["val_acc"] > -np.inf:
        model.lin1.W = best["lin1_W"]
        model.lin1.b = best["lin1_b"]
        model.lin2.W = best["lin2_W"]
        model.lin2.b = best["lin2_b"]
        history["best_val_acc"] = best["val_acc"]
        print(f"Restored best validation weights from epoch {best['epoch']} (val_acc={best['val_acc']*100:.2f}%).")

    return model, history


# ---------------------------
# CSV loading (pandas) & train/val/test split
# ---------------------------
if __name__ == "__main__":
    # File paths (update if your filenames differ)

    TRAIN_CSV = "data/train (1).csv"
    TEST_CSV  = "data/test (1).csv"

    train_df = pd.read_csv(TRAIN_CSV, header=None)
    test_df  = pd.read_csv(TEST_CSV, header=None)


    # Split into features (X) and labels (y)
    y_all = train_df.iloc[:, 0].to_numpy(dtype=int)
    X_all = train_df.iloc[:, 1:].to_numpy(dtype=float)

    y_test = test_df.iloc[:, 0].to_numpy(dtype=int)
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=float)

    # Basic sanity checks
    assert X_all.shape[1] == 200, f"Expected 200 features, got {X_all.shape[1]}"
    assert X_test.shape[1] == 200, f"Expected 200 features in test, got {X_test.shape[1]}"

    # Split: first 4000 rows → train, the rest → validation
    N_train = 4000
    X_train, y_train = X_all[:N_train], y_all[:N_train]
    X_val,   y_val   = X_all[N_train:], y_all[N_train:]

    # Standardize features using TRAIN stats only
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8

    def standardize(X):
        return (X - mean) / std

    X_train_std = standardize(X_train)
    X_val_std   = standardize(X_val)
    X_test_std  = standardize(X_test)

    # Train model
    model, hist = train(
        X_train_std,
        y_train,
        hidden_size=64,
        lr=1e-1,
        reg=1e-4,
        batch_size=128,
        epochs=30,
        weight_scale=0.1,
        seed=1,
        X_val=X_val_std,
        y_val=y_val,
    )

    # Evaluation helpers
    def evaluate(model, X, y):
        logits = model.predict(X.T)  # (C, N)
        preds = np.argmax(logits, axis=0)
        acc = np.mean(preds == y)
        # Also compute CE loss for reporting
        C = int(np.max(y)) + 1
        loss = CrossEntropy().forward(logits, one_hot(y, C))
        return acc, loss

    # Final metrics
    train_acc, train_loss = evaluate(model, X_train_std, y_train)
    val_acc,   val_loss   = evaluate(model, X_val_std, y_val)
    test_acc,  test_loss  = evaluate(model, X_test_std, y_test)

    print("\nFinal Metrics (restored best-on-val):")
    print(f"  Train  - loss: {train_loss:.4f} | acc: {train_acc*100:.2f}%")
    print(f"  Val    - loss: {val_loss:.4f} | acc: {val_acc*100:.2f}%")
    print(f"  Test   - loss: {test_loss:.4f} | acc: {test_acc*100:.2f}%")
