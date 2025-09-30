import code_template
import numpy as np


from code_template import (
     Module, Linear, ReLU, CrossEntropy
)

def _numerical_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fx1 = f(x)
        x[idx] = old - eps
        fx2 = f(x)
        x[idx] = old
        grad[idx] = (fx1 - fx2) / (2 * eps)
        it.iternext()
    return grad

def test_linear_grad():
    np.random.seed(0)
    in_features, out_features, B = 3, 2, 4
    lin = Linear(in_features, out_features)

    x = np.random.randn(in_features, B)
    upstream = np.random.randn(out_features, B)

    lin.forward(x)
    lin.backward(upstream)

    dW_analytical = lin.dW.copy()
    db_analytical = lin.db.copy()
    dx_analytical = lin.W.T @ upstream

    def fW(W):
        return np.sum((W @ x + lin.b) * upstream)
    num_dW = _numerical_grad(fW, lin.W.copy())

    def fb(b):
        return np.sum((lin.W @ x + b) * upstream)
    num_db = _numerical_grad(fb, lin.b.copy())

    def fx(x_in):
        return np.sum((lin.W @ x_in + lin.b) * upstream)
    num_dx = _numerical_grad(fx, x.copy())

    def rel_error(a, b):
        return np.max(np.abs(a - b) / (np.maximum(1e-8, np.abs(a) + np.abs(b))))

    return {
        "Linear dW rel error": rel_error(dW_analytical, num_dW),
        "Linear db rel error": rel_error(db_analytical, num_db),
        "Linear dx rel error": rel_error(dx_analytical, num_dx),
    }

def test_relu_grad():
    np.random.seed(1)
    relu = ReLU()
    x = np.random.randn(5, 6)
    upstream = np.random.randn(5, 6)

    relu.forward(x)
    dx = relu.backward(upstream)

    def fx(x_in):
        return np.sum(np.maximum(0, x_in) * upstream)
    num_dx = _numerical_grad(fx, x.copy())

    rel_err = np.max(np.abs(dx - num_dx) / (np.maximum(1e-8, np.abs(dx) + np.abs(num_dx))))
    return {"ReLU dx rel error": rel_err}

def test_cross_entropy_grad():
    np.random.seed(2)
    C, B = 4, 5
    logits = np.random.randn(C, B)
    labels = np.zeros((C, B))
    idx = np.random.randint(0, C, size=B)
    labels[idx, np.arange(B)] = 1

    ce = CrossEntropy()
    loss = ce.forward(logits.copy(), labels)
    grad = ce.backward()

    def f_logits(L):
        shifted = L - np.max(L, axis=0, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)
        return -np.sum(labels * np.log(probs)) / B

    num_grad = _numerical_grad(f_logits, logits.copy())

    rel_err = np.max(np.abs(grad - num_grad) / (np.maximum(1e-8, np.abs(grad) + np.abs(num_grad))))
    return {"CrossEntropy dlogits rel error": rel_err, "loss": loss}

def demo_tiny_network_step():
    np.random.seed(3)
    in_features, hidden, classes = 2, 8, 3
    B = 20

    X = np.zeros((in_features, B))
    y_idx = np.zeros(B, dtype=int)
    for i in range(B):
        cls = i % classes
        y_idx[i] = cls
        center = np.array([[np.cos(2*np.pi*cls/classes)], [np.sin(2*np.pi*cls/classes)]])
        X[:, i:i+1] = center + 0.1 * np.random.randn(2, 1)

    Y = np.zeros((classes, B))
    Y[y_idx, np.arange(B)] = 1

    l1 = Linear(in_features, hidden)
    act = ReLU()
    l2 = Linear(hidden, classes)
    loss_fn = CrossEntropy()

    z1 = l1.forward(X)
    a1 = act.forward(z1)
    logits = l2.forward(a1)
    loss = loss_fn.forward(logits, Y)

    dlogits = loss_fn.backward()
    da1 = l2.backward(dlogits)
    dz1 = act.backward(da1)
    _ = l1.backward(dz1)

    lr = 0.5
    l1.W -= lr * l1.dW
    l1.b -= lr * l1.db
    l2.W -= lr * l2.dW
    l2.b -= lr * l2.db

    z1b = l1.forward(X)
    a1b = act.forward(z1b)
    logits_b = l2.forward(a1b)
    loss_b = loss_fn.forward(logits_b, Y)

    return {"loss_before": float(loss), "loss_after_one_step": float(loss_b)}


if __name__ == "__main__":
    print("Running gradient checks...")
    print(test_linear_grad())
    print(test_relu_grad())
    print(test_cross_entropy_grad())
    print("Tiny network demo:")
    print(demo_tiny_network_step())