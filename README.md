# Micrograd from Scratch 🧠

Welcome to **Micrograd from Scratch**! This repository contains a step-by-step, ground-up implementation of a scalar-value automatic differentiation (autograd) engine and a neural network library (MLP) in Python. Inspired by Andrej Karpathy's pioneering work on `micrograd`, this project has been augmented with inline annotations, detailed execution logs, and comparative validation against PyTorch.

Building this framework from scratch offers a deep, first-principles understanding of how backpropagation operates, how computational graphs are constructed dynamically, and how gradients flow back through complex mathematical expressions.

---

## 📂 Project Structure

The project is split across two core Jupyter notebooks:

1. **[Part 1: The Core Autograd Engine](file:///Users/subhajithait/Documents/testing/neural-nets/micrograd-from-scratch.ipynb)**
   - Introduces the fundamental mathematics of derivatives and finite differences.
   - Implements the dynamic computational graph container (`Value`).
   - Builds automated backpropagation using topological sorting.
   - Integrates Graphviz visualization for debugging computational graphs.
   - Resolves the multi-path gradient accumulation bug.

2. **[Part 2: Building Neural Networks](file:///Users/subhajithait/Documents/testing/neural-nets/micrograd-from-scratch-continued.ipynb)**
   - Expands the operator coverage of the `Value` class to support full algebraic expressions (powers, division, subtraction, exponential functions).
   - Validates the custom autograd implementation directly against **PyTorch**.
   - Implements a modular neural network architecture (`Neuron`, `Layer`, `MLP`).
   - Trains a neural network classifier using a custom training loop with Mean Squared Error (MSE) loss and Stochastic Gradient Descent (SGD) updates.

---

## 🛠️ Mathematical Foundations

At the heart of the engine is the **Chain Rule** from calculus. If we have a output variable $L$ and intermediate variables, the gradient of the loss with respect to any node $x$ is computed as:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

Where $y$ is the direct successor of $x$ in the graph. The `Value` class stores:
- `data`: The raw scalar value (forward pass).
- `grad`: The accumulated derivative $\frac{\partial L}{\partial \text{this}}$ (backward pass).
- `_backward`: A custom function that applies the local derivative to propagate the gradient back to the inputs of the current operation.

### Local Derivative Operations Reference

| Operation | Forward Pass ($out$) | Backward Pass ($\text{input.grad}$ update) |
|---|---|---|
| **Addition** | $a + b$ | $\frac{\partial out}{\partial a} = 1.0 \implies a.\text{grad} \text{ += } 1.0 \times out.\text{grad}$ |
| **Multiplication** | $a \cdot b$ | $\frac{\partial out}{\partial a} = b \implies a.\text{grad} \text{ += } b.\text{data} \times out.\text{grad}$ |
| **Power** | $a^k$ | $\frac{\partial out}{\partial a} = k \cdot a^{k-1} \implies a.\text{grad} \text{ += } k \cdot a^{k-1} \times out.\text{grad}$ |
| **Exponential** | $e^a$ | $\frac{\partial out}{\partial a} = e^a \implies a.\text{grad} \text{ += } out.\text{data} \times out.\text{grad}$ |
| **Tanh** | $\tanh(a)$ | $\frac{\partial out}{\partial a} = 1 - \tanh^2(a) \implies a.\text{grad} \text{ += } (1 - out.\text{data}^2) \times out.\text{grad}$ |

---

## 🔑 Key Concepts Explained

### 1. Dynamic Computational Graph Construction
Every time an arithmetic operation is performed (e.g., `c = a * b`), Python constructs a new `Value` instance. This new instance keeps track of the operation (`_op = '*'`) and points to its children (`_prev = {a, b}`). This creates a Directed Acyclic Graph (DAG) representing the mathematical expression.

### 2. Topological Sorting
To compute gradients automatically, the backpropagation pass must traverse nodes in reverse order of their dependencies (children must be evaluated before their parents). The notebooks implement a Depth-First Search (DFS) algorithm to topologically sort the graph:

```python
topo = []
visited = set()
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._prev:
            build_topo(child)
        topo.append(v)
build_topo(self)
```

During `backward()`, the topological list is reversed, ensuring that gradients flow systematically from the output node back to the leaf parameters.

### 3. Solving the Gradient Accumulation Bug (Variable Reuse)
If a variable is used multiple times in an expression (e.g., $g = x + x$ or $h = x \cdot y + x$), the chain rule dictates that their gradients must accumulate (summed together). 
- **Incorrect approach**: `self.grad = local_derivative * out.grad` (overwrites previous gradients).
- **Correct approach**: `self.grad += local_derivative * out.grad` (accumulates gradients).

Both notebooks implement the correct accumulation scheme (`+=`) to prevent incorrect backpropagation on graphs containing variable reuse.

---

## 🚀 Neural Network Architecture

In **Part 2**, a neural network library is built modularly using the `Value` class:

```mermaid
graph TD
    Inputs[Inputs: x] -->|Weights: w| Neurons[Neuron: sum w*x + b]
    Neurons -->|Activation| Tanh[tanh]
    Tanh -->|Outputs| Layer[Layer: Collection of Neurons]
    Layer -->|Stacked Layers| MLP[MLP: Multilayer Perceptron]
```

### 1. `Neuron`
Represents a single node computing a weighted sum of inputs plus a bias:
$$y = \tanh\left(\sum_{i} w_i x_i + b\right)$$

### 2. `Layer`
A collection of independent neurons operating in parallel on the same inputs.

### 3. `MLP` (Multi-Layer Perceptron)
A sequence of stacked layers where the output of one layer becomes the input of the next.

---

## 🏋️ Custom Training Loop

A complete classification training loop is implemented from scratch:
1. **Forward Pass**: Compute model predictions for the dataset: `ypred = [n(x) for x in xs]`
2. **Loss Calculation**: Compute Mean Squared Error (MSE) loss:
   $$\text{Loss} = \sum_j (y_{\text{pred}, j} - y_{\text{target}, j})^2$$
3. **Zero Gradients**: Reset parameter gradients to zero before backprop to avoid accumulation across epochs.
4. **Backward Pass**: Execute `loss.backward()` to compute gradients for all parameters.
5. **Parameter Update (SGD)**: Step in the opposite direction of the gradient scaled by a learning rate ($\eta = 0.1$):
   $$p.\text{data} \leftarrow p.\text{data} - \eta \cdot p.\text{grad}$$

---

## 💻 Getting Started & Prerequisites

To run these notebooks locally, ensure you have the required Python libraries installed.

### Dependencies
```bash
pip install numpy matplotlib graphviz torch
```

*Note: `torch` is optional and is used purely for verification/comparison testing of the autograd results.*

### Graphviz Setup
To render the visual computation graphs, the system needs the Graphviz binary installed:
- **macOS**: `brew install graphviz`
- **Ubuntu/Debian**: `sudo apt-get install graphviz`
- **Windows**: Install the executable from the official site and add it to your System PATH.

---

## 📝 Example Usage

Here is a quick snippet demonstrating how the custom autograd works under the hood:

```python
from micrograd import Value  # Or paste the class definition from the notebooks

# Define variables
x = Value(2.0, label='x')
w = Value(-3.0, label='w')
b = Value(6.8813, label='b')

# Forward pass
n = x * w + b
o = n.tanh()

# Backward pass
o.backward()

# Inspect gradients
print(f"Gradient of o w.r.t x: {x.grad:.4f}")  # Output matches PyTorch
```

---

## 📚 References
- Andrej Karpathy's [micrograd Repository](https://github.com/karpathy/micrograd)
- Deep Learning lectures and documentation.
