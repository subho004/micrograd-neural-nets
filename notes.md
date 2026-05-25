# 📓 Comprehensive Deep Learning & Autograd Notes

This document serves as an in-depth theoretical and practical companion to the `micrograd` notebooks. It covers the mathematical derivations, graph theory, implementation challenges, and neural network mechanics from first principles.

---

## 🗺️ Table of Contents
1. [Computational Graph & Automatic Differentiation](#1-computational-graph--automatic-differentiation)
2. [Deep Mathematical Derivations](#2-deep-mathematical-derivations)
3. [The Variable Reuse Bug: A Mathematical Proof](#3-the-variable-reuse-bug-a-mathematical-proof)
4. [Topological Sort Mechanics](#4-topological-sort-mechanics)
5. [Neural Network Architecture & Backpropagation Flow](#5-neural-network-architecture--backpropagation-flow)
6. [Stochastic Gradient Descent & The Optimization Loop](#6-stochastic-gradient-descent--the-optimization-loop)

---

## 1. Computational Graph & Automatic Differentiation

### The Three Modes of Differentiation
When writing code to compute derivatives, we have three general choices:

1. **Numerical Differentiation (Finite Differences)**:
   $$f'(x) \approx \frac{f(x + h) - f(x)}{h}$$
   - **Pros**: Extremely simple to implement. Good for sanity checking.
   - **Cons**: Numerically unstable due to floating-point precision limits (underflow/overflow). Highly inefficient for high-dimensional functions since it requires $O(N)$ forward passes for $N$ inputs.

2. **Symbolic Differentiation**:
   Algebraic manipulation of equations using rules (like SymPy or Mathematica).
   - **Pros**: Yields exact symbolic equations.
   - **Cons**: Suffers from **expression swelling**, where the derivative of a moderately sized expression grows exponentially in complexity.

3. **Automatic Differentiation (Autograd)**:
   Evaluates derivatives numerically by applying the chain rule to elementary operations.
   - **Forward-mode AD**: Computes gradients along with the forward pass. Efficient when the number of inputs is small compared to outputs.
   - **Reverse-mode AD (Backpropagation)**: Traverses the computational graph backward. Efficient when the number of outputs (e.g., a single scalar loss $L$) is much smaller than the number of inputs (e.g., millions of neural network weights $W$). This is the standard engine of modern Deep Learning frameworks.

### Anatomy of a Computational Graph
In a computational graph, mathematical expressions are decomposed into a Directed Acyclic Graph (DAG):
- **Nodes**: Represent values (either leaf inputs/parameters or intermediate computed values).
- **Edges**: Represent operations (like addition, multiplication, tanh, etc.).

Here is a computational graph representation of $L = (a \cdot b + c) \cdot f$:

```mermaid
graph LR
    a((a)) -->|*| e((e))
    b((b)) -->|*| e
    e -->|+| d((d))
    c((c)) -->|+| d
    d -->|*| L((L))
    f((f)) -->|*| L
    
    style L fill:#f9f,stroke:#333,stroke-width:2px
```

---

## 2. Deep Mathematical Derivations

During the backward pass of autograd, the node $V_{out}$ receives a gradient $\frac{\partial L}{\partial V_{out}}$ from its downstream children. Its job is to compute the local derivatives w.r.t its operands ($V_1, V_2$) and add them to their respective gradients.

Here are the complete derivations for the operators implemented in `micrograd`:

### Addition ($out = x + y$)
- **Forward Pass**:
  $$out = x + y$$
- **Local Derivatives**:
  $$\frac{\partial out}{\partial x} = 1.0, \quad \frac{\partial out}{\partial y} = 1.0$$
- **Gradient Update**:
  $$x.\text{grad} \leftarrow x.\text{grad} + 1.0 \cdot out.\text{grad}$$
  $$y.\text{grad} \leftarrow y.\text{grad} + 1.0 \cdot out.\text{grad}$$

### Multiplication ($out = x \cdot y$)
- **Forward Pass**:
  $$out = x \cdot y$$
- **Local Derivatives**:
  $$\frac{\partial out}{\partial x} = y, \quad \frac{\partial out}{\partial y} = x$$
- **Gradient Update**:
  $$x.\text{grad} \leftarrow x.\text{grad} + y.\text{data} \cdot out.\text{grad}$$
  $$y.\text{grad} \leftarrow y.\text{grad} + x.\text{data} \cdot out.\text{grad}$$

### Power ($out = x^k$)
- **Forward Pass**:
  $$out = x^k$$
- **Local Derivative**:
  $$\frac{\partial out}{\partial x} = k \cdot x^{k-1}$$
- **Gradient Update**:
  $$x.\text{grad} \leftarrow x.\text{grad} + (k \cdot x^{k-1}) \cdot out.\text{grad}$$

### Exponential ($out = e^x$)
- **Forward Pass**:
  $$out = e^x$$
- **Local Derivative**:
  $$\frac{\partial out}{\partial x} = e^x = out$$
- **Gradient Update**:
  $$x.\text{grad} \leftarrow x.\text{grad} + out.\text{data} \cdot out.\text{grad}$$

### Tanh Non-Linearity ($out = \tanh(x)$)
- **Forward Pass**:
  $$out = \tanh(x) = \frac{e^{2x} - 1}{e^{2x} + 1}$$
- **Local Derivative**:
  $$\frac{\partial out}{\partial x} = 1 - \tanh^2(x) = 1 - out^2$$
- **Gradient Update**:
  $$x.\text{grad} \leftarrow x.\text{grad} + (1 - out.\text{data}^2) \cdot out.\text{grad}$$

---

## 3. The Variable Reuse Bug: A Mathematical Proof

### The Problem
When implementing autograd, one might mistakenly overwrite gradients:
```python
# INCORRECT: Overwrites gradients
self.grad = other.data * out.grad
```
If a variable is reused at multiple branches in the computational graph, this overwrites the gradient computed from one path with the gradient from the other path, yielding incorrect results.

### The Proof
Consider $y = x^2$, which can be written as $y = x \cdot x$. Let us define two branches pointing to $x$:
- Let $a = x$
- Let $b = x$
- Let $y = a \cdot b$

We want to find $\frac{\partial y}{\partial x}$. According to multivariate calculus:
$$\frac{\partial y}{\partial x} = \frac{\partial y}{\partial a}\frac{\partial a}{\partial x} + \frac{\partial y}{\partial b}\frac{\partial b}{\partial x}$$

Since $\frac{\partial a}{\partial x} = 1$ and $\frac{\partial b}{\partial x} = 1$:
$$\frac{\partial y}{\partial x} = \frac{\partial y}{\partial a} \cdot 1 + \frac{\partial y}{\partial b} \cdot 1$$
$$\frac{\partial y}{\partial x} = b + a = x + x = 2x$$

Now let's trace our program's execution:
1. Initialize $x.\text{grad} = 0$. Seed output $y.\text{grad} = 1.0$.
2. Backpropagate through the multiplication:
   - Path A (w.r.t $a$): $x.\text{grad} \leftarrow x.\text{grad} + b \cdot y.\text{grad} = x$
   - Path B (w.r.t $b$):
     - **If we overwrite**: $x.\text{grad} \leftarrow a \cdot y.\text{grad} = x$. (Final output: $x$) **[INCORRECT]**
     - **If we accumulate**: $x.\text{grad} \leftarrow x.\text{grad} + a \cdot y.\text{grad} = x + x = 2x$. (Final output: $2x$) **[CORRECT]**

Thus, gradient accumulation via `+=` is mathematically required for general multivariate autograd.

---

## 4. Topological Sort Mechanics

Topological sorting arranges the computational graph nodes in a linear sequence such that for every directed edge $u \to v$, node $u$ comes before $v$ in the ordering. In reverse-mode AD, this ensures that the gradient of a child node is fully computed and accumulated before we step back to its parents.

### DFS Stack Trace Example
Let's trace the DFS search on the graph $o = n.\text{tanh}()$ where $n = x_1 \cdot w_1 + x_2 \cdot w_2 + b$.

```
Graph:
x1 -> x1*w1 \
w1 -> /      \
              + -> n -> o (tanh)
x2 -> x2*w2 / /
w2 -> /      /
b --------->/
```

1. **DFS starts at `o`**
   - Mark `o` as visited.
   - Go to parent `n`.
2. **Visit `n`**
   - Mark `n` as visited.
   - Go to parent `x1w1x2w2` (sum of products).
3. **Visit `x1w1x2w2`**
   - Mark `x1w1x2w2` as visited.
   - Go to parent `x1w1`.
4. **Visit `x1w1`**
   - Mark `x1w1` as visited.
   - Go to parent `x1`.
5. **Visit `x1`**
   - Mark `x1` as visited.
   - `x1` has no parents. Add `x1` to `topo` list.
   - Backtrack to `x1w1`. Go to parent `w1`.
6. **Visit `w1`**
   - Mark `w1` as visited.
   - `w1` has no parents. Add `w1` to `topo` list.
   - Backtrack to `x1w1`. Add `x1w1` to `topo` list.
7. **Backtrack to `x1w1x2w2`**. Go to parent `x2w2`...
   - (Continues similarly for $x_2$ and $w_2$, adding them to `topo`).
8. **Backtrack to `n`**. Go to parent `b`.
9. **Visit `b`**
   - Mark `b` as visited.
   - Add `b` to `topo`.
10. **Add `n` to `topo`**.
11. **Add `o` to `topo`**.

**Resulting `topo` list**:
`[x1, w1, x1w1, x2, w2, x2w2, x1w1x2w2, b, n, o]`

**Reversed list for backpropagation**:
`[o, n, b, x1w1x2w2, x2w2, w2, x2, x1w1, w1, x1]`

Gradients will flow precisely in this order.

---

## 5. Neural Network Architecture & Backpropagation Flow

Here is a detailed representation of gradient flow through a single neuron:

```mermaid
graph TD
    subgraph Forward Pass
        x1((x1)) -->|* w1| p1(x1*w1)
        w1((w1)) -->|* x1| p1
        x2((x2)) -->|* w2| p2(x2*w2)
        w2((w2)) -->|* x2| p2
        p1 -->|+| sum(x1*w1 + x2*w2)
        p2 -->|+| sum
        sum -->|+| n(n = sum + b)
        b((b)) -->|+| n
        n -->|tanh| o(o)
    end

    subgraph Backward Pass
        do[do = 1.0] -->|1 - o^2| dn[dn = do * local]
        dn -->|1.0| db[db = dn]
        dn -->|1.0| dsum[dsum = dn]
        dsum -->|1.0| dp1[dp1 = dsum]
        dsum -->|1.0| dp2[dp2 = dsum]
        dp1 -->|w1| dx1[dx1 = dp1 * w1]
        dp1 -->|x1| dw1[dw1 = dp1 * x1]
        dp2 -->|w2| dx2[dx2 = dp2 * w2]
        dp2 -->|x2| dw2[dw2 = dp2 * x2]
    end

    style o fill:#f9f,stroke:#333,stroke-width:2px
    style dx1 fill:#ffcccb,stroke:#333
    style dw1 fill:#ffcccb,stroke:#333
    style dx2 fill:#ffcccb,stroke:#333
    style dw2 fill:#ffcccb,stroke:#333
    style db fill:#ffcccb,stroke:#333
```

---

## 6. Stochastic Gradient Descent & The Optimization Loop

Training a neural network is an iterative process of adjusting network parameters to minimize a loss function.

```mermaid
sequenceDiagram
    participant D as Dataset
    participant M as Model (MLP)
    participant L as Loss Function
    participant O as SGD Optimizer

    loop Epochs
        D->>M: Forward Pass (Inputs)
        M->>L: Predictions (ypred) & Targets (ygt)
        Note over L: Compute MSE Loss
        L->>M: Backward Pass (loss.backward)
        Note over M: Accumulate Gradients for parameters
        O->>M: Zero Gradients (grad = 0.0) prior to pass
        O->>M: Parameter update (SGD Step)
    end
```

### Why we Zero Gradients
Since `micrograd` uses accumulation (`+=`), if we do not reset the gradients to `0.0` at the beginning of each training step, the gradients computed in epoch $t$ will be added to the gradients of epoch $t-1$. This leads to exploding gradients and optimization failure.

```python
# Standard PyTorch & micrograd training loop pattern
for epoch in range(epochs):
    # 1. Forward pass
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    
    # 2. Zero gradients
    for p in model.parameters():
        p.grad = 0.0
        
    # 3. Backward pass
    loss.backward()
    
    # 4. SGD Step
    for p in model.parameters():
        p.data -= learning_rate * p.grad
```
