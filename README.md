# Neural Networks — Quick Notes

A clean, corrected write-up of handwritten neural network notes — covering 8 core architectures with key points, formulas, and diagrams.

> Originally handwritten notes, redrawn here with corrected terminology (e.g. "Perception" → **Perceptron**, "ARto Encoder" → **Auto Encoder**, "Long/Short term memory" → **Long Short-Term Memory**).

---

## Table of Contents

1. [Perceptron (P)](#1-perceptron-p)
2. [Feed Forward Network (FF)](#2-feed-forward-network-ff)
3. [Radial Basis Function Network (RBF)](#3-radial-basis-function-network-rbf)
4. [Recurrent Neural Network (RNN)](#4-recurrent-neural-network-rnn)
5. [Deep Feed Forward Network (DFF)](#5-deep-feed-forward-network-dff)
6. [Long Short-Term Memory (LSTM)](#6-long-short-term-memory-lstm)
7. [Auto Encoder (AE)](#7-auto-encoder-ae)
8. [Sparse Auto Encoder (SAE)](#8-sparse-auto-encoder-sae)
9. [Other Diagrams (Unlabelled Sketches)](#other-diagrams-in-the-notebook-unlabelled-sketches)
10. [Summary Table](#quick-summary-table)

---

## 1. Perceptron (P)

The simplest neural network unit — a single artificial neuron. It takes multiple inputs, multiplies them by weights, sums them with a bias, and passes the result through an activation (step) function to give one output. It is the building block of all later networks.

<img src="images/perceptron.png" width="420">

**Key Points**
- Single layer, single neuron — no hidden layer.
- Used only for linearly separable problems (e.g. AND, OR — not XOR).
- Learns by adjusting weights to minimise classification error (Perceptron Learning Rule).
- Activation: usually a step / sign function for binary classification.

**Formula**
```
Output:        y = f( Σ(wi·xi) + b )
Weight update:  wi(new) = wi(old) + η (t − y) xi
```
where `xi` = inputs, `wi` = weights, `b` = bias, `f` = activation function, `η` = learning rate, `t` = target output.

---

## 2. Feed Forward Network (FF)

Information moves in only one direction — input → hidden layer(s) → output — with no loops or cycles. Each neuron's output feeds only into the next layer.

<img src="images/feed_forward.png" width="460">

**Key Points**
- Has at least one hidden layer between input and output.
- No feedback connections (unlike RNN).
- Trained using backpropagation + gradient descent.
- Good for pattern recognition and classification tasks.

**Formula**
```
Hidden layer:  h = f(W1·x + b1)
Output layer:  y = f(W2·h + b2)
```

---

## 3. Radial Basis Function Network (RBF)

> Correction: written as "Radial Basis Network (RBF)" in the original notes — full name is **Radial Basis Function Network**.

Similar in shape to a Feed Forward network, but the hidden-layer neurons use a radial basis (typically Gaussian) activation function instead of a sigmoid/step function. The output depends on the distance between the input and a centre point.

<img src="images/rbf.png" width="460">

**Key Points**
- One hidden layer using radial basis functions (commonly Gaussian).
- Often used for function approximation, interpolation, and time-series prediction.
- Faster to train than standard FF nets because only the output layer weights need full optimisation (centres can be set via clustering, e.g. k-means).

**Formula**
```
Gaussian RBF:  φ(x) = exp( −‖x − c‖² / 2σ² )
Output:        y = Σ wi·φi(x)
```
where `c` = centre of the basis function, `σ` = spread (width), `wi` = output weights.

---

## 4. Recurrent Neural Network (RNN)

> Correction: written as "Recurrent Netral Network" — corrected to **Recurrent Neural Network**.

Unlike feed-forward nets, RNNs have connections that loop back — the output of a layer is fed back as input to itself/previous layers. This gives the network a form of memory, useful for sequential data.

<img src="images/rnn.png" width="540">

**Key Points**
- Has recurrent (feedback) connections — hidden state carries information across time steps.
- Used for sequence data: text, speech, time series.
- Trained with Backpropagation Through Time (BPTT).
- Suffers from vanishing/exploding gradients on long sequences — solved by LSTM/GRU.

**Formula**
```
Hidden state:  ht = f(Wx·xt + Wh·ht−1 + b)
Output:        yt = g(Wy·ht + by)
```

---

## 5. Deep Feed Forward Network (DFF)

A Feed Forward network with more than one hidden layer ("deep" = many layers). Each additional layer lets the network learn more abstract / complex features.

<img src="images/deep_feed_forward.png" width="460">

**Key Points**
- Multiple stacked hidden layers between input and output.
- Same feed-forward, no-loop principle as FF, just deeper.
- More capacity to model complex, non-linear relationships, but needs more data and is more prone to overfitting.
- Backpropagation works layer by layer using the chain rule.

**Formula**
```
For layer l:  h(l) = f( W(l)·h(l−1) + b(l) ),   h(0) = x
```

---

## 6. Long Short-Term Memory (LSTM)

> Correction: "Long/Short term memory" → the network is called **Long Short-Term Memory** (a single name, not "long OR short").

A special type of RNN designed to remember information for long periods. It uses gates (input, forget, output) controlled by a memory cell to decide what to keep, discard, and output, solving RNN's vanishing-gradient problem.

<img src="images/lstm.png" width="540">

**Key Points**
- Has a memory cell (`Ct`) plus three gates: Forget, Input, Output.
- Solves the vanishing gradient problem of plain RNNs over long sequences.
- Widely used for language modelling, translation, speech recognition, time-series forecasting.

**Formulas**
```
Forget gate:  ft = σ(Wf·[ht−1, xt] + bf)
Input gate:   it = σ(Wi·[ht−1, xt] + bi)
Output gate:  ot = σ(Wo·[ht−1, xt] + bo)
Cell state:   Ct = ft⊙Ct−1 + it⊙tanh(Wc·[ht−1, xt] + bc)
Hidden state: ht = ot ⊙ tanh(Ct)
```

---

## 7. Auto Encoder (AE)

> Correction: top of the diagram reads "ARto Encoder" — corrected to **Auto Encoder**.

An unsupervised network trained to reconstruct its own input. It compresses the input into a smaller "bottleneck" (encoding) and then reconstructs it back (decoding). Used for dimensionality reduction, denoising, and feature learning.

<img src="images/autoencoder.png" width="420">

**Key Points**
- Symmetric structure: Encoder → bottleneck (latent layer) → Decoder.
- Output layer has the same size as the input layer (it tries to recreate the input).
- Loss = reconstruction error between input and output.
- Used for compression, denoising, anomaly detection, pre-training.

**Formula**
```
Encoder:  z = f(Wenc·x + benc)
Decoder:  x̂ = g(Wdec·z + bdec)
Loss:     L = ‖x − x̂‖²
```

---

## 8. Sparse Auto Encoder (SAE)

A variant of the autoencoder where a sparsity constraint is added on the hidden (latent) layer, forcing most neurons to stay inactive (close to 0) for any given input. This pushes the network to learn more meaningful, distinct features instead of just copying the input.

<img src="images/sparse_autoencoder.png" width="420">

**Key Points**
- Same encoder–decoder structure as a normal AE.
- Extra sparsity penalty added to the loss function so only a few hidden neurons fire at a time.
- Useful for learning interpretable, distinct features even with a hidden layer larger than the input.

**Formula**
```
L = ‖x − x̂‖²  +  λ · Σ KL(ρ ‖ ρ̂j)
```
where `λ` = sparsity weight, `ρ` = target (small) average activation, `ρ̂j` = actual average activation of hidden neuron j, `KL` = Kullback–Leibler divergence (sparsity penalty).

---

## Other Diagrams in the Notebook (Unlabelled Sketches)

> ⚠️ These diagrams had no text labels in the original notebook, so the names below are my best identification — based on the shapes — going by the well-known "Neural Network Zoo" chart these sketches closely resemble. Double-check against your lecture source before citing.

### Likely: Markov Chain / Hopfield Network / Boltzmann Machine

All three look the same in style: every node connected to every other node, arranged in a circle.

<img src="images/zoo_fully_connected.png" width="320">

- **Markov Chain (MC):** every state connects to every other state with a transition probability; not technically a neural net, used to model probabilistic transitions.
- **Hopfield Network (HN):** fully-connected, symmetric weights, used as associative/content-addressable memory; converges to a stable, energy-minimising state.
- **Boltzmann Machine (BM):** like a Hopfield network but stochastic (probabilistic units), with visible and hidden units, used for unsupervised learning of a probability distribution.

### Likely: Restricted Boltzmann Machine (RBM) and Deep Belief Network (DBN)

<img src="images/zoo_rbm_dbn.png" width="380">

- **Restricted Boltzmann Machine (RBM):** like a Boltzmann Machine but connections only go between the visible and hidden layer (no connections within a layer) — "restricted".
- **Deep Belief Network (DBN):** a stack of RBMs, where the hidden layer of one RBM becomes the visible layer of the next.

### Likely: Deep Convolutional Network (DCN)

<img src="images/zoo_deep_conv.png" width="540">

The large, densely-connected multi-layer diagram resembles a Deep Convolutional Network — many stacked layers used mainly for image data, extracting features through convolution + pooling layers before a final classification layer.

### Likely: Extreme Learning Machine (ELM) / Liquid State Machine (LSM)

<img src="images/zoo_sparse_net.png" width="340">

The small 3-input, multi-hidden-node, 1-output diagram with random-looking sparse connections matches networks such as the Extreme Learning Machine (a feed-forward net where hidden-layer weights are fixed/random and only the output weights are trained) or a Liquid State Machine (a type of spiking, reservoir-based network).

---

## Quick Summary Table

| Network | Structure | Key Use |
|---|---|---|
| Perceptron (P) | 1 neuron, no hidden layer | Linear binary classification |
| Feed Forward (FF) | Input → 1 hidden layer → Output | Basic classification/regression |
| RBF Network | 1 hidden layer, Gaussian activation | Function approximation, interpolation |
| RNN | Feedback loop across time steps | Sequential data, text, speech |
| Deep Feed Forward (DFF) | Input → many hidden layers → Output | Complex non-linear mapping |
| LSTM | RNN + memory cell + 3 gates | Long sequences, translation |
| Auto Encoder (AE) | Encoder → bottleneck → Decoder | Compression, denoising |
| Sparse AE (SAE) | AE + sparsity penalty on hidden layer | Sparse, interpretable features |

---

### 📁 Repo structure
```
.
├── README.md
└── images/
    ├── perceptron.png
    ├── feed_forward.png
    ├── rbf.png
    ├── rnn.png
    ├── deep_feed_forward.png
    ├── lstm.png
    ├── autoencoder.png
    ├── sparse_autoencoder.png
    ├── zoo_fully_connected.png
    ├── zoo_rbm_dbn.png
    ├── zoo_deep_conv.png
    └── zoo_sparse_net.png
```

⭐ If these notes helped you, consider starring the repo!
