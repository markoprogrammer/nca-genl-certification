# Machine Learning & Neural Networks Fundamentals
**NCA-GENL Study Guide - Module 1**

---

## 📚 Table of Contents
1. [Machine Learning Basics](#machine-learning-basics)
2. [Neural Networks Architecture](#neural-networks-architecture)
3. [Training Neural Networks](#training-neural-networks)
4. [Deep Learning Essentials](#deep-learning-essentials)
5. [Practice Questions](#practice-questions)

---

## 1. Machine Learning Basics

### What is Machine Learning?
Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed.

### Types of Machine Learning

#### **Supervised Learning**
- **Definition**: Learning from labeled data (input-output pairs)
- **Goal**: Learn a mapping function from inputs to outputs
- **Examples**:
  - Classification: Email spam detection, image recognition
  - Regression: House price prediction, stock forecasting
- **Common Algorithms**:
  - Linear Regression
  - Logistic Regression
  - Decision Trees
  - Random Forests
  - Support Vector Machines (SVM)
  - Neural Networks

#### **Unsupervised Learning**
- **Definition**: Learning from unlabeled data to find patterns
- **Goal**: Discover hidden structure in data
- **Examples**:
  - Clustering: Customer segmentation, document grouping
  - Dimensionality Reduction: PCA, t-SNE
  - Anomaly Detection: Fraud detection
- **Common Algorithms**:
  - K-Means Clustering
  - Hierarchical Clustering
  - DBSCAN
  - Autoencoders

#### **Reinforcement Learning**
- **Definition**: Learning through interaction with environment
- **Goal**: Maximize cumulative reward
- **Examples**:
  - Game playing (AlphaGo, Chess)
  - Robotics control
  - RLHF for LLM alignment
- **Key Concepts**:
  - Agent, Environment, State, Action, Reward
  - Policy, Value Function

#### **Self-Supervised Learning** (Important for LLMs!)
- **Definition**: Creating labels from the data itself
- **Examples**:
  - Masked Language Modeling (BERT)
  - Next Token Prediction (GPT)
  - Contrastive Learning
- **Why Important**: Most LLMs are pre-trained using self-supervised learning

### Key ML Concepts

#### **Training, Validation, Test Sets**
```
Training Set (70-80%): Used to train the model
Validation Set (10-15%): Used to tune hyperparameters
Test Set (10-15%): Used to evaluate final performance
```

#### **Overfitting vs Underfitting**
- **Underfitting**: Model is too simple, high bias
  - Symptoms: Poor performance on both training and test data
  - Solution: Increase model complexity, add features
  
- **Overfitting**: Model is too complex, high variance
  - Symptoms: Great on training, poor on test data
  - Solution: Regularization, more data, dropout, early stopping

#### **Bias-Variance Tradeoff**
- **Bias**: Error from incorrect assumptions (underfitting)
- **Variance**: Error from sensitivity to training data (overfitting)
- **Goal**: Find the sweet spot that minimizes total error

---

## 2. Neural Networks Architecture

### The Perceptron (Single Neuron)

```
Input → Weights → Sum → Activation → Output

Mathematically:
output = activation(Σ(wi × xi) + bias)
```

**Components**:
- **Inputs (x)**: Features from data
- **Weights (w)**: Learned parameters
- **Bias (b)**: Offset term
- **Activation Function**: Introduces non-linearity

### Multi-Layer Neural Network

```
Input Layer → Hidden Layer(s) → Output Layer
```

**Layers**:
1. **Input Layer**: Receives raw data
2. **Hidden Layers**: Extract features and patterns
3. **Output Layer**: Produces final prediction

**Key Terms**:
- **Neurons/Units**: Individual computational nodes
- **Connections**: Links between neurons with weights
- **Depth**: Number of hidden layers
- **Width**: Number of neurons per layer

### Activation Functions

Activation functions introduce non-linearity, allowing networks to learn complex patterns.

#### **ReLU (Rectified Linear Unit)** ⭐ Most Popular
```python
f(x) = max(0, x)
```
- **Pros**: Fast, avoids vanishing gradient, sparse activation
- **Cons**: Dead neurons (outputs always 0)
- **Use**: Hidden layers in most modern networks

#### **Sigmoid**
```python
f(x) = 1 / (1 + e^(-x))
```
- **Output Range**: (0, 1)
- **Pros**: Smooth gradient, interpretable as probability
- **Cons**: Vanishing gradient problem, not zero-centered
- **Use**: Binary classification output layer

#### **Tanh (Hyperbolic Tangent)**
```python
f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```
- **Output Range**: (-1, 1)
- **Pros**: Zero-centered, stronger gradients than sigmoid
- **Cons**: Still suffers from vanishing gradient
- **Use**: RNNs, hidden layers

#### **Softmax** (For Multi-Class Classification)
```python
f(xi) = e^xi / Σ(e^xj)
```
- **Output**: Probability distribution over classes
- **Use**: Multi-class classification output layer

#### **GELU (Gaussian Error Linear Unit)** (Used in Transformers!)
```python
f(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
```
- **Pros**: Smooth, better performance in transformers
- **Use**: BERT, GPT models

#### **Swish/SiLU**
```python
f(x) = x × sigmoid(x)
```
- **Pros**: Self-gated, smooth, better than ReLU in some cases
- **Use**: Modern architectures

### Forward Propagation

The process of passing input through the network to get output:

```python
# Pseudocode
def forward_pass(input_data):
    layer1_output = activation1(W1 @ input_data + b1)
    layer2_output = activation2(W2 @ layer1_output + b2)
    final_output = activation3(W3 @ layer2_output + b3)
    return final_output
```

---

## 3. Training Neural Networks

### Loss Functions

Loss functions measure how wrong the model's predictions are.

#### **Mean Squared Error (MSE)** - Regression
```python
MSE = (1/n) × Σ(yi - ŷi)²
```
- **Use**: Regression problems
- **Sensitive to outliers**

#### **Cross-Entropy Loss** - Classification
```python
# Binary Cross-Entropy
BCE = -[y×log(ŷ) + (1-y)×log(1-ŷ)]

# Categorical Cross-Entropy
CCE = -Σ(yi × log(ŷi))
```
- **Use**: Classification problems
- **Penalizes confident wrong predictions heavily**

#### **Perplexity** (Important for LLMs!)
```python
Perplexity = exp(cross_entropy_loss)
```
- **Use**: Evaluating language models
- **Lower is better**
- **Interpretation**: Average number of choices the model is confused between

### Gradient Descent

The optimization algorithm that updates weights to minimize loss.

#### **Batch Gradient Descent**
```python
# Update using entire dataset
for epoch in epochs:
    gradients = compute_gradients(all_data)
    weights = weights - learning_rate × gradients
```
- **Pros**: Stable convergence
- **Cons**: Slow for large datasets

#### **Stochastic Gradient Descent (SGD)**
```python
# Update using one sample at a time
for epoch in epochs:
    for sample in dataset:
        gradients = compute_gradients(sample)
        weights = weights - learning_rate × gradients
```
- **Pros**: Fast, can escape local minima
- **Cons**: Noisy updates, unstable

#### **Mini-Batch Gradient Descent** ⭐ Most Common
```python
# Update using small batches
for epoch in epochs:
    for batch in batches:
        gradients = compute_gradients(batch)
        weights = weights - learning_rate × gradients
```
- **Pros**: Balance between speed and stability
- **Typical batch sizes**: 32, 64, 128, 256

### Backpropagation

The algorithm for computing gradients efficiently using the chain rule.

**Steps**:
1. **Forward Pass**: Compute predictions
2. **Compute Loss**: Calculate error
3. **Backward Pass**: Compute gradients layer by layer (from output to input)
4. **Update Weights**: Apply gradient descent

**Chain Rule**:
```
∂Loss/∂W1 = ∂Loss/∂output × ∂output/∂W1
```

### Optimizers

Advanced gradient descent variants that adapt learning rates.

#### **SGD with Momentum**
```python
velocity = momentum × velocity - learning_rate × gradient
weights = weights + velocity
```
- **Helps**: Accelerate convergence, escape local minima
- **Typical momentum**: 0.9

#### **Adam (Adaptive Moment Estimation)** ⭐ Most Popular
```python
# Combines momentum + adaptive learning rates
m = β1 × m + (1-β1) × gradient  # First moment
v = β2 × v + (1-β2) × gradient²  # Second moment
weights = weights - lr × m / (√v + ε)
```
- **Pros**: Fast convergence, works well out-of-the-box
- **Default choice** for most deep learning
- **Typical values**: β1=0.9, β2=0.999, lr=0.001

#### **AdamW** (Used in Transformers!)
- Adam with decoupled weight decay
- Better generalization than Adam
- **Standard for training LLMs**

### Learning Rate

The step size for weight updates.

**Challenges**:
- Too high → Divergence, unstable training
- Too low → Slow convergence, stuck in local minima

**Learning Rate Schedules**:
1. **Constant**: Same LR throughout
2. **Step Decay**: Reduce LR every N epochs
3. **Exponential Decay**: LR × decay_rate^epoch
4. **Cosine Annealing**: Smooth decrease following cosine curve
5. **Warmup**: Start low, increase, then decay (common in transformers)

### Regularization Techniques

Methods to prevent overfitting.

#### **L1 Regularization (Lasso)**
```python
Loss = Original_Loss + λ × Σ|wi|
```
- **Effect**: Sparse weights (many become 0)
- **Use**: Feature selection

#### **L2 Regularization (Ridge)** ⭐ More Common
```python
Loss = Original_Loss + λ × Σ(wi²)
```
- **Effect**: Small weights, smooth model
- **Use**: General regularization

#### **Dropout**
```python
# Randomly set neurons to 0 during training
def dropout(layer_output, drop_rate=0.5):
    mask = random_binary_mask(drop_rate)
    return layer_output × mask / (1 - drop_rate)
```
- **Effect**: Prevents co-adaptation of neurons
- **Typical rates**: 0.2-0.5
- **Only during training**, turned off during inference

#### **Early Stopping**
- Monitor validation loss
- Stop training when validation loss stops improving
- Prevents overfitting to training data

#### **Batch Normalization**
```python
# Normalize layer inputs
output = γ × (x - μ) / σ + β
```
- **Benefits**: Faster training, regularization effect, less sensitive to initialization
- **Use**: After linear layers, before activation

#### **Layer Normalization** (Used in Transformers!)
- Normalize across features instead of batch
- **Better for variable-length sequences**
- **Standard in transformer models**

---

## 4. Deep Learning Essentials

### Why Deep Learning?

**Advantages**:
- Automatic feature extraction
- Scales with data
- State-of-the-art performance on complex tasks

**Requirements**:
- Large datasets
- Significant compute (GPUs)
- Careful hyperparameter tuning

### Convolutional Neural Networks (CNNs)

**Purpose**: Process grid-like data (images)

**Key Operations**:
1. **Convolution**: Apply filters to extract features
2. **Pooling**: Downsample to reduce dimensions
3. **Fully Connected**: Final classification layers

**Applications**:
- Image classification
- Object detection
- Vision transformers (ViT)

### Recurrent Neural Networks (RNNs)

**Purpose**: Process sequential data

**Key Feature**: Hidden state carries information across time steps

**Variants**:
- **LSTM (Long Short-Term Memory)**: Handles long-term dependencies
- **GRU (Gated Recurrent Unit)**: Simpler than LSTM

**Limitations**:
- Sequential processing (slow)
- Still struggles with very long sequences
- **Largely replaced by Transformers for NLP**

### Attention Mechanism (Foundation of Transformers!)

**Key Idea**: Focus on relevant parts of input

```
Attention(Q, K, V) = softmax(QK^T / √dk) × V

Q = Query (what we're looking for)
K = Key (what we have)
V = Value (what we return)
```

**Benefits**:
- Parallel processing
- Handles long-range dependencies
- Interpretable (attention weights show what model focuses on)

**This is the foundation of all modern LLMs!**

### Transfer Learning

**Concept**: Use pre-trained model as starting point

**Approaches**:
1. **Feature Extraction**: Freeze pre-trained layers, train only final layers
2. **Fine-Tuning**: Unfreeze and train all layers with small learning rate

**Why Important for LLMs**:
- Pre-training is expensive (millions of dollars)
- Fine-tuning is affordable (thousands of dollars)
- **Standard approach**: Pre-train on large corpus, fine-tune for specific task

### Common Issues & Solutions

#### **Vanishing Gradients**
- **Problem**: Gradients become very small in deep networks
- **Solutions**: ReLU, skip connections, batch normalization, better initialization

#### **Exploding Gradients**
- **Problem**: Gradients become very large
- **Solutions**: Gradient clipping, proper initialization, batch normalization

#### **Dead Neurons**
- **Problem**: ReLU neurons output 0 for all inputs
- **Solutions**: Leaky ReLU, proper initialization, lower learning rate

---

## 5. Practice Questions

### Question 1
**What is the main advantage of ReLU over sigmoid activation?**

A) ReLU outputs probabilities  
B) ReLU avoids vanishing gradient problem  
C) ReLU is differentiable everywhere  
D) ReLU outputs are always between 0 and 1  

<details>
<summary>Answer</summary>
<b>B) ReLU avoids vanishing gradient problem</b>

Explanation: ReLU has a gradient of 1 for positive inputs, preventing vanishing gradients. Sigmoid has very small gradients for large positive/negative inputs, causing vanishing gradients in deep networks.
</details>

---

### Question 2
**Which loss function is most appropriate for multi-class classification?**

A) Mean Squared Error  
B) Binary Cross-Entropy  
C) Categorical Cross-Entropy  
D) Hinge Loss  

<details>
<summary>Answer</summary>
<b>C) Categorical Cross-Entropy</b>

Explanation: Categorical cross-entropy is designed for multi-class classification with softmax output. Binary cross-entropy is for binary classification, MSE is for regression.
</details>

---

### Question 3
**What does dropout do during training?**

A) Removes entire layers from the network  
B) Randomly sets some neuron outputs to zero  
C) Reduces the learning rate  
D) Removes outliers from training data  

<details>
<summary>Answer</summary>
<b>B) Randomly sets some neuron outputs to zero</b>

Explanation: Dropout randomly deactivates neurons during training to prevent overfitting by reducing co-adaptation between neurons.
</details>

---

### Question 4
**Which optimizer is most commonly used for training transformers?**

A) SGD  
B) RMSprop  
C) AdamW  
D) Adagrad  

<details>
<summary>Answer</summary>
<b>C) AdamW</b>

Explanation: AdamW (Adam with decoupled weight decay) is the standard optimizer for training transformer models and LLMs.
</details>

---

### Question 5
**What is the purpose of batch normalization?**

A) To increase batch size  
B) To normalize input data before training  
C) To normalize layer inputs during training  
D) To normalize the loss function  

<details>
<summary>Answer</summary>
<b>C) To normalize layer inputs during training</b>

Explanation: Batch normalization normalizes the inputs to each layer, leading to faster training and acting as a regularizer.
</details>

---

### Question 6
**In the context of LLMs, what is perplexity?**

A) A measure of model size  
B) The exponential of cross-entropy loss  
C) The number of parameters  
D) The training time  

<details>
<summary>Answer</summary>
<b>B) The exponential of cross-entropy loss</b>

Explanation: Perplexity = exp(cross-entropy loss). Lower perplexity indicates better language model performance. It represents the average number of choices the model is uncertain between.
</details>

---

### Question 7
**What problem does the attention mechanism solve?**

A) Overfitting  
B) Slow training  
C) Long-range dependencies in sequences  
D) Small dataset size  

<details>
<summary>Answer</summary>
<b>C) Long-range dependencies in sequences</b>

Explanation: Attention allows models to focus on relevant parts of the input regardless of distance, solving the long-range dependency problem that RNNs struggled with.
</details>

---

### Question 8
**Which type of learning is used for pre-training most LLMs?**

A) Supervised learning  
B) Unsupervised learning  
C) Reinforcement learning  
D) Self-supervised learning  

<details>
<summary>Answer</summary>
<b>D) Self-supervised learning</b>

Explanation: LLMs are pre-trained using self-supervised learning (e.g., next token prediction), where labels are automatically generated from the data itself.
</details>

---

### Question 9
**What is the bias-variance tradeoff?**

A) Choosing between biased and unbiased datasets  
B) Balancing model complexity to minimize total error  
C) Trading off training time for accuracy  
D) Choosing between different activation functions  

<details>
<summary>Answer</summary>
<b>B) Balancing model complexity to minimize total error</b>

Explanation: The bias-variance tradeoff involves finding the right model complexity: too simple (high bias/underfitting) vs too complex (high variance/overfitting).
</details>

---

### Question 10
**Why is Layer Normalization preferred over Batch Normalization in transformers?**

A) It's faster to compute  
B) It works better with variable-length sequences  
C) It requires less memory  
D) It has fewer parameters  

<details>
<summary>Answer</summary>
<b>B) It works better with variable-length sequences</b>

Explanation: Layer normalization normalizes across features (not batch), making it more suitable for variable-length sequences common in NLP tasks.
</details>

---

## 🎯 Key Takeaways

1. **Supervised vs Unsupervised**: Know the difference and examples
2. **Self-supervised learning**: Foundation of LLM pre-training
3. **Activation functions**: ReLU for hidden layers, softmax for multi-class output
4. **Loss functions**: Cross-entropy for classification, MSE for regression
5. **Optimizers**: Adam/AdamW are standard, especially for transformers
6. **Regularization**: Dropout, L2, early stopping prevent overfitting
7. **Backpropagation**: Chain rule for computing gradients
8. **Attention mechanism**: Foundation of transformers and LLMs
9. **Transfer learning**: Pre-train then fine-tune
10. **Perplexity**: Key metric for evaluating language models

---

## 📝 Study Checklist

- [ ] Understand supervised, unsupervised, and self-supervised learning
- [ ] Can explain how a neural network makes predictions (forward pass)
- [ ] Know the purpose of different activation functions
- [ ] Understand backpropagation conceptually
- [ ] Can explain gradient descent and its variants
- [ ] Know common loss functions and when to use them
- [ ] Understand overfitting and regularization techniques
- [ ] Can explain the attention mechanism
- [ ] Understand transfer learning and fine-tuning
- [ ] Know key metrics like perplexity

---

**Next**: Move to [02-TRANSFORMERS-AND-LLMS.md](02-TRANSFORMERS-AND-LLMS.md) to learn about transformer architecture and LLM specifics!

