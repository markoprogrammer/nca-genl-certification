# Transformers & Large Language Models
**NCA-GENL Study Guide - Module 2**

---

## 📚 Table of Contents
1. [Transformer Architecture](#transformer-architecture)
2. [Attention Mechanisms](#attention-mechanisms)
3. [Tokenization & Embeddings](#tokenization--embeddings)
4. [LLM Architectures](#llm-architectures)
5. [Pre-training & Fine-tuning](#pre-training--fine-tuning)
6. [Practice Questions](#practice-questions)

---

## 1. Transformer Architecture

### The Revolution: "Attention Is All You Need" (2017)

**Key Innovation**: Replaced recurrent layers with attention mechanisms
- **Parallel processing** (vs sequential in RNNs)
- **Better long-range dependencies**
- **Scalable to massive models**

### Core Components

```
Input → Embedding → Positional Encoding → 
  Encoder/Decoder Blocks → Output
```

### Encoder-Decoder Architecture (Original Transformer)

#### **Encoder** (Processes input)
```
Input Embedding + Positional Encoding
  ↓
Multi-Head Self-Attention
  ↓
Add & Normalize (Residual Connection)
  ↓
Feed-Forward Network
  ↓
Add & Normalize
  ↓
[Repeat N times]
```

**Purpose**: Understand input context

#### **Decoder** (Generates output)
```
Output Embedding + Positional Encoding
  ↓
Masked Multi-Head Self-Attention
  ↓
Add & Normalize
  ↓
Cross-Attention (attends to encoder output)
  ↓
Add & Normalize
  ↓
Feed-Forward Network
  ↓
Add & Normalize
  ↓
[Repeat N times]
  ↓
Linear + Softmax → Output Probabilities
```

**Purpose**: Generate output sequence

### Key Architectural Features

#### **1. Residual Connections (Skip Connections)**
```python
output = LayerNorm(x + Sublayer(x))
```
- **Benefits**: 
  - Helps gradient flow in deep networks
  - Allows training very deep models
  - Prevents vanishing gradients

#### **2. Layer Normalization**
```python
# Normalize across features
normalized = (x - mean) / std
output = γ × normalized + β
```
- **Why not Batch Norm**: Works better with variable-length sequences
- **Applied**: After each sub-layer

#### **3. Feed-Forward Networks**
```python
FFN(x) = ReLU(xW1 + b1)W2 + b2
# Or with GELU in modern transformers:
FFN(x) = GELU(xW1 + b1)W2 + b2
```
- **Structure**: Two linear layers with activation
- **Dimension**: Usually 4× the model dimension
- **Applied**: Independently to each position

#### **4. Positional Encoding**
Since transformers process all tokens in parallel, they need position information:

```python
# Sinusoidal positional encoding
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Alternatives**:
- **Learned positional embeddings** (used in BERT, GPT)
- **Relative positional encodings** (T5, Transformer-XL)
- **Rotary Position Embeddings (RoPE)** (LLaMA, GPT-NeoX)
- **ALiBi** (Attention with Linear Biases)

---

## 2. Attention Mechanisms

### Self-Attention: The Core Innovation

**Intuition**: Each token attends to all other tokens to understand context

### Scaled Dot-Product Attention

```python
Attention(Q, K, V) = softmax(QK^T / √dk) × V

Where:
Q = Query (what we're looking for)
K = Key (what we have to match against)
V = Value (what we return)
dk = dimension of keys (scaling factor)
```

**Step by step**:
1. **Compute scores**: QK^T (how much each token relates to others)
2. **Scale**: Divide by √dk (prevents large values)
3. **Softmax**: Convert to probabilities
4. **Weighted sum**: Multiply by V

**Why scaling?**: Large dot products → large softmax gradients → unstable training

### Multi-Head Attention

Instead of single attention, use multiple attention "heads" in parallel:

```python
MultiHead(Q, K, V) = Concat(head1, ..., headh)WO

Where each head:
headi = Attention(QWiQ, KWiK, VWiV)
```

**Benefits**:
- **Different perspectives**: Each head learns different relationships
- **Richer representations**: Capture multiple types of dependencies
- **Typical setup**: 8-16 heads in modern models

**Example**: In "The cat sat on the mat"
- Head 1 might focus on subject-verb relationships
- Head 2 might focus on spatial relationships
- Head 3 might focus on noun-adjective pairs

### Types of Attention

#### **1. Self-Attention**
- Tokens attend to other tokens in the same sequence
- **Used in**: Encoder, decoder (masked)

#### **2. Cross-Attention**
- Decoder attends to encoder output
- **Used in**: Encoder-decoder models (T5, BART)

#### **3. Masked Self-Attention**
- Tokens can only attend to previous tokens (not future)
- **Used in**: Decoder, autoregressive models (GPT)
- **Implementation**: Set future positions to -∞ before softmax

```python
# Masking
scores = QK^T / √dk
scores = scores.masked_fill(mask == 0, -1e9)
attention = softmax(scores)
```

### Attention Patterns

What does attention learn?

**Common patterns**:
- **Positional**: Attending to adjacent tokens
- **Syntactic**: Attending to related grammatical structures
- **Semantic**: Attending to semantically related words
- **Coreference**: Linking pronouns to their referents

**Visualization**: Attention weights show what the model focuses on!

---

## 3. Tokenization & Embeddings

### Tokenization: Text → Numbers

**Challenge**: Convert variable-length text into fixed-size representations

### Tokenization Methods

#### **1. Word-Level Tokenization**
```
"Hello world!" → ["Hello", "world", "!"]
```
- **Pros**: Simple, interpretable
- **Cons**: Huge vocabulary, can't handle unknown words

#### **2. Character-Level Tokenization**
```
"Hello" → ["H", "e", "l", "l", "o"]
```
- **Pros**: Small vocabulary, handles any text
- **Cons**: Very long sequences, loses word meaning

#### **3. Subword Tokenization** ⭐ Standard for LLMs

##### **Byte-Pair Encoding (BPE)**
- Start with characters
- Iteratively merge most frequent pairs
- **Used in**: GPT-2, GPT-3, RoBERTa

```
"tokenization" → ["token", "ization"]
"unhappiness" → ["un", "happiness"]
```

##### **WordPiece**
- Similar to BPE but uses likelihood instead of frequency
- **Used in**: BERT, DistilBERT

```
"playing" → ["play", "##ing"]
```

##### **SentencePiece**
- Treats text as raw stream (no pre-tokenization)
- Language-agnostic
- **Used in**: T5, LLaMA, XLM-RoBERTa

```
"▁Hello▁world" → ["▁Hello", "▁world"]
(▁ represents space)
```

##### **Unigram Language Model**
- Probabilistic approach
- **Used in**: T5, mBART

### Special Tokens

```
[CLS] - Classification token (BERT)
[SEP] - Separator token
[PAD] - Padding token
[UNK] - Unknown token
[MASK] - Mask token (for MLM)
<BOS> - Beginning of sequence
<EOS> - End of sequence
<|endoftext|> - GPT's end token
```

### Embeddings: Tokens → Vectors

#### **Token Embeddings**
```python
# Lookup table
embedding = embedding_matrix[token_id]
# Shape: [vocab_size, embedding_dim]
```

**Typical dimensions**: 768 (BERT-base), 1024 (BERT-large), 4096 (GPT-3), 8192 (LLaMA-2 70B)

#### **Positional Embeddings**
```python
# Add position information
final_embedding = token_embedding + positional_embedding
```

#### **Segment Embeddings** (BERT)
```python
# Distinguish between sentence A and B
final_embedding = token_emb + position_emb + segment_emb
```

### Vocabulary Size

**Typical sizes**:
- BERT: ~30,000 tokens
- GPT-2: ~50,000 tokens
- GPT-3: ~50,000 tokens
- LLaMA: ~32,000 tokens
- GPT-4: ~100,000 tokens (estimated)

**Tradeoff**:
- Larger vocab → shorter sequences, more parameters
- Smaller vocab → longer sequences, better rare word handling

---

## 4. LLM Architectures

### Three Main Paradigms

#### **1. Encoder-Only (BERT-style)**
```
Input → Encoder → Contextualized Representations
```

**Characteristics**:
- Bidirectional context (sees full input)
- Good for understanding tasks
- **Not** autoregressive

**Use Cases**:
- Text classification
- Named entity recognition
- Question answering (extractive)
- Sentence similarity

**Examples**:
- **BERT** (Bidirectional Encoder Representations from Transformers)
- **RoBERTa** (Robustly Optimized BERT)
- **DeBERTa** (Decoding-enhanced BERT)
- **ELECTRA**

#### **2. Decoder-Only (GPT-style)** ⭐ Most Popular for LLMs
```
Input → Decoder (masked attention) → Next Token
```

**Characteristics**:
- Unidirectional (causal/autoregressive)
- Generates text left-to-right
- Can only see previous tokens

**Use Cases**:
- Text generation
- Completion
- Chatbots
- Code generation
- Creative writing

**Examples**:
- **GPT** series (GPT-2, GPT-3, GPT-4)
- **LLaMA** (1, 2, 3)
- **Mistral**
- **Claude**
- **PaLM**
- **Gemini**

#### **3. Encoder-Decoder (T5-style)**
```
Input → Encoder → Decoder → Output
```

**Characteristics**:
- Full transformer architecture
- Encoder: bidirectional
- Decoder: autoregressive
- Good for sequence-to-sequence tasks

**Use Cases**:
- Translation
- Summarization
- Question answering (generative)
- Text-to-text tasks

**Examples**:
- **T5** (Text-to-Text Transfer Transformer)
- **BART** (Bidirectional and Auto-Regressive Transformers)
- **mT5** (Multilingual T5)
- **FLAN-T5**

### Major LLM Families

#### **GPT (Generative Pre-trained Transformer)**

**GPT-2** (2019)
- 1.5B parameters
- Decoder-only
- Trained on WebText

**GPT-3** (2020)
- 175B parameters
- Few-shot learning capabilities
- Trained on ~500B tokens

**GPT-4** (2023)
- Multimodal (text + images)
- Significantly larger (size not disclosed)
- Better reasoning and safety

**Key Features**:
- Autoregressive generation
- Next token prediction objective
- Strong few-shot learning

#### **BERT (Bidirectional Encoder Representations from Transformers)**

**BERT-base**: 110M parameters, 12 layers, 768 hidden
**BERT-large**: 340M parameters, 24 layers, 1024 hidden

**Training Objectives**:
1. **Masked Language Modeling (MLM)**: Predict masked tokens
2. **Next Sentence Prediction (NSP)**: Predict if sentence B follows A

**Variants**:
- **RoBERTa**: Removed NSP, trained longer
- **ALBERT**: Parameter sharing, factorized embeddings
- **DeBERTa**: Disentangled attention

#### **LLaMA (Large Language Model Meta AI)**

**LLaMA 1** (2023)
- 7B, 13B, 33B, 65B parameter models
- Trained on 1.4T tokens
- Open weights

**LLaMA 2** (2023)
- 7B, 13B, 70B parameters
- Trained on 2T tokens
- Commercial use allowed
- Chat-tuned versions available

**LLaMA 3** (2024)
- 8B, 70B, 405B parameters
- Improved performance
- Better multilingual support

**Key Features**:
- RoPE (Rotary Position Embeddings)
- SwiGLU activation
- RMSNorm instead of LayerNorm
- Grouped-query attention (GQA)

#### **T5 (Text-to-Text Transfer Transformer)**

**Sizes**: Small (60M), Base (220M), Large (770M), XL (3B), XXL (11B)

**Key Innovation**: Everything is text-to-text
```
Translation: "translate English to German: Hello" → "Hallo"
Classification: "sentiment: I love this!" → "positive"
Summarization: "summarize: [long text]" → "[summary]"
```

**Training**: Span corruption (mask spans, predict them)

#### **Mistral**

**Mistral 7B** (2023)
- 7B parameters
- Outperforms LLaMA 2 13B
- Sliding window attention
- Grouped-query attention

**Mixtral 8x7B** (2024)
- Mixture of Experts (MoE)
- 8 experts, 2 active per token
- 47B total parameters, 13B active

---

## 5. Pre-training & Fine-tuning

### Pre-training: Learning General Knowledge

**Goal**: Learn general language understanding from massive unlabeled data

#### **Pre-training Objectives**

##### **1. Causal Language Modeling (CLM)** - GPT
```
Input:  "The cat sat on the"
Target: "cat sat on the mat"
```
- Predict next token
- Autoregressive
- **Used by**: GPT, LLaMA, Mistral

##### **2. Masked Language Modeling (MLM)** - BERT
```
Input:  "The [MASK] sat on the mat"
Target: "cat"
```
- Predict masked tokens
- Bidirectional context
- **Used by**: BERT, RoBERTa

##### **3. Span Corruption** - T5
```
Input:  "The <X> on the <Y>"
Target: "<X> cat sat <Y> mat"
```
- Mask spans of tokens
- Predict spans
- **Used by**: T5, UL2

##### **4. Prefix Language Modeling**
```
Input:  "The cat sat" (bidirectional)
Target: "on the mat" (autoregressive)
```
- Hybrid approach
- **Used by**: UniLM, GLM

#### **Pre-training Data**

**Common Datasets**:
- **Common Crawl**: Web scrape (~1 trillion tokens)
- **C4** (Colossal Clean Crawled Corpus): Cleaned Common Crawl
- **The Pile**: 800GB diverse dataset
- **RedPajama**: Open reproduction of LLaMA training data
- **Books**: BookCorpus, Books3
- **Wikipedia**: High-quality text
- **Code**: GitHub, StackOverflow

**Data Mixture** (typical):
- 70% Web data
- 15% Books
- 10% Code
- 5% Scientific papers, Wikipedia

**Compute Requirements**:
- GPT-3: ~3,640 petaflop-days
- LLaMA 65B: ~2,048 A100 GPU-days
- **Cost**: Millions of dollars

### Fine-tuning: Specializing the Model

**Goal**: Adapt pre-trained model to specific task

#### **Full Fine-tuning**
```python
# Train all parameters on task-specific data
for param in model.parameters():
    param.requires_grad = True
```

**Pros**: Best performance
**Cons**: Expensive, requires significant data

#### **Parameter-Efficient Fine-Tuning (PEFT)**

##### **LoRA (Low-Rank Adaptation)** ⭐ Most Popular
```python
# Add small trainable matrices
W = W0 + ΔW
ΔW = BA  # B: d×r, A: r×d, r << d

# Only train B and A (1-2% of parameters)
```

**Benefits**:
- 10-100× fewer trainable parameters
- Much faster training
- Multiple adapters can share base model
- **Used extensively** in practice

##### **Prefix Tuning**
- Add trainable prefix tokens
- Keep model frozen
- **Used in**: Prompt tuning

##### **Adapter Layers**
- Insert small trainable layers
- Keep original layers frozen

#### **Instruction Tuning**

**Goal**: Make model follow instructions

**Data Format**:
```
Instruction: "Translate to French"
Input: "Hello world"
Output: "Bonjour le monde"
```

**Examples**:
- **FLAN** (Fine-tuned Language Net)
- **InstructGPT**
- **Alpaca**
- **Vicuna**

**Benefits**:
- Better zero-shot performance
- Follows user intent
- More controllable

#### **RLHF (Reinforcement Learning from Human Feedback)**

**Process**:
1. **Supervised Fine-tuning**: Train on high-quality demonstrations
2. **Reward Model Training**: Train model to predict human preferences
3. **RL Fine-tuning**: Use PPO to optimize for reward

**Used in**:
- ChatGPT
- Claude
- Gemini

**Benefits**:
- Aligns with human values
- Reduces harmful outputs
- Improves helpfulness

### Evaluation Metrics

#### **Perplexity**
```python
perplexity = exp(cross_entropy_loss)
```
- Lower is better
- Measures how "surprised" model is
- **Standard metric** for language models

#### **Task-Specific Metrics**
- **Classification**: Accuracy, F1
- **Generation**: BLEU, ROUGE, METEOR
- **Question Answering**: Exact Match, F1

#### **Benchmarks**
- **GLUE/SuperGLUE**: Language understanding
- **MMLU**: Multitask understanding (57 subjects)
- **HumanEval**: Code generation
- **TruthfulQA**: Truthfulness
- **BBH** (Big Bench Hard): Challenging tasks

---

## 6. Practice Questions

### Question 1
**What is the main advantage of transformers over RNNs?**

A) Transformers have fewer parameters  
B) Transformers can process sequences in parallel  
C) Transformers are easier to train  
D) Transformers use less memory  

<details>
<summary>Answer</summary>
<b>B) Transformers can process sequences in parallel</b>

Explanation: Unlike RNNs which process tokens sequentially, transformers process all tokens simultaneously using attention, enabling much faster training and better parallelization.
</details>

---

### Question 2
**In the attention mechanism, what is the purpose of scaling by √dk?**

A) To normalize the output  
B) To prevent vanishing gradients  
C) To prevent large dot products that cause unstable gradients  
D) To reduce computational cost  

<details>
<summary>Answer</summary>
<b>C) To prevent large dot products that cause unstable gradients</b>

Explanation: Without scaling, large dot products push softmax into regions with extremely small gradients, making training unstable.
</details>

---

### Question 3
**Which tokenization method is most commonly used in modern LLMs?**

A) Word-level tokenization  
B) Character-level tokenization  
C) Subword tokenization (BPE/SentencePiece)  
D) N-gram tokenization  

<details>
<summary>Answer</summary>
<b>C) Subword tokenization (BPE/SentencePiece)</b>

Explanation: Subword tokenization balances vocabulary size and sequence length, handles unknown words well, and is the standard for GPT, BERT, LLaMA, and most modern LLMs.
</details>

---

### Question 4
**What type of architecture does GPT use?**

A) Encoder-only  
B) Decoder-only  
C) Encoder-decoder  
D) Hybrid encoder-decoder  

<details>
<summary>Answer</summary>
<b>B) Decoder-only</b>

Explanation: GPT uses a decoder-only architecture with masked self-attention, making it autoregressive (generates text left-to-right).
</details>

---

### Question 5
**What is the pre-training objective of BERT?**

A) Next token prediction  
B) Masked language modeling and next sentence prediction  
C) Span corruption  
D) Translation  

<details>
<summary>Answer</summary>
<b>B) Masked language modeling and next sentence prediction</b>

Explanation: BERT uses MLM (predict masked tokens) and NSP (predict if sentence B follows A) as pre-training objectives.
</details>

---

### Question 6
**What does LoRA (Low-Rank Adaptation) do?**

A) Reduces model size by pruning  
B) Adds small trainable matrices while keeping base model frozen  
C) Compresses the model using quantization  
D) Removes unnecessary layers  

<details>
<summary>Answer</summary>
<b>B) Adds small trainable matrices while keeping base model frozen</b>

Explanation: LoRA adds low-rank decomposition matrices (BA) to existing weights, training only 1-2% of parameters while keeping the base model frozen.
</details>

---

### Question 7
**What is the purpose of positional encoding in transformers?**

A) To reduce model size  
B) To provide position information since attention is position-agnostic  
C) To normalize inputs  
D) To prevent overfitting  

<details>
<summary>Answer</summary>
<b>B) To provide position information since attention is position-agnostic</b>

Explanation: Since transformers process all tokens in parallel, they need explicit position information. Positional encodings add this information to token embeddings.
</details>

---

### Question 8
**Which architecture is best suited for text generation tasks?**

A) Encoder-only (BERT)  
B) Decoder-only (GPT)  
C) Encoder-decoder (T5)  
D) All are equally suitable  

<details>
<summary>Answer</summary>
<b>B) Decoder-only (GPT)</b>

Explanation: Decoder-only models with causal (masked) attention are specifically designed for autoregressive generation, making them ideal for text generation.
</details>

---

### Question 9
**What is instruction tuning?**

A) Fine-tuning on task-specific labeled data  
B) Fine-tuning on instruction-following examples  
C) Pre-training with instructions  
D) Optimizing model architecture  

<details>
<summary>Answer</summary>
<b>B) Fine-tuning on instruction-following examples</b>

Explanation: Instruction tuning trains models on diverse instruction-input-output examples, improving their ability to follow user instructions and perform zero-shot tasks.
</details>

---

### Question 10
**What is perplexity in the context of language models?**

A) The number of parameters in the model  
B) The exponential of the cross-entropy loss  
C) The training time  
D) The vocabulary size  

<details>
<summary>Answer</summary>
<b>B) The exponential of the cross-entropy loss</b>

Explanation: Perplexity = exp(cross-entropy loss). It represents the average number of choices the model is uncertain between. Lower perplexity indicates better performance.
</details>

---

## 🎯 Key Takeaways

1. **Transformer architecture**: Encoder-decoder with attention, residual connections, layer norm
2. **Attention mechanism**: Scaled dot-product, multi-head for different perspectives
3. **Three paradigms**: Encoder-only (BERT), Decoder-only (GPT), Encoder-decoder (T5)
4. **Tokenization**: Subword methods (BPE, WordPiece, SentencePiece) are standard
5. **Positional encoding**: Essential since attention is position-agnostic
6. **Pre-training objectives**: CLM (GPT), MLM (BERT), Span corruption (T5)
7. **Fine-tuning**: Full fine-tuning vs PEFT (LoRA is most popular)
8. **Instruction tuning**: Makes models follow instructions better
9. **RLHF**: Aligns models with human preferences
10. **Perplexity**: Key metric for language model evaluation

---

## 📝 Study Checklist

- [ ] Can explain transformer architecture components
- [ ] Understand how attention mechanism works (Q, K, V)
- [ ] Know the difference between encoder-only, decoder-only, encoder-decoder
- [ ] Understand tokenization methods and their tradeoffs
- [ ] Can explain positional encoding and why it's needed
- [ ] Know major LLM families (GPT, BERT, LLaMA, T5)
- [ ] Understand pre-training objectives (CLM, MLM)
- [ ] Know fine-tuning approaches (full, LoRA, instruction tuning)
- [ ] Understand RLHF process
- [ ] Can explain perplexity and other evaluation metrics

---

**Next**: Move to [03-PROMPT-ENGINEERING-ALIGNMENT.md](03-PROMPT-ENGINEERING-ALIGNMENT.md) to master prompt engineering and model alignment!

