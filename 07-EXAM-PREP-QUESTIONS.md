# Comprehensive Exam Prep Questions
**NCA-GENL Study Guide - Module 7**

---

## 📚 Table of Contents
1. [ML/NN Fundamentals](#mlnn-fundamentals)
2. [Transformers & LLMs](#transformers--llms)
3. [Prompt Engineering & Alignment](#prompt-engineering--alignment)
4. [Data & RAG Systems](#data--rag-systems)
5. [Python & Deployment](#python--deployment)
6. [NVIDIA Tools](#nvidia-tools)
7. [Mixed Topics](#mixed-topics)

---

## 1. ML/NN Fundamentals

### Question 1
**Which activation function is most commonly used in modern deep neural networks?**

A) Sigmoid  
B) Tanh  
C) ReLU  
D) Linear  

<details>
<summary>Answer</summary>
<b>C) ReLU</b>

Explanation: ReLU (Rectified Linear Unit) is the most popular activation function for hidden layers in modern networks due to its simplicity, computational efficiency, and ability to avoid vanishing gradients.
</details>

---

### Question 2
**What is the primary purpose of backpropagation?**

A) To generate predictions  
B) To compute gradients for weight updates  
C) To normalize inputs  
D) To prevent overfitting  

<details>
<summary>Answer</summary>
<b>B) To compute gradients for weight updates</b>

Explanation: Backpropagation uses the chain rule to efficiently compute gradients of the loss with respect to each weight, enabling gradient descent optimization.
</details>

---

### Question 3
**Which optimizer is most commonly used for training transformer models?**

A) SGD  
B) RMSprop  
C) AdamW  
D) Adagrad  

<details>
<summary>Answer</summary>
<b>C) AdamW</b>

Explanation: AdamW (Adam with decoupled weight decay) is the standard optimizer for training transformers and LLMs, providing adaptive learning rates and better generalization.
</details>

---

### Question 4
**What does dropout do during training?**

A) Removes layers from the network  
B) Randomly sets some neuron outputs to zero  
C) Reduces the learning rate  
D) Removes outliers from data  

<details>
<summary>Answer</summary>
<b>B) Randomly sets some neuron outputs to zero</b>

Explanation: Dropout randomly deactivates neurons during training to prevent overfitting by reducing co-adaptation between neurons.
</details>

---

### Question 5
**What is perplexity in language modeling?**

A) The number of parameters  
B) The exponential of cross-entropy loss  
C) The training time  
D) The vocabulary size  

<details>
<summary>Answer</summary>
<b>B) The exponential of cross-entropy loss</b>

Explanation: Perplexity = exp(cross-entropy loss). Lower perplexity indicates better language model performance. It represents the average number of choices the model is uncertain between.
</details>

---

## 2. Transformers & LLMs

### Question 6
**What is the key innovation of the transformer architecture?**

A) Recurrent connections  
B) Attention mechanism  
C) Convolutional layers  
D) Pooling layers  

<details>
<summary>Answer</summary>
<b>B) Attention mechanism</b>

Explanation: The transformer's key innovation is the attention mechanism, which allows parallel processing of sequences and better handling of long-range dependencies compared to RNNs.
</details>

---

### Question 7
**In the scaled dot-product attention formula, why do we divide by √dk?**

A) To normalize the output  
B) To prevent vanishing gradients  
C) To prevent large dot products that cause unstable gradients  
D) To reduce computational cost  

<details>
<summary>Answer</summary>
<b>C) To prevent large dot products that cause unstable gradients</b>

Explanation: Scaling by √dk prevents dot products from becoming too large, which would push softmax into regions with extremely small gradients, making training unstable.
</details>

---

### Question 8
**Which architecture type is GPT?**

A) Encoder-only  
B) Decoder-only  
C) Encoder-decoder  
D) Hybrid  

<details>
<summary>Answer</summary>
<b>B) Decoder-only</b>

Explanation: GPT uses a decoder-only architecture with masked self-attention, making it autoregressive (generates text left-to-right).
</details>

---

### Question 9
**What is the pre-training objective of BERT?**

A) Next token prediction  
B) Masked language modeling  
C) Translation  
D) Summarization  

<details>
<summary>Answer</summary>
<b>B) Masked language modeling</b>

Explanation: BERT uses masked language modeling (MLM) where random tokens are masked and the model learns to predict them, along with next sentence prediction (NSP).
</details>

---

### Question 10
**Which tokenization method is most common in modern LLMs?**

A) Word-level  
B) Character-level  
C) Subword (BPE/SentencePiece)  
D) N-gram  

<details>
<summary>Answer</summary>
<b>C) Subword (BPE/SentencePiece)</b>

Explanation: Subword tokenization balances vocabulary size and sequence length, handles unknown words well, and is the standard for GPT, BERT, LLaMA, and most modern LLMs.
</details>

---

### Question 11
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

### Question 12
**What does LoRA (Low-Rank Adaptation) do?**

A) Reduces model size by pruning  
B) Adds small trainable matrices while keeping base model frozen  
C) Compresses the model using quantization  
D) Removes unnecessary layers  

<details>
<summary>Answer</summary>
<b>B) Adds small trainable matrices while keeping base model frozen</b>

Explanation: LoRA adds low-rank decomposition matrices (BA) to existing weights, training only 1-2% of parameters while keeping the base model frozen, making fine-tuning much more efficient.
</details>

---

## 3. Prompt Engineering & Alignment

### Question 13
**What is the main benefit of few-shot prompting over zero-shot?**

A) It's faster  
B) It uses less compute  
C) It provides examples that clarify the task and format  
D) It requires less memory  

<details>
<summary>Answer</summary>
<b>C) It provides examples that clarify the task and format</b>

Explanation: Few-shot prompting gives the model concrete examples of the desired input-output mapping, significantly improving accuracy and format consistency.
</details>

---

### Question 14
**What does Chain-of-Thought (CoT) prompting enable?**

A) Faster inference  
B) Explicit reasoning that improves accuracy on complex tasks  
C) Reduced model size  
D) Better grammar  

<details>
<summary>Answer</summary>
<b>B) Explicit reasoning that improves accuracy on complex tasks</b>

Explanation: CoT prompting encourages the model to show its reasoning process step-by-step, which dramatically improves performance on math, logic, and reasoning tasks.
</details>

---

### Question 15
**What is the purpose of RLHF?**

A) To pre-train models faster  
B) To align model outputs with human preferences  
C) To reduce model size  
D) To improve tokenization  

<details>
<summary>Answer</summary>
<b>B) To align model outputs with human preferences</b>

Explanation: RLHF (Reinforcement Learning from Human Feedback) trains models to generate outputs that humans prefer, aligning them with human values and making them more helpful and safe.
</details>

---

### Question 16
**In RLHF, what is the role of the reward model?**

A) To generate text  
B) To predict which responses humans would prefer  
C) To tokenize input  
D) To compress the model  

<details>
<summary>Answer</summary>
<b>B) To predict which responses humans would prefer</b>

Explanation: The reward model is trained on human preference data to score responses, providing the reward signal for RL training.
</details>

---

### Question 17
**What is Constitutional AI?**

A) AI trained only on legal documents  
B) Using AI to provide feedback based on defined principles  
C) Government-regulated AI  
D) AI with built-in laws  

<details>
<summary>Answer</summary>
<b>B) Using AI to provide feedback based on defined principles</b>

Explanation: Constitutional AI uses a set of principles (a "constitution") to have the AI critique and improve its own responses, making alignment more scalable than pure human feedback.
</details>

---

### Question 18
**What is a prompt injection attack?**

A) Adding extra tokens to speed up generation  
B) User input that hijacks the model's intended behavior  
C) Optimizing prompts for better performance  
D) Injecting code into the model  

<details>
<summary>Answer</summary>
<b>B) User input that hijacks the model's intended behavior</b>

Explanation: Prompt injection is when malicious user input overrides system instructions, causing the model to behave in unintended ways. It's a security concern requiring input validation.
</details>

---

## 4. Data & RAG Systems

### Question 19
**What is the main purpose of chunking in RAG systems?**

A) To reduce storage costs  
B) To break documents into retrievable pieces that fit in context windows  
C) To speed up embedding generation  
D) To improve tokenization  

<details>
<summary>Answer</summary>
<b>B) To break documents into retrievable pieces that fit in context windows</b>

Explanation: Chunking splits long documents into smaller pieces for more precise retrieval and to fit within LLM context windows.
</details>

---

### Question 20
**Which similarity metric is most commonly used in vector search?**

A) Euclidean distance  
B) Manhattan distance  
C) Cosine similarity  
D) Hamming distance  

<details>
<summary>Answer</summary>
<b>C) Cosine similarity</b>

Explanation: Cosine similarity is the standard metric for comparing embeddings in vector search, as it measures angle rather than magnitude, making it robust to vector scale.
</details>

---

### Question 21
**What is the benefit of hybrid retrieval?**

A) It's faster  
B) It combines semantic understanding with exact keyword matching  
C) It uses less memory  
D) It requires less training  

<details>
<summary>Answer</summary>
<b>B) It combines semantic understanding with exact keyword matching</b>

Explanation: Hybrid retrieval combines dense (semantic) and sparse (keyword) methods, capturing both meaning and specific terms for better overall retrieval performance.
</details>

---

### Question 22
**What is the purpose of reranking in RAG?**

A) To sort results alphabetically  
B) To improve the relevance order of initially retrieved documents  
C) To reduce the number of results  
D) To speed up retrieval  

<details>
<summary>Answer</summary>
<b>B) To improve the relevance order of initially retrieved documents</b>

Explanation: Reranking uses more sophisticated models (like cross-encoders) to better order retrieved documents by relevance after initial retrieval.
</details>

---

### Question 23
**What does temperature control in LLM generation?**

A) Model size  
B) Inference speed  
C) Randomness/creativity of outputs  
D) Context window size  

<details>
<summary>Answer</summary>
<b>C) Randomness/creativity of outputs</b>

Explanation: Temperature controls the randomness of token selection: 0 is deterministic (always picks highest probability), higher values increase creativity and diversity.
</details>

---

### Question 24
**What is BERTScore designed to measure?**

A) Model training speed  
B) Semantic similarity using embeddings  
C) Exact string match  
D) Model size  

<details>
<summary>Answer</summary>
<b>B) Semantic similarity using embeddings</b>

Explanation: BERTScore uses BERT embeddings to measure semantic similarity between generated and reference text, better capturing meaning than n-gram metrics like BLEU.
</details>

---

## 5. Python & Deployment

### Question 25
**Which library is the standard for working with pre-trained transformers?**

A) TensorFlow  
B) Hugging Face Transformers  
C) Keras  
D) Scikit-learn  

<details>
<summary>Answer</summary>
<b>B) Hugging Face Transformers</b>

Explanation: Hugging Face Transformers is the de facto standard library for loading, using, and fine-tuning pre-trained transformer models.
</details>

---

### Question 26
**What is the main benefit of LoRA over full fine-tuning?**

A) Better accuracy  
B) Trains only 1-2% of parameters, much faster and cheaper  
C) Works with any model  
D) Requires no data  

<details>
<summary>Answer</summary>
<b>B) Trains only 1-2% of parameters, much faster and cheaper</b>

Explanation: LoRA adds small trainable matrices while keeping the base model frozen, requiring far fewer trainable parameters and computational resources than full fine-tuning.
</details>

---

### Question 27
**What does INT8 quantization do?**

A) Increases model size  
B) Reduces precision to 8-bit integers, saving memory and speeding inference  
C) Improves accuracy  
D) Adds more layers  

<details>
<summary>Answer</summary>
<b>B) Reduces precision to 8-bit integers, saving memory and speeding inference</b>

Explanation: INT8 quantization converts 32-bit floats to 8-bit integers, reducing model size by 4× and speeding up inference with minimal quality loss.
</details>

---

### Question 28
**What is the main purpose of LangChain?**

A) To train language models  
B) To build LLM applications with chains, agents, and tools  
C) To tokenize text  
D) To visualize embeddings  

<details>
<summary>Answer</summary>
<b>B) To build LLM applications with chains, agents, and tools</b>

Explanation: LangChain is a framework for building LLM applications, providing abstractions for chains, agents, memory, and tool integration.
</details>

---

### Question 29
**What is knowledge distillation?**

A) Removing knowledge from a model  
B) Training a smaller model to mimic a larger model's behavior  
C) Extracting facts from text  
D) Compressing data  

<details>
<summary>Answer</summary>
<b>B) Training a smaller model to mimic a larger model's behavior</b>

Explanation: Knowledge distillation trains a smaller "student" model to replicate a larger "teacher" model's outputs, creating a more efficient model with similar performance.
</details>

---

### Question 30
**What is the benefit of KV cache in transformer inference?**

A) Reduces training time  
B) Reuses computed key-value pairs, avoiding redundant computation  
C) Improves accuracy  
D) Reduces model size  

<details>
<summary>Answer</summary>
<b>B) Reuses computed key-value pairs, avoiding redundant computation</b>

Explanation: KV cache stores previously computed key-value pairs in attention, eliminating redundant computation during autoregressive generation, significantly speeding up inference.
</details>

---

## 6. NVIDIA Tools

### Question 31
**What does TensorRT primarily optimize?**

A) Training speed  
B) Inference speed and efficiency  
C) Data preprocessing  
D) Model architecture  

<details>
<summary>Answer</summary>
<b>B) Inference speed and efficiency</b>

Explanation: TensorRT is NVIDIA's inference optimization engine that speeds up model inference through techniques like layer fusion, precision calibration, and kernel optimization.
</details>

---

### Question 32
**What is the purpose of Triton Inference Server?**

A) To train models  
B) To serve models at scale with features like dynamic batching  
C) To preprocess data  
D) To visualize models  

<details>
<summary>Answer</summary>
<b>B) To serve models at scale with features like dynamic batching</b>

Explanation: Triton is NVIDIA's production-grade inference server that handles model serving, dynamic batching, multi-model deployment, and provides HTTP/gRPC APIs.
</details>

---

### Question 33
**What is NeMo Guardrails used for?**

A) Model training  
B) Adding safety constraints and validation to LLM applications  
C) Data preprocessing  
D) Model compression  

<details>
<summary>Answer</summary>
<b>B) Adding safety constraints and validation to LLM applications</b>

Explanation: NeMo Guardrails provides input/output validation, fact-checking, and dialog management to make LLM applications safer and more reliable.
</details>

---

### Question 34
**What is Flash Attention?**

A) A new model architecture  
B) An optimized attention computation that's faster and uses less memory  
C) A training technique  
D) A tokenization method  

<details>
<summary>Answer</summary>
<b>B) An optimized attention computation that's faster and uses less memory</b>

Explanation: Flash Attention is an optimized attention algorithm that's 2-4× faster and more memory-efficient, enabling longer context windows and faster training/inference.
</details>

---

### Question 35
**What is the main benefit of using NeMo framework?**

A) It's free  
B) It provides pre-trained models, training recipes, and NVIDIA-optimized tools  
C) It works only with NVIDIA GPUs  
D) It's the only way to use LLMs  

<details>
<summary>Answer</summary>
<b>B) It provides pre-trained models, training recipes, and NVIDIA-optimized tools</b>

Explanation: NeMo is NVIDIA's comprehensive toolkit that provides pre-trained models, optimized training recipes, inference tools, and guardrails specifically optimized for NVIDIA hardware.
</details>

---

## 7. Mixed Topics

### Question 36
**What is the main advantage of RAG over fine-tuning for knowledge updates?**

A) RAG is faster to train  
B) RAG can use up-to-date information without retraining  
C) RAG produces better quality  
D) RAG uses less memory  

<details>
<summary>Answer</summary>
<b>B) RAG can use up-to-date information without retraining</b>

Explanation: RAG retrieves from an updatable knowledge base, allowing use of current information without expensive model retraining. The knowledge base can be updated independently.
</details>

---

### Question 37
**Which type of learning is used for pre-training most LLMs?**

A) Supervised learning  
B) Unsupervised learning  
C) Reinforcement learning  
D) Self-supervised learning  

<details>
<summary>Answer</summary>
<b>D) Self-supervised learning</b>

Explanation: LLMs are pre-trained using self-supervised learning (e.g., next token prediction), where labels are automatically generated from the data itself, enabling training on massive unlabeled datasets.
</details>

---

### Question 38
**What is instruction tuning?**

A) Tuning hyperparameters  
B) Fine-tuning on instruction-following examples to improve zero-shot task performance  
C) Optimizing inference speed  
D) Adjusting model architecture  

<details>
<summary>Answer</summary>
<b>B) Fine-tuning on instruction-following examples to improve zero-shot task performance</b>

Explanation: Instruction tuning trains models on diverse instruction-input-output examples, dramatically improving their ability to follow instructions and generalize to new tasks.
</details>

---

### Question 39
**What is the purpose of overlap in chunking?**

A) To increase storage usage  
B) To preserve context across chunk boundaries  
C) To speed up processing  
D) To reduce embedding size  

<details>
<summary>Answer</summary>
<b>B) To preserve context across chunk boundaries</b>

Explanation: Overlap ensures that information spanning chunk boundaries isn't lost, maintaining context for better retrieval and understanding.
</details>

---

### Question 40
**In A/B testing, what is a guardrail metric?**

A) The primary metric to optimize  
B) A metric that must not degrade  
C) The fastest metric to compute  
D) A metric for user interface  

<details>
<summary>Answer</summary>
<b>B) A metric that must not degrade</b>

Explanation: Guardrail metrics are safety constraints that ensure important qualities (like safety, latency, user satisfaction) don't worsen while optimizing primary metrics.
</details>

---

### Question 41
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

### Question 42
**Why is Layer Normalization preferred over Batch Normalization in transformers?**

A) It's faster to compute  
B) It works better with variable-length sequences  
C) It requires less memory  
D) It has fewer parameters  

<details>
<summary>Answer</summary>
<b>B) It works better with variable-length sequences</b>

Explanation: Layer normalization normalizes across features (not batch), making it more suitable for variable-length sequences common in NLP tasks and avoiding batch size dependencies.
</details>

---

### Question 43
**Which is NOT a common source of bias in LLMs?**

A) Training data reflecting societal biases  
B) Human annotator biases  
C) Model architecture amplifying biases  
D) The attention mechanism itself  

<details>
<summary>Answer</summary>
<b>D) The attention mechanism itself</b>

Explanation: While training data, human annotators, and training processes can introduce bias, the attention mechanism is a neutral architectural component. Biases come from data and training, not the mechanism itself.
</details>

---

### Question 44
**What is the purpose of the KL penalty in RLHF?**

A) To speed up training  
B) To prevent the model from drifting too far from the original policy  
C) To reduce model size  
D) To improve tokenization  

<details>
<summary>Answer</summary>
<b>B) To prevent the model from drifting too far from the original policy</b>

Explanation: The KL (Kullback-Leibler) divergence penalty constrains how much the policy can change during RL training, preventing catastrophic forgetting and maintaining general capabilities.
</details>

---

### Question 45
**Which technique is most effective for reducing hallucinations?**

A) Increasing temperature  
B) Using RAG to ground responses in retrieved facts  
C) Making prompts shorter  
D) Using smaller models  

<details>
<summary>Answer</summary>
<b>B) Using RAG to ground responses in retrieved facts</b>

Explanation: Retrieval-Augmented Generation provides factual context from a knowledge base, significantly reducing hallucinations by grounding responses in real information.
</details>

---

### Question 46
**What does a lower perplexity score indicate?**

A) Worse model performance  
B) Better model performance  
C) Larger model size  
D) Faster inference  

<details>
<summary>Answer</summary>
<b>B) Better model performance</b>

Explanation: Lower perplexity means the model is less "surprised" by the data, indicating better language modeling performance and more accurate predictions.
</details>

---

### Question 47
**Which architecture is best suited for text generation tasks?**

A) Encoder-only (BERT)  
B) Decoder-only (GPT)  
C) Encoder-decoder (T5)  
D) All are equally suitable  

<details>
<summary>Answer</summary>
<b>B) Decoder-only (GPT)</b>

Explanation: Decoder-only models with causal (masked) attention are specifically designed for autoregressive generation, making them ideal for text generation tasks.
</details>

---

### Question 48
**What is the main purpose of attention in transformers?**

A) To reduce model size  
B) To allow the model to focus on relevant parts of the input  
C) To speed up training  
D) To prevent overfitting  

<details>
<summary>Answer</summary>
<b>B) To allow the model to focus on relevant parts of the input</b>

Explanation: Attention allows each token to selectively focus on other tokens in the sequence, capturing dependencies and relationships regardless of distance.
</details>

---

### Question 49
**What is the typical chunk size for RAG systems?**

A) 10-50 tokens  
B) 256-512 tokens  
C) 2000-4000 tokens  
D) 10000+ tokens  

<details>
<summary>Answer</summary>
<b>B) 256-512 tokens</b>

Explanation: Typical chunk sizes are 256-512 tokens, balancing between preserving context and enabling precise retrieval. This size works well with most embedding models and LLM context windows.
</details>

---

### Question 50
**What is the main advantage of multi-head attention over single-head attention?**

A) It's faster  
B) It captures different types of relationships in parallel  
C) It uses less memory  
D) It's easier to implement  

<details>
<summary>Answer</summary>
<b>B) It captures different types of relationships in parallel</b>

Explanation: Multi-head attention allows the model to attend to different aspects of the input simultaneously (e.g., syntactic, semantic, positional relationships), creating richer representations.
</details>

---

## 🎯 Final Exam Tips

### Before the Exam
1. **Review all modules** systematically
2. **Take practice tests** multiple times
3. **Focus on weak areas** identified in practice
4. **Get good sleep** the night before
5. **Prepare your environment** (quiet room, stable internet, ID, webcam)

### During the Exam
1. **Read carefully**: Questions can be tricky
2. **Eliminate wrong answers**: Narrow down options
3. **Flag and return**: Don't get stuck on hard questions
4. **Time management**: ~1 minute per question
5. **Review flagged questions**: Use remaining time wisely

### Key Topics to Master
- ✅ Transformer architecture components
- ✅ Attention mechanism (Q, K, V)
- ✅ LLM architectures (GPT, BERT, T5)
- ✅ Tokenization methods
- ✅ Pre-training objectives
- ✅ Fine-tuning techniques (LoRA, instruction tuning)
- ✅ RLHF process
- ✅ Prompt engineering techniques
- ✅ RAG architecture
- ✅ Evaluation metrics
- ✅ NVIDIA tools (NeMo, TensorRT, Triton)
- ✅ Optimization techniques
- ✅ Deployment strategies

---

## 📝 Study Checklist

- [ ] Scored 80%+ on all practice questions
- [ ] Can explain transformer architecture from memory
- [ ] Understand all types of attention
- [ ] Know differences between GPT, BERT, T5
- [ ] Can describe RLHF process
- [ ] Understand RAG end-to-end
- [ ] Familiar with NVIDIA tools
- [ ] Know optimization techniques
- [ ] Understand evaluation metrics
- [ ] Ready to take the exam!

---

**You're ready! Good luck on your NCA-GENL certification! 🚀**

