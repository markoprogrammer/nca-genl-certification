# Data, RAG Systems & Experimentation
**NCA-GENL Study Guide - Module 4**

---

## 📚 Table of Contents
1. [Data Preprocessing](#data-preprocessing)
2. [RAG Systems](#rag-systems)
3. [Evaluation Metrics](#evaluation-metrics)
4. [Experiment Design](#experiment-design)
5. [Practice Questions](#practice-questions)

---

## 1. Data Preprocessing

### Data for LLMs

**Types of Data**:
- **Pre-training**: Massive unlabeled text (trillions of tokens)
- **Fine-tuning**: Task-specific labeled data (thousands to millions)
- **RLHF**: Human preference comparisons (tens of thousands)
- **RAG**: Knowledge base documents (any size)

### Data Collection

#### **Sources**
1. **Web Scraping**: Common Crawl, web pages
2. **Books**: Project Gutenberg, published works
3. **Code**: GitHub, StackOverflow
4. **Academic**: ArXiv, PubMed
5. **Conversational**: Reddit, forums
6. **Proprietary**: Company documents, customer data

#### **Considerations**
- **License**: Can you legally use it?
- **Quality**: Is it accurate and well-written?
- **Diversity**: Does it cover various topics and styles?
- **Bias**: What biases does it contain?
- **Privacy**: Does it contain personal information?

### Data Cleaning

#### **Common Issues**
1. **Duplicates**: Exact or near-duplicate content
2. **Low Quality**: Spam, gibberish, poorly written
3. **Toxic Content**: Hate speech, violence
4. **PII**: Personal identifiable information
5. **Formatting**: HTML tags, special characters
6. **Language**: Mixed languages, non-target languages

#### **Cleaning Pipeline**

```python
# Typical cleaning steps
def clean_text(text):
    # 1. Remove HTML tags
    text = remove_html(text)
    
    # 2. Normalize whitespace
    text = normalize_whitespace(text)
    
    # 3. Fix encoding issues
    text = fix_encoding(text)
    
    # 4. Remove special characters (optional)
    text = remove_special_chars(text)
    
    # 5. Normalize unicode
    text = normalize_unicode(text)
    
    return text
```

#### **Deduplication**

**Why Important**: Duplicates can cause:
- Overfitting
- Memorization
- Biased evaluation (test data in training)

**Methods**:
1. **Exact Matching**: Hash-based (MD5, SHA)
2. **Near-Duplicate**: MinHash, SimHash
3. **Semantic**: Embedding similarity

```python
# Example: Simple hash-based deduplication
seen_hashes = set()
unique_docs = []

for doc in documents:
    doc_hash = hashlib.md5(doc.encode()).hexdigest()
    if doc_hash not in seen_hashes:
        seen_hashes.add(doc_hash)
        unique_docs.append(doc)
```

#### **Quality Filtering**

**Heuristics**:
- Minimum/maximum length
- Language detection
- Profanity filtering
- Perplexity filtering (remove very unusual text)
- Classifier-based (train quality classifier)

```python
def is_high_quality(text):
    # Length check
    if len(text) < 100 or len(text) > 100000:
        return False
    
    # Language check
    if detect_language(text) != 'en':
        return False
    
    # Profanity check
    if contains_profanity(text):
        return False
    
    # Perplexity check
    if perplexity(text) > threshold:
        return False
    
    return True
```

### Data Formatting

#### **For Fine-Tuning**

**Instruction Format**:
```json
{
  "instruction": "Translate to French",
  "input": "Hello world",
  "output": "Bonjour le monde"
}
```

**Conversational Format**:
```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is Python?"},
    {"role": "assistant", "content": "Python is a programming language..."}
  ]
}
```

**Completion Format** (GPT-style):
```json
{
  "prompt": "Translate to French: Hello world\nTranslation:",
  "completion": " Bonjour le monde"
}
```

#### **Data Augmentation**

**Techniques**:
1. **Paraphrasing**: Rephrase while keeping meaning
2. **Back-Translation**: Translate to another language and back
3. **Synonym Replacement**: Replace words with synonyms
4. **Synthetic Generation**: Use LLM to generate examples

```python
# Example: Back-translation augmentation
def augment_backtranslation(text):
    # English → French → English
    french = translate(text, 'en', 'fr')
    augmented = translate(french, 'fr', 'en')
    return augmented
```

### Data Splitting

```python
# Typical split
train_data = 80%  # Training
val_data = 10%    # Validation (hyperparameter tuning)
test_data = 10%   # Final evaluation

# Important: No data leakage!
# Test set should never be seen during training
```

**Best Practices**:
- Random shuffle before splitting
- Stratified split (maintain class distribution)
- Time-based split for temporal data
- Check for duplicates across splits

---

## 2. RAG Systems

### What is RAG?

**Retrieval-Augmented Generation**: Combine retrieval with generation

```
User Query → Retrieve Relevant Docs → Generate Answer Using Docs
```

**Benefits**:
- Reduces hallucinations
- Uses up-to-date information
- Cites sources
- More cost-effective than fine-tuning
- Works with private/proprietary data

### RAG Architecture

```
┌─────────────────────────────────────────┐
│           RAG Pipeline                  │
├─────────────────────────────────────────┤
│                                         │
│  1. Index Building (Offline)           │
│     Documents → Chunks → Embeddings    │
│     → Store in Vector DB               │
│                                         │
│  2. Retrieval (Online)                 │
│     Query → Embed → Search Vector DB   │
│     → Retrieve Top-K Chunks            │
│                                         │
│  3. Generation (Online)                │
│     Query + Retrieved Chunks → LLM     │
│     → Generated Answer                 │
│                                         │
└─────────────────────────────────────────┘
```

### Step 1: Document Processing

#### **Chunking Strategies**

**Why Chunk?**
- Documents too long for context window
- Smaller chunks = more precise retrieval
- Balance: too small (loses context) vs too large (less precise)

**Methods**:

1. **Fixed-Size Chunking**
```python
def chunk_fixed_size(text, chunk_size=512, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
```

2. **Sentence-Based Chunking**
```python
def chunk_by_sentences(text, sentences_per_chunk=5):
    sentences = split_sentences(text)
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        chunk = ' '.join(sentences[i:i+sentences_per_chunk])
        chunks.append(chunk)
    return chunks
```

3. **Semantic Chunking**
```python
# Group sentences by semantic similarity
def chunk_semantic(text):
    sentences = split_sentences(text)
    embeddings = embed(sentences)
    # Cluster similar sentences
    clusters = cluster_by_similarity(embeddings)
    return clusters
```

4. **Structural Chunking**
```python
# Use document structure (paragraphs, sections)
def chunk_by_structure(document):
    return document.split_by_paragraphs()
```

**Best Practices**:
- Typical chunk size: 256-512 tokens
- Use overlap (50-100 tokens) to preserve context
- Maintain sentence boundaries
- Include metadata (source, page number, etc.)

#### **Embedding Generation**

**Purpose**: Convert text to dense vectors for similarity search

**Popular Embedding Models**:
- **OpenAI**: text-embedding-ada-002 (1536 dims)
- **Sentence Transformers**: all-MiniLM-L6-v2 (384 dims)
- **Cohere**: embed-english-v3.0 (1024 dims)
- **NVIDIA**: NV-Embed-v1 (4096 dims)

```python
# Example: Generate embeddings
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
chunks = ["chunk 1 text", "chunk 2 text", ...]
embeddings = model.encode(chunks)
```

**Considerations**:
- Model size vs quality tradeoff
- Domain-specific vs general embeddings
- Multilingual support if needed

### Step 2: Vector Database

**Purpose**: Efficiently store and search embeddings

**Popular Vector DBs**:
- **Pinecone**: Managed, scalable
- **Weaviate**: Open-source, feature-rich
- **Chroma**: Simple, embedded
- **FAISS**: Fast, library (not full DB)
- **Qdrant**: Open-source, fast
- **Milvus**: Scalable, open-source

```python
# Example: Chroma (simple)
import chromadb

client = chromadb.Client()
collection = client.create_collection("documents")

# Add documents
collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"doc_{i}" for i in range(len(chunks))],
    metadatas=[{"source": "doc1.pdf"}] * len(chunks)
)

# Query
results = collection.query(
    query_embeddings=query_embedding,
    n_results=5
)
```

**Key Features**:
- **Similarity Search**: Find nearest neighbors
- **Filtering**: Metadata-based filtering
- **Hybrid Search**: Combine vector + keyword search
- **Scalability**: Handle millions/billions of vectors

### Step 3: Retrieval

#### **Similarity Metrics**

1. **Cosine Similarity** (Most Common)
```python
similarity = dot(A, B) / (norm(A) * norm(B))
# Range: [-1, 1], higher is more similar
```

2. **Euclidean Distance**
```python
distance = sqrt(sum((A - B)^2))
# Lower is more similar
```

3. **Dot Product**
```python
similarity = dot(A, B)
# Higher is more similar (if normalized)
```

#### **Retrieval Strategies**

**1. Dense Retrieval** (Semantic)
- Use embeddings
- Captures semantic meaning
- **Standard for RAG**

**2. Sparse Retrieval** (Keyword)
- BM25, TF-IDF
- Exact keyword matching
- Good for specific terms

**3. Hybrid Retrieval** ⭐ Best Performance
```python
# Combine dense + sparse
dense_results = vector_search(query_embedding)
sparse_results = bm25_search(query_keywords)
final_results = rerank(dense_results + sparse_results)
```

#### **Reranking**

**Why**: Initial retrieval may not be perfect

**Methods**:
1. **Cross-Encoder**: More accurate but slower
```python
# Score each (query, document) pair
scores = cross_encoder.predict([(query, doc) for doc in candidates])
reranked = sort_by_scores(candidates, scores)
```

2. **LLM-based**: Use LLM to score relevance
3. **Diversity**: Ensure diverse results (MMR - Maximal Marginal Relevance)

### Step 4: Generation

#### **Prompt Construction**

```python
prompt = f"""Answer the question based on the context below.

Context:
{retrieved_chunks}

Question: {user_query}

Answer:"""
```

**Best Practices**:
- Clear instructions
- Separate context from question
- Specify citation requirements
- Handle no-relevant-docs case

#### **Context Window Management**

**Challenge**: Retrieved docs may exceed context window

**Solutions**:
1. **Truncation**: Keep top-k most relevant chunks
2. **Summarization**: Summarize retrieved docs first
3. **Iterative Refinement**: Multiple LLM calls
4. **Long-context Models**: Use models with large context (100k+ tokens)

#### **Citation & Attribution**

```python
prompt = f"""Answer based on context. Cite sources using [1], [2], etc.

Context:
[1] {chunk1}
[2] {chunk2}

Question: {query}
Answer with citations:"""
```

**Benefits**:
- Verifiable answers
- User trust
- Identify source of errors

### Advanced RAG Techniques

#### **1. Query Transformation**

**HyDE (Hypothetical Document Embeddings)**:
```python
# Generate hypothetical answer, embed it, search
hypothetical_answer = llm.generate(f"Answer: {query}")
embedding = embed(hypothetical_answer)
results = vector_db.search(embedding)
```

**Query Expansion**:
```python
# Generate multiple query variations
expanded_queries = llm.generate(f"Rephrase in 3 ways: {query}")
results = [search(q) for q in expanded_queries]
combined_results = merge_and_rerank(results)
```

#### **2. Multi-Hop Reasoning**

```python
# Iterative retrieval for complex questions
def multi_hop_rag(query):
    context = []
    for hop in range(max_hops):
        # Retrieve based on query + current context
        new_docs = retrieve(query, context)
        context.extend(new_docs)
        # Check if we have enough info
        if is_sufficient(context, query):
            break
    return generate(query, context)
```

#### **3. Self-RAG**

**Idea**: Model decides when to retrieve

```python
# Model generates special tokens to trigger retrieval
output = ""
while not done:
    token = model.generate_next()
    if token == "[RETRIEVE]":
        docs = retrieve(output)
        model.update_context(docs)
    else:
        output += token
```

#### **4. Corrective RAG**

**Idea**: Evaluate retrieval quality, take corrective action

```python
docs = retrieve(query)
relevance_scores = evaluate_relevance(docs, query)

if all_irrelevant(relevance_scores):
    # Fallback: web search or different retrieval
    docs = web_search(query)
elif some_irrelevant(relevance_scores):
    # Filter out irrelevant docs
    docs = filter_by_relevance(docs, relevance_scores)

answer = generate(query, docs)
```

---

## 3. Evaluation Metrics

### LLM Evaluation Challenges

- No single "correct" answer
- Subjective quality
- Multiple valid outputs
- Context-dependent

### Automatic Metrics

#### **Perplexity**
```python
perplexity = exp(average_negative_log_likelihood)
```
- **Use**: Language model quality
- **Lower is better**
- **Limitation**: Doesn't measure usefulness

#### **BLEU (Bilingual Evaluation Understudy)**
```python
# Measures n-gram overlap with reference
BLEU = BP × exp(sum(wn × log(pn)))
```
- **Use**: Translation, generation
- **Range**: 0-100 (or 0-1)
- **Limitation**: Doesn't capture meaning well

#### **ROUGE (Recall-Oriented Understudy for Gisting Evaluation)**
```python
# ROUGE-N: N-gram overlap
# ROUGE-L: Longest common subsequence
ROUGE-1 = unigram_overlap
ROUGE-2 = bigram_overlap
ROUGE-L = LCS_based_score
```
- **Use**: Summarization
- **Focus**: Recall (coverage)

#### **METEOR**
- Considers synonyms and stemming
- Better than BLEU for semantic similarity

#### **BERTScore**
```python
# Embedding-based similarity
score = cosine_similarity(
    bert_embed(generated),
    bert_embed(reference)
)
```
- **Use**: Semantic similarity
- **Better than n-gram metrics**

### Task-Specific Metrics

#### **Classification**
- **Accuracy**: Correct / Total
- **Precision**: True Positives / (TP + FP)
- **Recall**: True Positives / (TP + FN)
- **F1 Score**: 2 × (Precision × Recall) / (Precision + Recall)

#### **Question Answering**
- **Exact Match (EM)**: Exact string match
- **F1**: Token-level F1 score

#### **Retrieval (RAG)**
- **Precision@K**: Relevant docs in top-K
- **Recall@K**: % of relevant docs retrieved in top-K
- **MRR (Mean Reciprocal Rank)**: 1 / rank of first relevant doc
- **NDCG (Normalized Discounted Cumulative Gain)**: Considers ranking quality

### LLM-as-Judge

**Idea**: Use LLM to evaluate outputs

```python
prompt = f"""Rate the quality of this answer on a scale of 1-5.

Question: {question}
Answer: {generated_answer}

Criteria:
- Accuracy
- Completeness
- Clarity

Rating (1-5):"""

score = llm.generate(prompt)
```

**Benefits**:
- Captures nuanced quality
- Flexible criteria
- Correlates well with human judgment

**Limitations**:
- Expensive
- Can be biased
- Needs careful prompt design

**Popular Frameworks**:
- **G-Eval**: LLM-based evaluation with chain-of-thought
- **GPT-4 as judge**: Use GPT-4 for evaluation

### Human Evaluation

**Gold Standard** but expensive and slow

**Methods**:
1. **Likert Scale**: Rate 1-5 on various criteria
2. **Pairwise Comparison**: Which output is better?
3. **Error Analysis**: Identify specific error types
4. **Task Completion**: Can user complete task?

**Best Practices**:
- Multiple annotators per example
- Clear guidelines
- Inter-annotator agreement (Cohen's Kappa)
- Representative sample

---

## 4. Experiment Design

### Experiment Workflow

```
1. Define Goal → 2. Baseline → 3. Hypothesis → 
4. Experiment → 5. Measure → 6. Analyze → 7. Iterate
```

### A/B Testing

**Setup**:
```
Control Group (A): Current system
Treatment Group (B): New system

Randomly assign users
Measure metrics
Compare results
```

**Key Metrics**:
- **Primary**: Main goal (accuracy, user satisfaction)
- **Secondary**: Other important factors (latency, cost)
- **Guardrail**: Safety metrics (must not degrade)

**Statistical Significance**:
```python
# Use t-test or similar
from scipy import stats

t_stat, p_value = stats.ttest_ind(group_a, group_b)
if p_value < 0.05:
    print("Statistically significant difference")
```

### Hyperparameter Tuning

**Key Hyperparameters**:

#### **Training**
- Learning rate
- Batch size
- Number of epochs
- Warmup steps
- Weight decay

#### **Inference**
- **Temperature**: Controls randomness (0 = deterministic, 1+ = creative)
- **Top-p (nucleus sampling)**: Cumulative probability threshold
- **Top-k**: Consider only top-k tokens
- **Max tokens**: Maximum output length
- **Frequency penalty**: Reduce repetition
- **Presence penalty**: Encourage diversity

**Tuning Strategies**:
1. **Grid Search**: Try all combinations (exhaustive)
2. **Random Search**: Random sampling (often better)
3. **Bayesian Optimization**: Smart search (most efficient)

```python
# Example: Temperature effect
temperature = 0.0  # Deterministic, factual
temperature = 0.7  # Balanced
temperature = 1.5  # Creative, diverse
```

### Experiment Tracking

**Tools**:
- **Weights & Biases (W&B)**
- **MLflow**
- **TensorBoard**
- **Neptune**

```python
# Example: W&B tracking
import wandb

wandb.init(project="llm-experiments")
wandb.config.update({
    "learning_rate": 0.001,
    "model": "llama-7b",
    "dataset": "custom"
})

for epoch in range(epochs):
    loss = train_epoch()
    wandb.log({"loss": loss, "epoch": epoch})
```

**What to Track**:
- Hyperparameters
- Metrics (train/val loss, accuracy)
- System metrics (GPU usage, memory)
- Outputs (sample generations)
- Code version (git commit)

### Reproducibility

**Best Practices**:
1. **Set Random Seeds**
```python
import random, numpy as np, torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
```

2. **Version Everything**
- Code (git)
- Data (DVC, checksums)
- Dependencies (requirements.txt, lock files)
- Model weights

3. **Document**
- Experiment goals
- Methodology
- Results
- Insights

4. **Environment**
- Hardware specs
- Software versions
- Environment variables

---

## 5. Practice Questions

### Question 1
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

### Question 2
**Which similarity metric is most commonly used in vector search?**

A) Euclidean distance  
B) Manhattan distance  
C) Cosine similarity  
D) Hamming distance  

<details>
<summary>Answer</summary>
<b>C) Cosine similarity</b>

Explanation: Cosine similarity is the standard metric for comparing embeddings in vector search, as it measures angle rather than magnitude.
</details>

---

### Question 3
**What is the benefit of hybrid retrieval over pure dense retrieval?**

A) It's faster  
B) It combines semantic understanding with exact keyword matching  
C) It uses less memory  
D) It requires less training  

<details>
<summary>Answer</summary>
<b>B) It combines semantic understanding with exact keyword matching</b>

Explanation: Hybrid retrieval combines dense (semantic) and sparse (keyword) methods, capturing both meaning and specific terms for better results.
</details>

---

### Question 4
**What does a lower perplexity score indicate?**

A) Worse model performance  
B) Better model performance  
C) Larger model size  
D) Faster inference  

<details>
<summary>Answer</summary>
<b>B) Better model performance</b>

Explanation: Lower perplexity means the model is less "surprised" by the data, indicating better language modeling performance.
</details>

---

### Question 5
**What is the purpose of reranking in RAG?**

A) To sort results alphabetically  
B) To improve the relevance order of initially retrieved documents  
C) To reduce the number of results  
D) To speed up retrieval  

<details>
<summary>Answer</summary>
<b>B) To improve the relevance order of initially retrieved documents</b>

Explanation: Reranking uses more sophisticated models (like cross-encoders) to better order retrieved documents by relevance.
</details>

---

### Question 6
**What does temperature control in LLM generation?**

A) Model size  
B) Inference speed  
C) Randomness/creativity of outputs  
D) Context window size  

<details>
<summary>Answer</summary>
<b>C) Randomness/creativity of outputs</b>

Explanation: Temperature controls the randomness of token selection: 0 is deterministic, higher values increase creativity and diversity.
</details>

---

### Question 7
**What is BERTScore designed to measure?**

A) Model training speed  
B) Semantic similarity using embeddings  
C) Exact string match  
D) Model size  

<details>
<summary>Answer</summary>
<b>B) Semantic similarity using embeddings</b>

Explanation: BERTScore uses BERT embeddings to measure semantic similarity between generated and reference text, better capturing meaning than n-gram metrics.
</details>

---

### Question 8
**In A/B testing, what is a guardrail metric?**

A) The primary metric to optimize  
B) A metric that must not degrade  
C) The fastest metric to compute  
D) A metric for user interface  

<details>
<summary>Answer</summary>
<b>B) A metric that must not degrade</b>

Explanation: Guardrail metrics are safety constraints that ensure important qualities (like safety, latency) don't worsen while optimizing primary metrics.
</details>

---

### Question 9
**What is the main advantage of RAG over fine-tuning for knowledge updates?**

A) RAG is faster to train  
B) RAG can use up-to-date information without retraining  
C) RAG produces better quality  
D) RAG uses less memory  

<details>
<summary>Answer</summary>
<b>B) RAG can use up-to-date information without retraining</b>

Explanation: RAG retrieves from an updatable knowledge base, allowing use of current information without expensive model retraining.
</details>

---

### Question 10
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

## 🎯 Key Takeaways

1. **Data cleaning**: Deduplication, quality filtering, format normalization
2. **Chunking**: 256-512 tokens with overlap, preserve sentence boundaries
3. **RAG pipeline**: Document processing → Embedding → Vector DB → Retrieval → Generation
4. **Vector databases**: Store and search embeddings efficiently
5. **Hybrid retrieval**: Combine dense (semantic) + sparse (keyword) for best results
6. **Reranking**: Improve initial retrieval results with cross-encoders
7. **Evaluation**: Perplexity, BLEU, ROUGE, BERTScore, LLM-as-judge
8. **Temperature**: Controls randomness (0 = deterministic, higher = creative)
9. **A/B testing**: Control vs treatment, statistical significance
10. **Reproducibility**: Set seeds, version everything, document thoroughly

---

## 📝 Study Checklist

- [ ] Understand data cleaning and preprocessing steps
- [ ] Know chunking strategies and best practices
- [ ] Can explain RAG architecture end-to-end
- [ ] Understand vector databases and similarity metrics
- [ ] Know retrieval strategies (dense, sparse, hybrid)
- [ ] Understand reranking and its benefits
- [ ] Know evaluation metrics and when to use each
- [ ] Understand hyperparameters (temperature, top-p, top-k)
- [ ] Can design A/B tests
- [ ] Know experiment tracking and reproducibility practices

---

**Next**: Move to [05-PYTHON-LLM-DEPLOYMENT.md](05-PYTHON-LLM-DEPLOYMENT.md) to learn Python libraries and deployment strategies!

