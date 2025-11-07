# Hands-On Exercises & Code Examples
**NCA-GENL Study Guide - Module 6**

---

## 📚 Table of Contents
1. [Setup & Environment](#setup--environment)
2. [Exercise 1: Basic LLM Usage](#exercise-1-basic-llm-usage)
3. [Exercise 2: Prompt Engineering](#exercise-2-prompt-engineering)
4. [Exercise 3: Fine-Tuning with LoRA](#exercise-3-fine-tuning-with-lora)
5. [Exercise 4: Building a RAG System](#exercise-4-building-a-rag-system)
6. [Exercise 5: Model Optimization](#exercise-5-model-optimization)
7. [Exercise 6: Deployment API](#exercise-6-deployment-api)
8. [Mini Projects](#mini-projects)

---

## 1. Setup & Environment

### Install Required Libraries

```bash
# Create virtual environment
python -m venv llm-env
source llm-env/bin/activate  # On Windows: llm-env\Scripts\activate

# Install core libraries
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate
pip install sentence-transformers
pip install datasets
pip install peft
pip install bitsandbytes
pip install langchain chromadb
pip install fastapi uvicorn
pip install jupyter notebook
```

### Verify Installation

```python
import torch
import transformers
from sentence_transformers import SentenceTransformer

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Transformers version: {transformers.__version__}")
```

---

## 2. Exercise 1: Basic LLM Usage

### Objective
Learn to load and use pre-trained models with Hugging Face Transformers.

### Task 1.1: Load and Generate Text

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load smaller model for practice (GPT-2)
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Move to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# Generate text
prompt = "Once upon a time in a land far away"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

outputs = model.generate(
    inputs["input_ids"],
    max_length=100,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
    num_return_sequences=3  # Generate 3 variations
)

# Decode and print
for i, output in enumerate(outputs):
    text = tokenizer.decode(output, skip_special_tokens=True)
    print(f"\n--- Generation {i+1} ---")
    print(text)
```

### Task 1.2: Experiment with Generation Parameters

```python
def generate_with_params(prompt, temperature, top_p, top_k):
    """Generate text with different parameters"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(
        inputs["input_ids"],
        max_length=50,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=True
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

prompt = "The future of artificial intelligence is"

# Try different settings
print("Low temperature (deterministic):")
print(generate_with_params(prompt, temperature=0.1, top_p=0.9, top_k=50))

print("\nMedium temperature (balanced):")
print(generate_with_params(prompt, temperature=0.7, top_p=0.9, top_k=50))

print("\nHigh temperature (creative):")
print(generate_with_params(prompt, temperature=1.5, top_p=0.9, top_k=50))
```

### Task 1.3: Token Analysis

```python
def analyze_tokens(text):
    """Analyze tokenization"""
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)
    
    print(f"Original text: {text}")
    print(f"Number of tokens: {len(tokens)}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {token_ids}")
    
    # Decode each token
    print("\nToken-by-token decoding:")
    for token, token_id in zip(tokens, token_ids):
        decoded = tokenizer.decode([token_id])
        print(f"  {token:20s} (ID: {token_id:6d}) → '{decoded}'")

# Test with different texts
analyze_tokens("Hello, how are you?")
analyze_tokens("Tokenization is fascinating!")
analyze_tokens("uncommonword12345")
```

**Questions to Answer**:
1. How does temperature affect output diversity?
2. What happens with very high temperature (>2.0)?
3. How many tokens is "Hello world"?
4. How are rare words tokenized?

---

## 3. Exercise 2: Prompt Engineering

### Objective
Master prompt engineering techniques.

### Task 2.1: Zero-Shot vs Few-Shot

```python
def test_prompting(prompt):
    """Test different prompting strategies"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        inputs["input_ids"],
        max_length=len(inputs["input_ids"][0]) + 50,
        temperature=0.3,  # Lower for more consistent results
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Zero-shot
zero_shot = """
Classify the sentiment of this review:
Review: "This product is amazing! I love it!"
Sentiment:"""

print("Zero-shot:")
print(test_prompting(zero_shot))

# Few-shot
few_shot = """
Classify the sentiment of reviews:

Review: "Terrible quality, waste of money"
Sentiment: Negative

Review: "It's okay, nothing special"
Sentiment: Neutral

Review: "Absolutely fantastic! Best purchase ever"
Sentiment: Positive

Review: "This product is amazing! I love it!"
Sentiment:"""

print("\nFew-shot:")
print(test_prompting(few_shot))
```

### Task 2.2: Chain-of-Thought Prompting

```python
# Without CoT
without_cot = """
Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. 
Each can has 3 tennis balls. How many tennis balls does he have now?
A:"""

print("Without Chain-of-Thought:")
print(test_prompting(without_cot))

# With CoT
with_cot = """
Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. 
Each can has 3 tennis balls. How many tennis balls does he have now?
A: Let's think step by step.
- Roger starts with 5 tennis balls
- He buys 2 cans
- Each can has 3 balls, so 2 cans = 2 × 3 = 6 balls
- Total = 5 + 6 = 11 balls
Therefore, Roger has 11 tennis balls.

Q: Sarah has 8 apples. She gives 3 to her friend and buys 5 more. 
How many apples does she have now?
A: Let's think step by step."""

print("\nWith Chain-of-Thought:")
print(test_prompting(with_cot))
```

### Task 2.3: Role Prompting

```python
def role_prompt(role, task):
    """Test role-based prompting"""
    prompt = f"""You are {role}.

{task}

Response:"""
    return test_prompting(prompt)

task = "Explain what a neural network is."

print("No role:")
print(test_prompting(f"{task}\n\nExplanation:"))

print("\n" + "="*50)
print("As expert:")
print(role_prompt("an expert AI researcher", task))

print("\n" + "="*50)
print("As teacher:")
print(role_prompt("a patient teacher explaining to a 10-year-old", task))
```

**Exercise**:
Create prompts for:
1. Text summarization
2. Code generation
3. Question answering
4. Creative writing

---

## 4. Exercise 3: Fine-Tuning with LoRA

### Objective
Fine-tune a model efficiently using LoRA.

### Task 3.1: Prepare Dataset

```python
from datasets import Dataset

# Create sample dataset (replace with your data)
data = {
    "instruction": [
        "Translate to French",
        "Translate to French",
        "Translate to Spanish",
        "Summarize this text",
    ],
    "input": [
        "Hello, how are you?",
        "Good morning",
        "Thank you very much",
        "Artificial intelligence is transforming the world...",
    ],
    "output": [
        "Bonjour, comment allez-vous?",
        "Bonjour",
        "Muchas gracias",
        "AI is changing the world.",
    ]
}

dataset = Dataset.from_dict(data)

# Format for training
def format_instruction(example):
    return {
        "text": f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Output:\n{example['output']}"
    }

formatted_dataset = dataset.map(format_instruction)
print(formatted_dataset[0]["text"])
```

### Task 3.2: Setup LoRA

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer

# Load base model
model_name = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_name)

# Configure LoRA
lora_config = LoraConfig(
    r=8,  # Rank (lower = fewer parameters)
    lora_alpha=16,
    target_modules=["c_attn"],  # GPT-2 attention modules
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: ~300K || all params: ~124M || trainable%: 0.24%
```

### Task 3.3: Train

```python
# Tokenize dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

tokenized_dataset = formatted_dataset.map(
    tokenize_function,
    remove_columns=formatted_dataset.column_names
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./lora-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Train
trainer.train()

# Save LoRA weights (only ~1-2MB!)
model.save_pretrained("./lora-weights")
```

### Task 3.4: Inference with Fine-Tuned Model

```python
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("gpt2")

# Load LoRA weights
model = PeftModel.from_pretrained(base_model, "./lora-weights")

# Test
prompt = "### Instruction:\nTranslate to French\n\n### Input:\nGood evening\n\n### Output:\n"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
```

**Exercise**:
1. Create your own dataset (10+ examples)
2. Fine-tune on your task
3. Compare before/after fine-tuning
4. Experiment with different LoRA ranks (r=4, 8, 16)

---

## 5. Exercise 4: Building a RAG System

### Objective
Build a complete RAG system from scratch.

### Task 4.1: Prepare Documents

```python
# Sample documents
documents = [
    "Python is a high-level programming language known for its simplicity and readability. It was created by Guido van Rossum and first released in 1991.",
    "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
    "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes called neurons organized in layers.",
    "Deep learning is a subset of machine learning that uses neural networks with multiple layers. It has achieved remarkable results in image recognition and natural language processing.",
    "Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language. It enables machines to understand, interpret, and generate human language.",
]
```

### Task 4.2: Chunk and Embed

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Simple chunking (already chunked in this example)
chunks = documents

# Generate embeddings
embeddings = embedding_model.encode(chunks)
print(f"Embedding shape: {embeddings.shape}")  # (5, 384)
```

### Task 4.3: Build Vector Store

```python
import chromadb

# Initialize Chroma
client = chromadb.Client()
collection = client.create_collection("knowledge_base")

# Add documents
collection.add(
    documents=chunks,
    embeddings=embeddings.tolist(),
    ids=[f"doc_{i}" for i in range(len(chunks))],
    metadatas=[{"source": "textbook", "index": i} for i in range(len(chunks))]
)

print(f"Added {len(chunks)} documents to vector store")
```

### Task 4.4: Retrieval Function

```python
def retrieve(query, top_k=3):
    """Retrieve most relevant documents"""
    # Embed query
    query_embedding = embedding_model.encode([query])
    
    # Search
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )
    
    return results['documents'][0], results['distances'][0]

# Test retrieval
query = "What is deep learning?"
docs, distances = retrieve(query)

print(f"Query: {query}\n")
for i, (doc, dist) in enumerate(zip(docs, distances)):
    print(f"Result {i+1} (distance: {dist:.4f}):")
    print(f"  {doc}\n")
```

### Task 4.5: RAG Generation

```python
def rag_generate(query):
    """RAG: Retrieve + Generate"""
    # Retrieve relevant documents
    retrieved_docs, _ = retrieve(query, top_k=2)
    
    # Construct prompt
    context = "\n\n".join(retrieved_docs)
    prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {query}

Answer:"""
    
    # Generate
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        inputs["input_ids"],
        max_length=len(inputs["input_ids"][0]) + 100,
        temperature=0.7,
        do_sample=True
    )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the answer part
    answer = answer.split("Answer:")[-1].strip()
    
    return answer, retrieved_docs

# Test RAG
questions = [
    "What is deep learning?",
    "Who created Python?",
    "What is NLP?",
]

for q in questions:
    answer, sources = rag_generate(q)
    print(f"Q: {q}")
    print(f"A: {answer}")
    print(f"Sources: {len(sources)} documents\n")
```

### Task 4.6: Advanced RAG with LangChain

```python
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Split documents
splits = text_splitter.create_documents(documents)

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create vector store
vectorstore = Chroma.from_documents(splits, embeddings)

# Create LLM pipeline
pipe = pipeline(
    "text-generation",
    model="gpt2",
    max_length=512,
    temperature=0.7
)
llm = HuggingFacePipeline(pipeline=pipe)

# Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
    return_source_documents=True
)

# Query
result = qa_chain("What is machine learning?")
print(f"Answer: {result['result']}")
print(f"Sources: {len(result['source_documents'])} documents")
```

**Exercise**:
1. Add your own documents (PDFs, text files)
2. Implement hybrid search (keyword + semantic)
3. Add reranking
4. Implement citation tracking

---

## 6. Exercise 5: Model Optimization

### Objective
Learn to optimize models for faster inference.

### Task 5.1: Quantization

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# Load model in 8-bit
model_8bit = AutoModelForCausalLM.from_pretrained(
    "gpt2",
    load_in_8bit=True,
    device_map="auto"
)

# Load model in 4-bit
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

model_4bit = AutoModelForCausalLM.from_pretrained(
    "gpt2",
    quantization_config=nf4_config,
    device_map="auto"
)

# Compare sizes
import os

def get_model_size(model):
    """Estimate model size in MB"""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024**2)

print(f"8-bit model size: {get_model_size(model_8bit):.2f} MB")
print(f"4-bit model size: {get_model_size(model_4bit):.2f} MB")
```

### Task 5.2: Benchmark Inference Speed

```python
import time

def benchmark_generation(model, prompt, num_runs=10):
    """Benchmark generation speed"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Warmup
    _ = model.generate(**inputs, max_length=50)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = model.generate(**inputs, max_length=50)
        times.append(time.time() - start)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    
    return avg_time, std_time

prompt = "The future of AI is"

# Benchmark different models
print("Benchmarking inference speed...")
avg_8bit, std_8bit = benchmark_generation(model_8bit, prompt)
avg_4bit, std_4bit = benchmark_generation(model_4bit, prompt)

print(f"8-bit: {avg_8bit:.3f}s ± {std_8bit:.3f}s")
print(f"4-bit: {avg_4bit:.3f}s ± {std_4bit:.3f}s")
print(f"Speedup: {avg_8bit/avg_4bit:.2f}x")
```

### Task 5.3: Batch Processing

```python
def generate_batch(prompts, batch_size=4):
    """Generate for multiple prompts efficiently"""
    results = []
    
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)
        
        # Generate
        outputs = model.generate(
            **inputs,
            max_length=50,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # Decode
        texts = [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
        results.extend(texts)
    
    return results

# Test
prompts = [
    "The weather today is",
    "My favorite food is",
    "The best way to learn is",
    "Technology has changed",
]

# Sequential vs Batch
start = time.time()
sequential = [generate_with_params(p, 0.7, 0.9, 50) for p in prompts]
sequential_time = time.time() - start

start = time.time()
batch = generate_batch(prompts, batch_size=4)
batch_time = time.time() - start

print(f"Sequential: {sequential_time:.3f}s")
print(f"Batch: {batch_time:.3f}s")
print(f"Speedup: {sequential_time/batch_time:.2f}x")
```

**Exercise**:
1. Compare FP32 vs FP16 vs INT8 vs INT4
2. Measure quality degradation (perplexity)
3. Test different batch sizes
4. Profile memory usage

---

## 7. Exercise 6: Deployment API

### Objective
Deploy a model as a REST API.

### Task 6.1: Basic FastAPI Server

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="LLM API")

# Load model (do this once at startup)
@app.on_event("startup")
async def load_model():
    global model, tokenizer
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")

class GenerateRequest(BaseModel):
    prompt: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.9

class GenerateResponse(BaseModel):
    generated_text: str
    num_tokens: int

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    try:
        inputs = tokenizer(request.prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.to("cuda")
        
        outputs = model.generate(
            inputs["input_ids"],
            max_length=request.max_length,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=True
        )
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return GenerateResponse(
            generated_text=text,
            num_tokens=len(outputs[0])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}

# Run: uvicorn script_name:app --host 0.0.0.0 --port 8000
```

### Task 6.2: Test the API

```python
import requests

# Test health endpoint
response = requests.get("http://localhost:8000/health")
print(response.json())

# Test generation
response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "Once upon a time",
        "max_length": 50,
        "temperature": 0.7
    }
)
print(response.json())
```

### Task 6.3: Add Streaming

```python
from fastapi.responses import StreamingResponse
import json

@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest):
    async def generate_tokens():
        inputs = tokenizer(request.prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.to("cuda")
        
        # Generate token by token
        for _ in range(request.max_length):
            outputs = model.generate(
                inputs["input_ids"],
                max_length=inputs["input_ids"].shape[1] + 1,
                do_sample=True,
                temperature=request.temperature
            )
            
            new_token = outputs[0, -1:]
            token_text = tokenizer.decode(new_token, skip_special_tokens=True)
            
            yield f"data: {json.dumps({'token': token_text})}\n\n"
            
            inputs["input_ids"] = outputs
            
            if new_token.item() == tokenizer.eos_token_id:
                break
    
    return StreamingResponse(
        generate_tokens(),
        media_type="text/event-stream"
    )
```

**Exercise**:
1. Add authentication
2. Implement rate limiting
3. Add caching
4. Monitor metrics (latency, throughput)
5. Add RAG endpoint

---

## 8. Mini Projects

### Project 1: Sentiment Analysis Classifier

**Goal**: Fine-tune a model for sentiment classification

**Steps**:
1. Load IMDB or Twitter sentiment dataset
2. Fine-tune BERT or GPT-2 with LoRA
3. Evaluate accuracy
4. Deploy as API
5. Create simple web interface

### Project 2: Document Q&A System

**Goal**: Build a RAG system for your documents

**Steps**:
1. Collect documents (PDFs, text files)
2. Implement chunking strategy
3. Build vector database
4. Implement retrieval + generation
5. Add citation tracking
6. Create web interface

### Project 3: Code Assistant

**Goal**: Build a coding assistant

**Steps**:
1. Use CodeLlama or StarCoder
2. Implement code completion
3. Add code explanation feature
4. Add bug detection
5. Create VS Code extension (optional)

### Project 4: Chatbot with Memory

**Goal**: Build a conversational chatbot

**Steps**:
1. Implement conversation history
2. Add RAG for knowledge
3. Implement persona/role
4. Add safety filters
5. Deploy with web interface

### Project 5: Model Optimization Pipeline

**Goal**: Create a model optimization pipeline

**Steps**:
1. Benchmark baseline model
2. Apply quantization (8-bit, 4-bit)
3. Implement batching
4. Add caching
5. Compare performance metrics
6. Document tradeoffs

---

## 🎯 Key Takeaways

1. **Hands-on practice** is essential for mastering LLMs
2. **Start small**: Use GPT-2 or small models for learning
3. **Experiment**: Try different parameters and techniques
4. **Measure**: Always benchmark and compare
5. **Build projects**: Apply knowledge to real problems
6. **Iterate**: Continuously improve your implementations

---

## 📝 Practice Checklist

- [ ] Successfully loaded and used a pre-trained model
- [ ] Experimented with generation parameters
- [ ] Implemented zero-shot and few-shot prompting
- [ ] Tried chain-of-thought prompting
- [ ] Fine-tuned a model with LoRA
- [ ] Built a complete RAG system
- [ ] Implemented quantization
- [ ] Benchmarked inference speed
- [ ] Created a REST API for model serving
- [ ] Completed at least one mini project

---

**Next**: Move to [07-EXAM-PREP-QUESTIONS.md](07-EXAM-PREP-QUESTIONS.md) for comprehensive practice questions!

