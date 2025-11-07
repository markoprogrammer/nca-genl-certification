# Python Libraries & LLM Deployment
**NCA-GENL Study Guide - Module 5**

---

## 📚 Table of Contents
1. [Python Essentials for LLMs](#python-essentials-for-llms)
2. [Key Libraries](#key-libraries)
3. [NVIDIA Tools](#nvidia-tools)
4. [LLM Deployment](#llm-deployment)
5. [Optimization Techniques](#optimization-techniques)
6. [Practice Questions](#practice-questions)

---

## 1. Python Essentials for LLMs

### Core Python Concepts

#### **NumPy - Numerical Computing**
```python
import numpy as np

# Arrays and tensors
array = np.array([1, 2, 3, 4])
matrix = np.array([[1, 2], [3, 4]])

# Operations
dot_product = np.dot(array1, array2)
matrix_mult = np.matmul(matrix1, matrix2)

# Broadcasting
result = array + 10  # Adds 10 to each element
```

**Why Important**: Foundation for tensor operations

#### **Pandas - Data Manipulation**
```python
import pandas as pd

# DataFrames for structured data
df = pd.read_csv('data.csv')
df = df[df['quality'] > 0.8]  # Filter
df['new_col'] = df['col1'] + df['col2']  # Transform

# Useful for data preprocessing
```

#### **Async/Await - Concurrent Operations**
```python
import asyncio

async def process_batch(texts):
    tasks = [llm.generate_async(text) for text in texts]
    results = await asyncio.gather(*tasks)
    return results

# Run async code
results = asyncio.run(process_batch(texts))
```

**Why Important**: Efficient API calls, parallel processing

---

## 2. Key Libraries

### PyTorch

**The dominant framework for LLMs**

#### **Basics**
```python
import torch

# Tensors (like NumPy but with GPU support)
tensor = torch.tensor([1, 2, 3])
tensor_gpu = tensor.to('cuda')  # Move to GPU

# Automatic differentiation
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.backward()  # Compute gradients
print(x.grad)  # dy/dx = 2x = 4
```

#### **Neural Networks**
```python
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(768, 256)
        self.linear2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.linear2(x)
        return x

model = SimpleModel()
output = model(input_tensor)
```

#### **Training Loop**
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        outputs = model(batch['input'])
        loss = criterion(outputs, batch['labels'])
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Hugging Face Transformers ⭐

**The standard library for working with LLMs**

#### **Loading Models**
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model and tokenizer
model_name = "meta-llama/Llama-2-7b-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
```

#### **Tokenization**
```python
# Encode text to tokens
text = "Hello, how are you?"
tokens = tokenizer.encode(text)
# [1, 15043, 29892, 920, 526, 366, 29973]

# Decode tokens back to text
decoded = tokenizer.decode(tokens)

# Batch tokenization
batch = tokenizer(
    ["Text 1", "Text 2"],
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)
```

#### **Generation**
```python
# Generate text
input_ids = tokenizer.encode("Once upon a time", return_tensors="pt")
output = model.generate(
    input_ids,
    max_length=100,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)
generated_text = tokenizer.decode(output[0])
```

#### **Fine-Tuning**
```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-5,
    logging_steps=100,
    save_steps=500
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset
)

trainer.train()
```

#### **PEFT (Parameter-Efficient Fine-Tuning)**
```python
from peft import LoraConfig, get_peft_model

# Configure LoRA
lora_config = LoraConfig(
    r=16,  # Rank
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA to model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.06
```

### LangChain

**Framework for building LLM applications**

#### **Basic Chain**
```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Create prompt template
template = "Translate {text} to {language}"
prompt = PromptTemplate(
    input_variables=["text", "language"],
    template=template
)

# Create chain
llm = OpenAI(temperature=0)
chain = LLMChain(llm=llm, prompt=prompt)

# Run
result = chain.run(text="Hello world", language="French")
```

#### **RAG with LangChain**
```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Load and split documents
loader = TextLoader("document.txt")
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)

# Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=OpenAI(),
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

# Query
result = qa_chain("What is the main topic?")
```

#### **Agents**
```python
from langchain.agents import initialize_agent, Tool
from langchain.agents import AgentType

# Define tools
tools = [
    Tool(
        name="Search",
        func=search_function,
        description="Search for information"
    ),
    Tool(
        name="Calculator",
        func=calculator_function,
        description="Perform calculations"
    )
]

# Create agent
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Run
agent.run("What is the population of France times 2?")
```

### LlamaIndex

**Data framework for LLM applications (formerly GPT Index)**

#### **Simple Index**
```python
from llama_index import VectorStoreIndex, SimpleDirectoryReader

# Load documents
documents = SimpleDirectoryReader('data').load_data()

# Create index
index = VectorStoreIndex.from_documents(documents)

# Query
query_engine = index.as_query_engine()
response = query_engine.query("What is the main topic?")
print(response)
```

#### **Advanced RAG**
```python
from llama_index import ServiceContext
from llama_index.llms import OpenAI
from llama_index.embeddings import OpenAIEmbedding

# Configure service context
llm = OpenAI(model="gpt-4", temperature=0)
embed_model = OpenAIEmbedding()
service_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model=embed_model,
    chunk_size=512
)

# Create index with custom context
index = VectorStoreIndex.from_documents(
    documents,
    service_context=service_context
)
```

### Vector Databases

#### **Chroma**
```python
import chromadb
from chromadb.config import Settings

client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_db"
))

collection = client.create_collection("documents")

# Add documents
collection.add(
    documents=["doc1 text", "doc2 text"],
    embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
    ids=["id1", "id2"],
    metadatas=[{"source": "web"}, {"source": "pdf"}]
)

# Query
results = collection.query(
    query_embeddings=[[0.15, 0.25, ...]],
    n_results=5,
    where={"source": "web"}  # Metadata filtering
)
```

#### **FAISS (Facebook AI Similarity Search)**
```python
import faiss
import numpy as np

# Create index
dimension = 768
index = faiss.IndexFlatL2(dimension)  # L2 distance

# Add vectors
vectors = np.random.random((1000, dimension)).astype('float32')
index.add(vectors)

# Search
query = np.random.random((1, dimension)).astype('float32')
distances, indices = index.search(query, k=5)
```

---

## 3. NVIDIA Tools

### NeMo Framework

**NVIDIA's toolkit for building LLM applications**

#### **Key Features**
- Pre-trained models
- Training recipes
- Inference optimization
- Guardrails

#### **Basic Usage**
```python
from nemo.collections.nlp.models import GPTModel

# Load model
model = GPTModel.from_pretrained("gpt-2b-001")

# Generate
response = model.generate(
    inputs=["Once upon a time"],
    max_length=100
)
```

#### **NeMo Guardrails**
```python
# config.yml
rails:
  input:
    flows:
      - check_jailbreak
      - check_toxic_language
  output:
    flows:
      - check_hallucination
      - check_toxic_output

# Python code
from nemoguardrails import RailsConfig, LLMRails

config = RailsConfig.from_path("./config")
rails = LLMRails(config)

response = rails.generate(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

**Guardrails Benefits**:
- Input validation
- Output filtering
- Fact-checking
- Dialog management

### TensorRT

**NVIDIA's inference optimization engine**

#### **What it Does**
- Layer fusion
- Precision calibration (FP16, INT8)
- Kernel auto-tuning
- Memory optimization

#### **Speed Improvements**
- 2-10× faster inference
- Lower latency
- Higher throughput

#### **Usage with LLMs**
```python
# TensorRT-LLM (NVIDIA's LLM inference library)
from tensorrt_llm import LLM

# Build optimized engine
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=1,
    dtype="float16"
)

# Generate (much faster!)
outputs = llm.generate(
    ["Hello, how are you?"],
    max_new_tokens=100
)
```

### Triton Inference Server

**Scalable model serving**

#### **Features**
- Multi-model serving
- Dynamic batching
- Model versioning
- Multiple framework support (PyTorch, TensorFlow, TensorRT)
- HTTP/gRPC APIs

#### **Model Repository Structure**
```
model_repository/
  llama-2-7b/
    config.pbtxt
    1/
      model.plan  # TensorRT engine
```

#### **Config Example**
```protobuf
name: "llama-2-7b"
platform: "tensorrt_llm"
max_batch_size: 8

input [
  {
    name: "input_ids"
    data_type: TYPE_INT32
    dims: [-1]
  }
]

output [
  {
    name: "output_ids"
    data_type: TYPE_INT32
    dims: [-1]
  }
]

instance_group [
  {
    count: 1
    kind: KIND_GPU
  }
]
```

#### **Client Code**
```python
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

# Prepare input
inputs = httpclient.InferInput("input_ids", [1, 10], "INT32")
inputs.set_data_from_numpy(input_array)

# Inference
results = client.infer("llama-2-7b", inputs=[inputs])
output = results.as_numpy("output_ids")
```

### CUDA & cuDNN

**Low-level GPU programming (usually abstracted by frameworks)**

**Key Concepts**:
- **CUDA**: Parallel computing platform
- **cuDNN**: Deep learning primitives library
- **GPU memory management**: Critical for large models

```python
import torch

# Check CUDA availability
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))

# Memory management
torch.cuda.empty_cache()  # Clear cache
print(torch.cuda.memory_allocated())
print(torch.cuda.memory_reserved())
```

---

## 4. LLM Deployment

### Deployment Options

#### **1. Cloud APIs** (Easiest)
```python
# OpenAI
import openai
response = openai.ChatCompletion.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello!"}]
)

# Anthropic Claude
import anthropic
client = anthropic.Client(api_key="...")
response = client.messages.create(
    model="claude-3-opus-20240229",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

**Pros**: No infrastructure, scalable, maintained
**Cons**: Ongoing costs, data privacy, vendor lock-in

#### **2. Self-Hosted (Open-Source Models)**

**vLLM** (Fast inference server)
```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-hf")
sampling_params = SamplingParams(temperature=0.7, top_p=0.9)

outputs = llm.generate(["Hello, how are you?"], sampling_params)
```

**Text Generation Inference (TGI)** by Hugging Face
```bash
# Docker deployment
docker run --gpus all --shm-size 1g -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-2-7b-hf
```

**Ollama** (Local development)
```bash
# Install and run
ollama run llama2

# Python client
import ollama
response = ollama.chat(model='llama2', messages=[
  {'role': 'user', 'content': 'Hello!'}
])
```

**Pros**: Control, privacy, one-time cost
**Cons**: Infrastructure management, scaling complexity

#### **3. Hybrid**
- Use cloud for peak loads
- Self-host for base load
- Best of both worlds

### API Design

#### **RESTful API with FastAPI**
```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7

@app.post("/generate")
async def generate(request: GenerateRequest):
    output = model.generate(
        request.prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature
    )
    return {"generated_text": output}

# Run: uvicorn main:app --host 0.0.0.0 --port 8000
```

#### **Streaming Responses**
```python
from fastapi.responses import StreamingResponse

@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest):
    async def generate_tokens():
        for token in model.generate_stream(request.prompt):
            yield f"data: {token}\n\n"
    
    return StreamingResponse(
        generate_tokens(),
        media_type="text/event-stream"
    )
```

### Load Balancing & Scaling

#### **Horizontal Scaling**
```
Load Balancer
    ↓
[Server 1] [Server 2] [Server 3]
```

**Tools**: Nginx, HAProxy, Kubernetes

#### **Batching**
```python
# Collect requests over short time window
# Process as batch for efficiency
batch = collect_requests(timeout=50ms)
outputs = model.generate_batch(batch)
distribute_responses(outputs)
```

**Dynamic Batching** (Triton feature):
- Automatically batches requests
- Maximizes GPU utilization
- Reduces latency

### Monitoring

**Key Metrics**:
- **Latency**: Time to first token, total generation time
- **Throughput**: Requests per second, tokens per second
- **Resource Usage**: GPU utilization, memory, CPU
- **Error Rate**: Failed requests, timeouts
- **Cost**: Compute cost per request

```python
# Example: Prometheus metrics
from prometheus_client import Counter, Histogram

request_count = Counter('llm_requests_total', 'Total requests')
request_duration = Histogram('llm_request_duration_seconds', 'Request duration')

@app.post("/generate")
async def generate(request: GenerateRequest):
    request_count.inc()
    with request_duration.time():
        output = model.generate(request.prompt)
    return {"generated_text": output}
```

---

## 5. Optimization Techniques

### Quantization

**Reduce precision to save memory and speed up inference**

#### **Precision Levels**
- **FP32** (Float32): Default, highest precision
- **FP16** (Float16): 2× smaller, 2× faster, minimal quality loss
- **INT8**: 4× smaller, 4× faster, slight quality loss
- **INT4**: 8× smaller, 8× faster, noticeable quality loss

#### **Post-Training Quantization**
```python
# bitsandbytes (8-bit)
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    load_in_8bit=True,
    device_map="auto"
)

# 4-bit quantization
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    load_in_4bit=True,
    device_map="auto"
)
```

#### **GPTQ (Generative Pre-trained Transformer Quantization)**
```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",
    device_map="auto",
    trust_remote_code=True
)
```

### Model Pruning

**Remove unnecessary weights**

- **Unstructured**: Remove individual weights
- **Structured**: Remove entire neurons/layers

**Benefits**: Smaller model, faster inference
**Tradeoff**: Some quality loss

### Knowledge Distillation

**Train smaller model to mimic larger model**

```python
# Teacher model (large)
teacher = LargeModel()

# Student model (small)
student = SmallModel()

# Distillation loss
loss = KL_divergence(student_output, teacher_output) + \
       CrossEntropy(student_output, true_labels)
```

**Examples**:
- DistilBERT (66% smaller, 97% performance of BERT)
- TinyLLaMA (1.1B parameters, trained on LLaMA architecture)

### Flash Attention

**Optimized attention computation**

```python
from flash_attn import flash_attn_func

# 2-4× faster, less memory
output = flash_attn_func(q, k, v, causal=True)
```

**Benefits**:
- Faster training and inference
- Enables longer context windows
- Reduced memory usage

### KV Cache Optimization

**Cache key-value pairs in attention**

```python
# Without cache: Recompute for every token
# With cache: Reuse previous computations

# Continuous batching (vLLM)
# - New requests join ongoing generations
# - Maximizes GPU utilization
```

### Model Parallelism

**Split model across multiple GPUs**

#### **Tensor Parallelism**
```python
# Split layers across GPUs
# Each GPU has part of each layer
```

#### **Pipeline Parallelism**
```python
# Different layers on different GPUs
# GPU1: Layers 1-10
# GPU2: Layers 11-20
# GPU3: Layers 21-30
```

#### **Data Parallelism**
```python
# Replicate model on each GPU
# Different data batches
```

**Tools**: DeepSpeed, Megatron-LM, FSDP (Fully Sharded Data Parallel)

---

## 6. Practice Questions

### Question 1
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

### Question 2
**What is the main benefit of LoRA over full fine-tuning?**

A) Better accuracy  
B) Trains only 1-2% of parameters, much faster and cheaper  
C) Works with any model  
D) Requires no data  

<details>
<summary>Answer</summary>
<b>B) Trains only 1-2% of parameters, much faster and cheaper</b>

Explanation: LoRA adds small trainable matrices while keeping the base model frozen, requiring far fewer trainable parameters and computational resources.
</details>

---

### Question 3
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

### Question 4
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

### Question 5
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

### Question 6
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

### Question 7
**What is Flash Attention?**

A) A new model architecture  
B) An optimized attention computation that's faster and uses less memory  
C) A training technique  
D) A tokenization method  

<details>
<summary>Answer</summary>
<b>B) An optimized attention computation that's faster and uses less memory</b>

Explanation: Flash Attention is an optimized attention algorithm that's 2-4× faster and more memory-efficient, enabling longer context windows.
</details>

---

### Question 8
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

### Question 9
**What is the benefit of KV cache in transformer inference?**

A) Reduces training time  
B) Reuses computed key-value pairs, avoiding redundant computation  
C) Improves accuracy  
D) Reduces model size  

<details>
<summary>Answer</summary>
<b>B) Reuses computed key-value pairs, avoiding redundant computation</b>

Explanation: KV cache stores previously computed key-value pairs in attention, eliminating redundant computation during autoregressive generation.
</details>

---

### Question 10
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

## 🎯 Key Takeaways

1. **Hugging Face Transformers**: Standard library for working with LLMs
2. **LoRA/PEFT**: Parameter-efficient fine-tuning (1-2% of parameters)
3. **LangChain**: Framework for building LLM applications
4. **NeMo**: NVIDIA's toolkit for LLM development and deployment
5. **TensorRT**: Optimizes inference speed (2-10× faster)
6. **Triton**: Production model serving with dynamic batching
7. **Quantization**: INT8/INT4 reduces size and speeds inference
8. **Flash Attention**: Faster, more memory-efficient attention
9. **Vector DBs**: Chroma, FAISS, Pinecone for RAG systems
10. **Deployment**: Cloud APIs (easy) vs self-hosted (control)

---

## 📝 Study Checklist

- [ ] Understand PyTorch basics (tensors, autograd, nn.Module)
- [ ] Can use Hugging Face Transformers (load, tokenize, generate)
- [ ] Know how to apply LoRA for efficient fine-tuning
- [ ] Understand LangChain for building LLM applications
- [ ] Familiar with NVIDIA tools (NeMo, TensorRT, Triton)
- [ ] Know quantization techniques and tradeoffs
- [ ] Understand deployment options (APIs, self-hosted, hybrid)
- [ ] Can design REST APIs for LLM services
- [ ] Know optimization techniques (quantization, pruning, distillation)
- [ ] Understand scaling strategies (batching, parallelism)

---

**Next**: Move to [06-HANDS-ON-EXERCISES.md](06-HANDS-ON-EXERCISES.md) for practical coding exercises!

