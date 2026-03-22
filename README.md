Here is your rigorous, 100% hands-on, local-first 90-day AI Engineering plan. 

**Pre-requisites:** Open **PowerShell as Administrator**. You will use this same window for your daily work.

### Phase 1: Environment & Foundations
**Day 1: Toolchain Setup**
```powershell
winget install --id Git.Git -e --source winget
winget install --id Microsoft.VisualStudioCode -e --source winget
winget install --id astral-sh.uv -e --source winget
winget install --id Ollama.Ollama -e --source winget
mkdir C:\AI_90Days; cd C:\AI_90Days
uv init
uv venv
.\.venv\Scripts\activate
```

**Day 2: Async Python (Crucial for AI APIs)**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add aiohttp
```
Create `day2.py` in VS Code (`code day2.py`):
```python
import asyncio, aiohttp, time
async def fetch(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()
async def main():
    start = time.time()
    urls = ["https://example.com"] * 10
    tasks = [fetch(u) for u in urls]
    await asyncio.gather(*tasks)
    print(f"Async took {time.time() - start:.2f}s")
asyncio.run(main())
```
```powershell
python day2.py
```

**Day 3: Matrix Operations (Numpy)**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add numpy
```
Create `day3.py`:
```python
import numpy as np
# 3D Tensor (Batch, Sequence, Embed Dimension)
tensor = np.random.rand(2, 4, 8) 
weights = np.random.rand(8, 4)
# Batch matrix multiplication (Dot product)
output = np.einsum('bse,ed->bsd', tensor, weights)
print(output.shape) # Should be (2, 4, 4)
```
```powershell
python day3.py
```

**Day 4: Data Handling (Pandas)**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add pandas
```
Create `day4.py`:
```python
import pandas as pd
data = {'text': ['buy now!', 'hello world', 'free money'], 'label': [1, 0, 1]}
df = pd.DataFrame(data)
df['word_count'] = df['text'].apply(lambda x: len(x.split()))
df.to_parquet('dataset.parquet')
print(pd.read_parquet('dataset.parquet').head())
```
```powershell
python day4.py
```

**Day 5: Local Machine Learning (Scikit-Learn)**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add scikit-learn
```
Create `day5.py`:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
df = pd.read_parquet('dataset.parquet')
vec = TfidfVectorizer()
X = vec.fit_transform(df['text'])
model = LogisticRegression().fit(X, df['label'])
print("Prediction:", model.predict(vec.transform(["claim your free prize"])))
```
```powershell
python day5.py
```

### Phase 2: PyTorch & Deep Learning
**Day 6: PyTorch Installation & Tensors**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
Create `day6.py`:
```python
import torch
x = torch.randn(3, 3, requires_grad=True)
y = x @ x.T
loss = y.sum()
loss.backward()
print("Gradients:\n", x.grad)
```
```powershell
python day6.py
```

**Day 7: PyTorch Datasets & DataLoaders**
Create `day7.py`:
```python
import torch
from torch.utils.data import Dataset, DataLoader
class DummyData(Dataset):
    def __len__(self): return 100
    def __getitem__(self, idx): return torch.randn(10), torch.tensor([1.0])
loader = DataLoader(DummyData(), batch_size=16, shuffle=True)
for batch_x, batch_y in loader:
    print(batch_x.shape, batch_y.shape)
    break
```
```powershell
python day7.py
```

**Day 8: Building a Neural Network**
Create `day8.py`:
```python
import torch, torch.nn as nn
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.layers(x)
model = SimpleMLP()
print(model(torch.randn(5, 10)).shape) # (5, 1)
```
```powershell
python day8.py
```

**Day 9: Training Loop**
Create `day9.py` (combines Day 7 & 8):
```python
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
X, y = torch.randn(100, 10), torch.randn(100, 1)
loader = DataLoader(TensorDataset(X, y), batch_size=16)
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
opt = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()
for epoch in range(5):
    for bx, by in loader:
        opt.zero_grad()
        loss = loss_fn(model(bx), by)
        loss.backward()
        opt.step()
    print(f"Epoch {epoch} Loss: {loss.item():.4f}")
torch.save(model.state_dict(), "model.pth")
```
```powershell
python day9.py
```

**Day 10: Model Inference & Loading**
Create `day10.py`:
```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
model.load_state_dict(torch.load("model.pth"))
model.eval() # Crucial for inference
with torch.no_grad():
    print("Inference:", model(torch.randn(1, 10)).item())
```
```powershell
python day10.py
```

### Phase 3: Hugging Face & NLP
**Day 11: Transformers Setup & Pipelines**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add transformers
```
Create `day11.py`:
```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
print(classifier("I absolutely love running models locally!"))
```
```powershell
python day11.py
```

**Day 12: Tokenizers Deep Dive**
Create `day12.py`:
```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
encoded = tok("AI Engineering is fun")
print("Tokens:", encoded['input_ids'])
print("Decoded:", tok.decode(encoded['input_ids']))
```
```powershell
python day12.py
```

**Day 13: Local Causal LM Inference**
Create `day13.py`:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model_name = "sshleifer/tiny-gpt2" # Tiny model for speed
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
inputs = tok("Once upon a time", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=10)
print(tok.decode(outputs[0]))
```
```powershell
python day13.py
```

**Day 14: Hugging Face Datasets**
```powershell
uv add datasets
```
Create `day14.py`:
```python
from datasets import load_dataset
ds = load_dataset("rotten_tomatoes", split="train[:100]")
print(ds[0])
ds = ds.map(lambda x: {"length": len(x["text"].split())})
print("Lengths:", ds['length'][:5])
```
```powershell
python day14.py
```

**Day 15: Fine-Tuning Prep (Trainer API)**
```powershell
uv add accelerate
```
Create `day15.py`:
```python
from transformers import TrainingArguments, Trainer
args = TrainingArguments(output_dir="./results", per_device_train_batch_size=4, max_steps=10)
print("Training args ready. Output dir:", args.output_dir)
```
```powershell
python day15.py
```

### Phase 4: Local LLMs with Ollama
**Day 16: Pulling & Running Local LLMs**
```powershell
# Open a NEW PowerShell tab to start Ollama server
ollama serve
# Go back to your MAIN PowerShell tab
ollama pull phi3:mini
ollama run phi3:mini "Write a python script to reverse a string"
```
*(Hit Ctrl+D to exit Ollama chat)*

**Day 17: Ollama Python Library**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add ollama
```
Create `day17.py`:
```python
import ollama
response = ollama.chat(model='phi3:mini', messages=[
  {'role': 'user', 'content': 'Explain backpropagation in 1 sentence.'}
])
print(response['message']['content'])
```
```powershell
python day17.py
```

**Day 18: Streaming LLM Outputs**
Create `day18.py`:
```python
import ollama
import sys
stream = ollama.chat(model='phi3:mini', messages=[{'role': 'user', 'content': 'Write a haiku about AI'}], stream=True)
for chunk in stream:
    sys.stdout.write(chunk['message']['content'])
    sys.stdout.flush()
```
```powershell
python day18.py
```

**Day 19: System Prompts & Personas**
Create `day19.py`:
```python
import ollama
msgs = [
    {'role': 'system', 'content': 'You are a pirate. Only speak in pirate slang.'},
    {'role': 'user', 'content': 'How do I learn Python?'}
]
print(ollama.chat(model='phi3:mini', messages=msgs)['message']['content'])
```
```powershell
python day19.py
```

**Day 20: JSON Mode (Structured Outputs)**
Create `day20.py`:
```python
import ollama
prompt = "Extract user data: John Doe is 28 years old and works as a Plumber. Output strictly JSON with keys name, age, job."
res = ollama.chat(model='phi3:mini', messages=[{'role': 'user', 'content': prompt}], format='json')
print(res['message']['content'])
```
```powershell
python day20.py
```

### Phase 5: Vector Databases & Embeddings
**Day 21: Local Embeddings Setup**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add sentence-transformers
```
Create `day21.py`:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(["I love AI", "Machine learning is great"])
print("Shape:", embeddings.shape)
```
```powershell
python day21.py
```

**Day 22: Cosine Similarity**
Create `day22.py`:
```python
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer("all-MiniLM-L6-v2")
e1 = model.encode("The cat sits outside")
e2 = model.encode("A feline is resting outdoors")
print("Similarity:", util.cos_sim(e1, e2).item())
```
```powershell
python day22.py
```

**Day 23: ChromaDB Setup**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add chromadb
```
Create `day23.py`:
```python
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.create_collection(name="test_collection")
collection.add(documents=["This is a document"], ids=["id1"])
print("Count:", collection.count())
```
```powershell
python day23.py
```

**Day 24: Vector Search with Chroma**
Create `day24.py`:
```python
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_collection("test_collection")
col.add(documents=["Python is a language", "Dogs are animals"], ids=["id2", "id3"])
results = col.query(query_texts=["Tell me about programming"], n_results=1)
print(results['documents'])
```
```powershell
python day24.py
```

**Day 25: Chunking Text**
Create `day25.py`:
```python
text = "AI is transforming the world. " * 50
chunk_size = 100
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
print(f"Created {len(chunks)} chunks.")
```
```powershell
python day25.py
```

### Phase 6: RAG & LangChain
**Day 26: LangChain Core**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add langchain langchain-community langchain-ollama
```
Create `day26.py`:
```python
from langchain_ollama import OllamaLLM
llm = OllamaLLM(model="phi3:mini")
print(llm.invoke("What is 2+2?"))
```
```powershell
python day26.py
```

**Day 27: Prompt Templates**
Create `day27.py`:
```python
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
template = PromptTemplate.from_template("Translate the following to {language}: {text}")
chain = template | OllamaLLM(model="phi3:mini")
print(chain.invoke({"language": "French", "text": "Hello, how are you?"}))
```
```powershell
python day27.py
```

**Day 28: Document Loaders (PDFs)**
```powershell
uv add pypdf
```
Create `day28.py`:
```python
from langchain_community.document_loaders import PyPDFLoader
# Put a sample PDF in the folder named 'sample.pdf'
with open("sample.pdf", "wb") as f: f.write(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n") # dummy pdf
try:
    loader = PyPDFLoader("sample.pdf")
    docs = loader.load()
    print("Loaded pages:", len(docs))
except Exception as e:
    print("PDF parse error (expected with dummy PDF):", e)
```
```powershell
python day28.py
```

**Day 29: LangChain Text Splitters**
Create `day29.py`:
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
text = "Chapter 1.\n\nAI is cool.\n\nChapter 2.\n\nVery cool."
splitter = RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=5)
print(splitter.split_text(text))
```
```powershell
python day29.py
```

**Day 30: LangChain Embeddings Wrapper**
```powershell
uv add langchain-huggingface
```
Create `day30.py`:
```python
from langchain_huggingface import HuggingFaceEmbeddings
emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print(len(emb.embed_query("Test query"))) # 384
```
```powershell
python day30.py
```

**Day 31: LangChain + ChromaDB Integration**
```powershell
uv add langchain-chroma
```
Create `day31.py`:
```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma.from_texts(["Local RAG is fast", "Cloud is expensive"], emb, persist_directory="./lc_chroma")
print(db.similarity_search("Tell me about local execution")[0].page_content)
```
```powershell
python day31.py
```

**Day 32: Simple RAG Chain**
Create `day32.py`:
```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

db = Chroma(persist_directory="./lc_chroma", embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
llm = OllamaLLM(model="phi3:mini")
prompt = ChatPromptTemplate.from_template("Context: {context}\n\nQuestion: {input}\n\nAnswer:")
doc_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(db.as_retriever(), doc_chain)
print(rag_chain.invoke({"input": "Is cloud cheap?"})["answer"])
```
```powershell
python day32.py
```

**Day 33: Memory in Chains**
Create `day33.py`:
```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
history = InMemoryChatMessageHistory()
history.add_message(HumanMessage(content="Hi, I'm Bob"))
history.add_message(AIMessage(content="Hello Bob!"))
print(history.messages)
```
```powershell
python day33.py
```

**Day 34: Conversational RAG Prep**
Create `day34.py`:
```python
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])
print(prompt.format(history=[], input="test"))
```
```powershell
python day34.py
```

**Day 35: Building a Conversational Loop**
Create `day35.py`:
```python
from langchain_ollama import OllamaLLM
llm = OllamaLLM(model="phi3:mini")
history = []
while True:
    user = input("You: ")
    if user == "exit": break
    history.append(f"User: {user}")
    prompt = "\n".join(history) + "\nAI:"
    res = llm.invoke(prompt)
    print(f"AI: {res}")
    history.append(f"AI: {res}")
```
```powershell
python day35.py
```

### Phase 7: Advanced RAG
**Day 36: Multi-Query Retriever**
Create `day36.py`:
```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_ollama import OllamaLLM
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
db = Chroma(persist_directory="./lc_chroma", embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
llm = OllamaLLM(model="phi3:mini")
retriever = MultiQueryRetriever.from_llm(retriever=db.as_retriever(), llm=llm)
docs = retriever.invoke("Cost of cloud")
print([d.page_content for d in docs])
```
```powershell
python day36.py
```

**Day 37: Context Compression Retriever**
```powershell
uv add rank_bm25
```
Create `day37.py`:
```python
from langchain.retrievers import BM25Retriever
retriever = BM25Retriever.from_texts(["Apple is a fruit", "Apple is a tech company", "Banana is yellow"])
print(retriever.invoke("Apple tech")[0].page_content)
```
```powershell
python day37.py
```

**Day 38: Ensemble Retriever (Hybrid Search)**
Create `day38.py`:
```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
bm25 = BM25Retriever.from_texts(["RAG is retrieval augmented generation", "AI agents use tools"])
db = Chroma.from_texts(["RAG is retrieval augmented generation", "AI agents use tools"], HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
ensemble = EnsembleRetriever(retrievers=[bm25, db.as_retriever()], weights=[0.5, 0.5])
print(ensemble.invoke("RAG")[0].page_content)
```
```powershell
python day38.py
```

**Day 39: Evaluating RAG (RAGAS Setup)**
```powershell
uv add ragas
```
Create `day39.py`:
```python
from datasets import Dataset
data_samples = {'question': ['What is RAG?'], 'answer': ['RAG augments generation.'], 'contexts': [['RAG is a technique.']], 'ground_truth': ['RAG is a method.']}
ds = Dataset.from_dict(data_samples)
print("Ragas Evaluation dataset ready.")
```
```powershell
python day39.py
```

**Day 40: Self-Correction Prompting**
Create `day40.py`:
```python
from langchain_ollama import OllamaLLM
llm = OllamaLLM(model="phi3:mini")
res = llm.invoke("Write 2 sentences about dogs. Then, review if you wrote exactly 2 sentences. If not, fix it.")
print(res)
```
```powershell
python day40.py
```

### Phase 8: Agents & Tool Calling
**Day 41: Defining a Python Tool**
Create `day41.py`:
```python
from langchain_core.tools import tool
@tool
def get_weather(location: str) -> str:
    """Returns the weather for a location."""
    return f"It is sunny in {location}."
print(get_weather.invoke({"location": "London"}))
```
```powershell
python day41.py
```

**Day 42: Binding Tools to LLM**
*Note: We need a model that supports tools natively in Ollama. Pull Llama3.1.*
```powershell
ollama pull llama3.1
```
Create `day42.py`:
```python
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
@tool
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b
llm = ChatOllama(model="llama3.1").bind_tools([add])
print(llm.invoke("What is 5 + 7?").tool_calls)
```
```powershell
python day42.py
```

**Day 43: Executing the Tool Call**
Create `day43.py`:
```python
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
@tool
def multiply(a: int, b: int) -> int:
    """Multiplies two numbers."""
    return a * b
llm = ChatOllama(model="llama3.1").bind_tools([multiply])
msg = llm.invoke("Multiply 4 by 8")
if msg.tool_calls:
    call = msg.tool_calls[0]
    result = multiply.invoke(call['args'])
    print(f"Executed {call['name']} -> {result}")
```
```powershell
python day43.py
```

**Day 44: LangGraph Setup**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add langgraph
```
Create `day44.py`:
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict
class State(TypedDict): text: str
def node1(state: State): return {"text": state["text"] + " World"}
workflow = StateGraph(State)
workflow.add_node("n1", node1)
workflow.set_entry_point("n1")
workflow.add_edge("n1", END)
app = workflow.compile()
print(app.invoke({"text": "Hello"}))
```
```powershell
python day44.py
```

**Day 45: LangGraph Conditional Edges**
Create `day45.py`:
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict
class State(TypedDict): num: int
def check(state: State): return "even" if state["num"] % 2 == 0 else "odd"
def make_even(state: State): return {"num": state["num"] + 1}
workflow = StateGraph(State)
workflow.add_node("fix", make_even)
workflow.set_entry_point("fix")
workflow.add_conditional_edges("fix", check, {"even": END, "odd": "fix"})
app = workflow.compile()
print(app.invoke({"num": 3}))
```
```powershell
python day45.py
```

**Days 46-50: Build an Autonomous Researcher Agent**
*(Run these consecutively to build a multi-file project)*

**Day 46: Web Search Tool**
```powershell
uv add duckduckgo-search
```
Create `day46.py`:
```python
from langchain_community.tools import DuckDuckGoSearchRun
search = DuckDuckGoSearchRun()
print(search.invoke("Who won the last Super Bowl?"))
```
```powershell
python day46.py
```

**Day 47: Agent State Definition**
Create `day47.py`:
```python
from typing import TypedDict, Annotated
import operator
class AgentState(TypedDict):
    query: str
    context: Annotated[list, operator.add]
    final_answer: str
print("State defined.")
```
```powershell
python day47.py
```

**Day 48: Research Node**
Create `day48.py`:
```python
from langchain_community.tools import DuckDuckGoSearchRun
def research_node(state):
    res = DuckDuckGoSearchRun().invoke(state["query"])
    return {"context": [res]}
print(research_node({"query": "Capital of France"}))
```
```powershell
python day48.py
```

**Day 49: Generation Node**
Create `day49.py`:
```python
from langchain_ollama import ChatOllama
def generate_node(state):
    llm = ChatOllama(model="llama3.1")
    ans = llm.invoke(f"Answer {state['query']} using context: {state['context']}")
    return {"final_answer": ans.content}
print("Generate node ready.")
```
```powershell
python day49.py
```

**Day 50: Compile Agent Workflow**
Create `day50.py`:
```python
from langgraph.graph import StateGraph, END
from day47 import AgentState
from day48 import research_node
from day49 import generate_node
workflow = StateGraph(AgentState)
workflow.add_node("research", research_node)
workflow.add_node("generate", generate_node)
workflow.set_entry_point("research")
workflow.add_edge("research", "generate")
workflow.add_edge("generate", END)
app = workflow.compile()
print(app.invoke({"query": "What is the capital of Japan?", "context": [], "final_answer": ""})['final_answer'])
```
```powershell
python day50.py
```

### Phase 9: Audio & Vision (Multimodal AI)
**Day 51: Local Audio Transcription (Whisper)**
```powershell
uv add openai-whisper soundfile
```
Create `day51.py`:
```python
import whisper
model = whisper.load_model("tiny")
# Download a tiny dummy wav file first or use your own
print("Whisper model loaded locally. Needs an audio file to call model.transcribe('audio.wav')")
```
```powershell
python day51.py
```

**Day 52: Local Vision LLMs**
```powershell
ollama pull llava
```
Create `day52.py`:
```python
import ollama
# Create a blank image file for testing
with open('test.jpg', 'wb') as f: f.write(b'')
try:
    res = ollama.chat(model='llava', messages=[{'role': 'user', 'content': 'Describe image', 'images': ['test.jpg']}])
    print(res['message']['content'])
except Exception as e:
    print("Expected error due to invalid dummy image. Replace test.jpg with real image.")
```
```powershell
python day52.py
```

### Phase 10: APIs & Deployment
**Day 53: FastAPI Setup**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv add fastapi[standard]
```
Create `day53.py`:
```python
from fastapi import FastAPI
app = FastAPI()
@app.get("/")
def read_root(): return {"message": "AI Server Running"}
```
```powershell
fastapi dev day53.py
```
*(Press Ctrl+C to stop server)*

**Day 54: Serving a Local LLM via API**
Create `day54.py`:
```python
from fastapi import FastAPI
from pydantic import BaseModel
import ollama
app = FastAPI()
class Query(BaseModel): text: str
@app.post("/chat")
def chat(q: Query):
    res = ollama.chat(model='phi3:mini', messages=[{'role': 'user', 'content': q.text}])
    return {"reply": res['message']['content']}
```
```powershell
fastapi dev day54.py
```

**Day 55: FastAPI Background Tasks for Heavy GenAI**
Create `day55.py`:
```python
from fastapi import FastAPI, BackgroundTasks
import time
app = FastAPI()
def heavy_task(prompt: str):
    time.sleep(3) # Simulate generation
    with open("log.txt", "a") as f: f.write(f"Done: {prompt}\n")
@app.post("/generate")
def generate(prompt: str, bg: BackgroundTasks):
    bg.add_task(heavy_task, prompt)
    return {"status": "Generating in background"}
```
```powershell
fastapi dev day55.py
```

### Phase 11: UI for AI Applications
**Day 56: Streamlit Setup**
```powershell
uv add streamlit
```
Create `day56.py`:
```python
import streamlit as st
st.title("My AI App")
user_input = st.text_input("Enter text:")
if st.button("Submit"):
    st.write(f"You entered: {user_input}")
```
```powershell
streamlit run day56.py
```
*(Press Ctrl+C to stop)*

**Day 57: Connect Streamlit to Ollama**
Create `day57.py`:
```python
import streamlit as st
import ollama
st.title("Local Llama Chat")
prompt = st.text_input("Ask something:")
if prompt:
    res = ollama.chat(model='phi3:mini', messages=[{'role': 'user', 'content': prompt}])
    st.write(res['message']['content'])
```
```powershell
streamlit run day57.py
```

**Day 58: Streamlit Chat Interface**
Create `day58.py`:
```python
import streamlit as st
import ollama
st.title("Chat UI")
if "messages" not in st.session_state: st.session_state.messages = []
for msg in st.session_state.messages: st.chat_message(msg["role"]).write(msg["content"])
if prompt := st.chat_input("Message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    res = ollama.chat(model='phi3:mini', messages=st.session_state.messages)
    bot_reply = res['message']['content']
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    st.chat_message("assistant").write(bot_reply)
```
```powershell
streamlit run day58.py
```

**Day 59: Uploading Files to Streamlit for RAG**
Create `day59.py`:
```python
import streamlit as st
uploaded_file = st.file_uploader("Upload a TXT", type="txt")
if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    st.write("File loaded. Length:", len(bytes_data))
```
```powershell
streamlit run day59.py
```

**Day 60: Gradio (Alternative UI)**
```powershell
uv add gradio
```
Create `day60.py`:
```python
import gradio as gr
import ollama
def chat_fn(msg, history):
    res = ollama.chat(model='phi3:mini', messages=[{'role': 'user', 'content': msg}])
    return res['message']['content']
gr.ChatInterface(chat_fn).launch()
```
```powershell
python day60.py
```

### Phase 12: Production AI & Advanced Patterns
**(Days 61-90 focus on building robust, complete systems combining everything)**

**Day 61: Git init and versioning**
```powershell
cd C:\AI_90Days
git init
echo ".venv/" > .gitignore
echo "chroma_db/" >> .gitignore
git add .
git commit -m "Initial commit of 60 days of code"
```

**Day 62: System Architecture Structuring**
```powershell
mkdir capstone; cd capstone
New-Item -ItemType File __init__.py
New-Item -ItemType File database.py
New-Item -ItemType File llm.py
New-Item -ItemType File api.py
```

**Day 63: Capstone Database Layer**
Create `capstone/database.py`:
```python
import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
def get_db():
    emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(persist_directory="../chroma_capstone", embedding_function=emb)
```
```powershell
python capstone/database.py
```

**Day 64: Capstone Ingestion Pipeline**
Create `capstone/ingest.py`:
```python
from database import get_db
def ingest_text(text: str):
    db = get_db()
    db.add_texts([text])
    print("Ingested!")
if __name__ == "__main__":
    ingest_text("The secret password is: AIEngineer90")
```
```powershell
python capstone/ingest.py
```

**Day 65: Capstone LLM Layer**
Create `capstone/llm.py`:
```python
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from database import get_db
def query_rag(query: str):
    db = get_db()
    docs = db.similarity_search(query)
    context = "\n".join([d.page_content for d in docs])
    llm = OllamaLLM(model="phi3:mini")
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    return llm.invoke(prompt)
if __name__ == "__main__": print(query_rag("What is the secret password?"))
```
```powershell
python capstone/llm.py
```

**Day 66: Capstone API Layer**
Create `capstone/api.py`:
```python
from fastapi import FastAPI
from pydantic import BaseModel
from llm import query_rag
from ingest import ingest_text
app = FastAPI()
class Item(BaseModel): text: str
@app.post("/ingest")
def add_doc(item: Item):
    ingest_text(item.text)
    return {"status": "ok"}
@app.post("/ask")
def ask(item: Item):
    return {"answer": query_rag(item.text)}
```
```powershell
fastapi dev capstone/api.py
```

**Day 67: Batch Processing**
Create `day67.py`:
```python
from capstone.llm import query_rag
queries = ["What is the password?", "Who are you?"]
for q in queries:
    print(f"Q: {q}\nA: {query_rag(q)}\n")
```
```powershell
python day67.py
```

**Day 68: Multi-threading LLM Calls**
Create `day68.py`:
```python
import concurrent.futures
from capstone.llm import query_rag
queries = ["What is AI?"] * 5
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    results = list(executor.map(query_rag, queries))
print(results)
```
```powershell
python day68.py
```

**Day 69: Adding Redis for Query Caching (Optional/Mock)**
Create `day69.py`:
```python
cache = {}
def cached_query(q):
    if q in cache: return cache[q] + " (CACHED)"
    from capstone.llm import query_rag
    res = query_rag(q)
    cache[q] = res
    return res
print(cached_query("test"))
print(cached_query("test"))
```
```powershell
python day69.py
```

**Day 70: Semantic Caching**
```powershell
uv add gptcache
```
Create `day70.py`:
```python
from gptcache import cache
cache.init()
cache.set("How is the weather?", "It's sunny")
print("Cache hit:", cache.get("How is the weather?"))
```
```powershell
python day70.py
```

**Day 71: LangSmith Tracing Setup (Optional Cloud integration)**
```powershell
# Only sign up for Langsmith, get API key
$env:LANGCHAIN_TRACING_V2="true"
$env:LANGCHAIN_API_KEY="your_key_here"
```
*(If you want to stay 100% local, skip to Day 72)*

**Day 72: Advanced Token Streaming in Langchain**
Create `day72.py`:
```python
from langchain_ollama import OllamaLLM
import sys
llm = OllamaLLM(model="phi3:mini")
for chunk in llm.stream("Count to 10"):
    sys.stdout.write(chunk)
    sys.stdout.flush()
```
```powershell
python day72.py
```

**Day 73: Implementing Output Parsers (Pydantic)**
Create `day73.py`:
```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
parser = JsonOutputParser()
prompt = PromptTemplate(template="Extract: {text}\n{format_instructions}",
                        input_variables=["text"],
                        partial_variables={"format_instructions": parser.get_format_instructions()})
chain = prompt | OllamaLLM(model="llama3.1", format="json") | parser
print(chain.invoke({"text": "Apple stock is 150."}))
```
```powershell
python day73.py
```

**Day 74: Dynamic Prompting via Few-Shot**
Create `day74.py`:
```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_ollama import OllamaLLM
examples = [{"input": "happy", "output": "sad"}, {"input": "tall", "output": "short"}]
example_prompt = PromptTemplate(input_variables=["input", "output"], template="{input} -> {output}")
prompt = FewShotPromptTemplate(examples=examples, example_prompt=example_prompt, suffix="{input} ->", input_variables=["input"])
chain = prompt | OllamaLLM(model="phi3:mini")
print(chain.invoke({"input": "hot"}))
```
```powershell
python day74.py
```

**Day 75: Llama.cpp direct Python bindings**
```powershell
uv add llama-cpp-python
```
Create `day75.py`:
```python
# Assuming you downloaded a .gguf model file to the folder
print("Llama.cpp installed. Useful for deploying highly optimized local models without Ollama wrapper.")
```
```powershell
python day75.py
```

**Day 76: Dockerizing AI Apps - Setup**
```powershell
winget install Docker.DockerDesktop -e
```
*(Open Docker Desktop and ensure it is running)*
Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY capstone/ /app/
RUN pip install fastapi uvicorn langchain_ollama chromadb langchain_chroma
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Day 77: Building Docker Image**
```powershell
docker build -t ai_capstone_api .
docker images
```

**Day 78: Running Dockerized API**
```powershell
docker run -p 8000:8000 ai_capstone_api
```
*(Press Ctrl+C to stop)*

**Day 79: Testing Local Docker Endpoint**
Create `day79.py`:
```python
import requests
# Ensure docker is running or FastAPI local server from day66 is running
try:
    res = requests.post("http://127.0.0.1:8000/ask", json={"text": "Hello"})
    print(res.json())
except Exception as e:
    print("Ensure server is running.", e)
```
```powershell
python day79.py
```

**Day 80: Writing Unit Tests for AI**
```powershell
uv add pytest
```
Create `test_ai.py`:
```python
def test_llm():
    from capstone.llm import query_rag
    res = query_rag("Hello")
    assert type(res) == str
```
```powershell
pytest test_ai.py
```

**Day 81: Async FastAPI Endpoints**
Modify `capstone/api.py` to use `async def`:
Create `day81.py`:
```python
import asyncio
async def fake_llm_call():
    await asyncio.sleep(1)
    return "Done"
print(asyncio.run(fake_llm_call()))
```
```powershell
python day81.py
```

**Day 82: Adding Authentication to API**
```powershell
uv add pyjwt
```
Create `day82.py`:
```python
import jwt
token = jwt.encode({"user": "admin"}, "secret", algorithm="HS256")
print("Generated Token:", token)
print("Decoded:", jwt.decode(token, "secret", algorithms=["HS256"]))
```
```powershell
python day82.py
```

**Day 83: UI Integration with Capstone API**
Create `capstone_ui.py`:
```python
import streamlit as st
import requests
st.title("Capstone AI UI")
q = st.text_input("Ask a question:")
if q:
    # Requires day66 API to be running
    try:
        res = requests.post("http://127.0.0.1:8000/ask", json={"text": q})
        st.write(res.json()["answer"])
    except:
        st.error("Start API first!")
```
```powershell
streamlit run capstone_ui.py
```

**Day 84: Guardrails for LLM Outputs**
Create `day84.py`:
```python
def check_toxicity(text):
    forbidden = ["idiot", "stupid"]
    return any(word in text.lower() for word in forbidden)
output = "You are an idiot."
if check_toxicity(output): print("Output Blocked by Guardrail")
```
```powershell
python day84.py
```

**Day 85: PII Scrubbing**
Create `day85.py`:
```python
import re
def scrub_email(text): return re.sub(r'\S+@\S+', '[EMAIL]', text)
print(scrub_email("Contact me at admin@domain.com"))
```
```powershell
python day85.py
```

**Day 86: Deploying to local network (Hosting)**
```powershell
# Find your IP
ipconfig
# Run your API on your network IP so phones/other PCs can hit it
# Replace 192.168.X.X with your actual IPv4 address
fastapi dev capstone/api.py --host 0.0.0.0
```

**Day 87: Model Quantization Concepts**
Create `day87.py`:
```python
import torch
# Example of dynamically quantizing a basic linear layer
layer = torch.nn.Linear(10, 10)
quantized = torch.ao.quantization.quantize_dynamic(layer, {torch.nn.Linear}, dtype=torch.qint8)
print("Quantized Layer:", quantized)
```
```powershell
python day87.py
```

**Day 88: System Benchmarking**
Create `day88.py`:
```python
import time
from capstone.llm import query_rag
start = time.time()
query_rag("Benchmarking query")
print(f"Time taken to generate response: {time.time() - start:.2f} seconds")
```
```powershell
python day88.py
```

**Day 89: Full System E2E Run**
Open three separate PowerShell tabs as Administrator:
```powershell
# Tab 1: Start API
cd C:\AI_90Days; .\.venv\Scripts\activate
fastapi run capstone/api.py

# Tab 2: Start UI
cd C:\AI_90Days; .\.venv\Scripts\activate
streamlit run capstone_ui.py

# Tab 3: Monitor/Test
cd C:\AI_90Days; .\.venv\Scripts\activate
pytest test_ai.py
```

**Day 90: Finalizing & Packaging**
```powershell
cd C:\AI_90Days; .\.venv\Scripts\activate
uv pip freeze > requirements.txt
git add .
git commit -m "Final Capstone AI System complete"
git status
```
*You are now a foundational AI Engineer capable of training, fine-tuning, RAG deployment, creating agent workflows, and serving LLMs locally!*
