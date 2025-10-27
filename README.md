# SwiftRAG

**Retrieval-Augmented Generation for Swift — offline, zero dependencies.**

SwiftRAG is a pure Swift library that lets you build production-grade RAG pipelines on iOS and macOS without relying on external services. Index documents, find the most relevant passages, and inject them into any LLM prompt — all on-device.

```swift
let pipeline = RAGPipeline(
    embedder: TFIDFEmbeddingProvider(),
    store: InMemoryVectorStore()
)

try await pipeline.indexAll(documents)

let context = try await pipeline.buildContext(for: "How does Swift handle concurrency?")
let prompt  = "Using only this context:\n\(context)\n\nAnswer: What is an actor?"
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        RAGPipeline                          │
│                                                             │
│  INDEXING                         QUERYING                  │
│                                                             │
│  Document                         Query string              │
│     │                                  │                    │
│     ▼                                  ▼                    │
│  DocumentChunker ──► [Chunk]      EmbeddingProvider         │
│                          │             │                    │
│                          ▼             ▼                    │
│                   EmbeddingProvider  EmbeddingVector        │
│                          │             │                    │
│                          ▼             ▼                    │
│                    VectorStore ──► top-k search             │
│                                        │                    │
│                                        ▼                    │
│                                  [ScoredChunk]              │
│                                        │                    │
│                                        ▼                    │
│                                 buildContext()              │
│                                  (prompt string)            │
└─────────────────────────────────────────────────────────────┘
```

Every component is **protocol-driven and swappable**:

| Protocol | Default implementation | Notes |
|----------|----------------------|-------|
| `EmbeddingProvider` | `TFIDFEmbeddingProvider` | Offline, zero deps |
| `VectorStore` | `InMemoryVectorStore` | Actor-based, O(n) search |
| `ChunkingStrategy` | `.fixedSize(512, overlap: 64)` | Or `.sentenceAware` |

---

## Installation

```swift
// Package.swift
.package(url: "https://github.com/VDurocher/swift-rag", from: "1.0.0")
```

```swift
.target(dependencies: ["SwiftRAG"])
```

---

## Usage

### 1 — Index documents

```swift
let embedder = TFIDFEmbeddingProvider(dimensions: 512)
let store    = InMemoryVectorStore(metric: .cosine)
let pipeline = RAGPipeline(embedder: embedder, store: store)

let docs = [
    Document(content: "Swift actors isolate mutable state.", metadata: ["source": "swift.org"]),
    Document(content: "async/await replaces callback hell.",   metadata: ["source": "swift.org"]),
    Document(content: "SwiftUI uses a declarative syntax.",    metadata: ["source": "apple.com"])
]

// Chunks are embedded concurrently
try await pipeline.indexAll(docs)
```

### 2 — Query

```swift
// Returns [ScoredChunk] sorted by relevance
let results = try await pipeline.query("Swift concurrency model", topK: 3)

for result in results {
    print("[\(String(format: "%.2f", result.score))] \(result.chunk.content)")
}
// [0.87] Swift actors isolate mutable state.
// [0.74] async/await replaces callback hell.
```

### 3 — Build an LLM context string

```swift
let context = try await pipeline.buildContext(for: "What is an actor?")

// Inject into any LLM prompt
let prompt = """
    Answer the question using ONLY the context below.

    Context:
    \(context)

    Question: What is an actor in Swift?
    """
```

### 4 — Offline embeddings

`TFIDFEmbeddingProvider` works entirely on-device with no API key.
Optionally pre-warm IDF statistics for better ranking:

```swift
let embedder = TFIDFEmbeddingProvider()

// Index your corpus once to tune IDF weights
await embedder.updateCorpus(with: documents.map(\.content))

// All subsequent embeds use improved TF-IDF weights
let vector = try await embedder.embed("actor isolation Swift 6")
```

---

## Chunking strategies

```swift
// Fixed-size with overlap (default)
DocumentChunker(strategy: .fixedSize(size: 512, overlap: 64))

// Sentence-aware — respects sentence boundaries
DocumentChunker(strategy: .sentenceAware(targetSize: 300, overlapSentences: 1))
```

---

## Configuration presets

```swift
// Precise: top 3 results, high score threshold
RAGPipeline(embedder: embedder, store: store, configuration: .precise)

// Broad: top 10 results, 8 000-char context window
RAGPipeline(embedder: embedder, store: store, configuration: .broad)
```

---

## Similarity metrics

```swift
InMemoryVectorStore(metric: .cosine)      // default — angle between vectors
InMemoryVectorStore(metric: .dotProduct)  // faster when vectors are normalised
InMemoryVectorStore(metric: .euclidean)   // magnitude-sensitive
```

---

## Replacing the embedding provider

Swap in any cloud or on-device provider:

```swift
// Example: wrap OpenAI embeddings
struct OpenAIEmbeddingProvider: EmbeddingProvider {
    let dimensions = 1536
    func embed(_ text: String) async throws -> EmbeddingVector { ... }
}

let pipeline = RAGPipeline(
    embedder: OpenAIEmbeddingProvider(),
    store: InMemoryVectorStore()
)
```

---

## Requirements

| | Minimum version |
|-|----------------|
| Swift | 5.9 |
| iOS | 16 |
| macOS | 13 |
| watchOS | 9 |
| tvOS | 16 |

No third-party dependencies. Foundation only.

---

## License

MIT
