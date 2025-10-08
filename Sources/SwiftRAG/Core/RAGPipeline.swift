import Foundation

// MARK: - RAGPipeline

/// The main orchestrator of the Retrieval-Augmented Generation pipeline.
///
/// A pipeline wires together a ``DocumentChunker``, an ``EmbeddingProvider``,
/// and a ``VectorStore`` to expose three high-level operations:
///
/// | Operation | Description |
/// |-----------|-------------|
/// | ``index(_:)`` | Chunk → embed → store a document |
/// | ``query(_:topK:)`` | Embed a query → return ranked ``ScoredChunk``s |
/// | ``buildContext(for:topK:)`` | Like `query` but returns a ready-to-inject prompt string |
///
/// ```swift
/// // Set up — works entirely offline
/// let embedder = TFIDFEmbeddingProvider()
/// let store    = InMemoryVectorStore()
/// let pipeline = RAGPipeline(embedder: embedder, store: store)
///
/// // Index documents
/// let docs = [Document(content: "Swift actors guarantee data-race safety."),
///             Document(content: "async/await replaces completion handlers.")]
/// for doc in docs { try await pipeline.index(doc) }
///
/// // Query
/// let results = try await pipeline.query("How does Swift handle concurrency?", topK: 2)
///
/// // Build an LLM prompt context
/// let context = try await pipeline.buildContext(for: "What is an actor?")
/// let prompt  = "Answer using this context:\n\(context)\n\nQuestion: What is an actor?"
/// ```
public actor RAGPipeline {

    private let chunker: DocumentChunker
    private let embedder: any EmbeddingProvider
    private let store: any VectorStore
    private let configuration: RAGConfiguration

    /// Expected embedding dimensions — set on first index, validated on subsequent calls.
    private var expectedDimensions: Int?

    // MARK: - Init

    /// - Parameters:
    ///   - chunker: Splits documents into chunks. Defaults to 512-char fixed-size with 64-char overlap.
    ///   - embedder: Converts text to vectors. Use ``TFIDFEmbeddingProvider`` for offline operation.
    ///   - store: Persists chunk embeddings. Use ``InMemoryVectorStore`` for in-process use.
    ///   - configuration: Tuning parameters. Defaults to ``RAGConfiguration/default``.
    public init(
        chunker: DocumentChunker = DocumentChunker(),
        embedder: any EmbeddingProvider,
        store: any VectorStore,
        configuration: RAGConfiguration = .default
    ) {
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.configuration = configuration
    }

    // MARK: - Indexing

    /// Chunk, embed, and store a document.
    ///
    /// Chunks are embedded concurrently when the provider supports batch operations.
    /// - Throws: ``RAGError/emptyDocument(id:)`` when the document has no content.
    public func index(_ document: Document) async throws {
        let chunks = chunker.chunk(document)
        guard !chunks.isEmpty else {
            throw RAGError.emptyDocument(id: document.id)
        }

        // Embed all chunks concurrently via the provider's batch API
        let texts = chunks.map(\.content)
        let embeddings = try await embedder.embedBatch(texts)

        // Validate dimensions on first insert
        if let dims = expectedDimensions {
            guard embeddings.first.map({ $0.dimensions == dims }) ?? true else {
                throw RAGError.embeddingDimensionMismatch(
                    expected: dims,
                    got: embeddings[0].dimensions
                )
            }
        } else {
            expectedDimensions = embeddings.first?.dimensions
        }

        for (chunk, embedding) in zip(chunks, embeddings) {
            await store.insert(chunk: chunk, embedding: embedding)
        }
    }

    /// Index multiple documents concurrently.
    public func indexAll(_ documents: [Document]) async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            for document in documents {
                group.addTask { try await self.index(document) }
            }
            try await group.waitForAll()
        }
    }

    // MARK: - Querying

    /// Embed `text` and return the `topK` most similar chunks.
    ///
    /// - Parameters:
    ///   - text: The search query (natural language).
    ///   - topK: Number of results. Defaults to ``RAGConfiguration/defaultTopK``.
    /// - Returns: Chunks sorted by descending similarity score.
    /// - Throws: ``RAGError/emptyQuery`` when `text` is blank.
    public func query(_ text: String, topK: Int? = nil) async throws -> [ScoredChunk] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw RAGError.emptyQuery }

        let k = topK ?? configuration.defaultTopK
        let queryEmbedding = try await embedder.embed(trimmed)
        return await store.search(query: queryEmbedding, topK: k)
    }

    /// Retrieve the most relevant chunks and format them as a single context string
    /// ready to be injected into an LLM prompt.
    ///
    /// Chunks below ``RAGConfiguration/minimumScore`` are excluded.
    /// The result is truncated to ``RAGConfiguration/maxContextLength`` when set.
    ///
    /// - Returns: A formatted string, or `""` when no relevant chunks are found.
    public func buildContext(for query: String, topK: Int? = nil) async throws -> String {
        let results = try await self.query(query, topK: topK)

        var selected = results.filter { $0.score >= configuration.minimumScore }
        guard !selected.isEmpty else { return "" }

        // Truncate to maxContextLength if configured
        if let maxLength = configuration.maxContextLength {
            var total = 0
            selected = selected.filter { chunk in
                guard total < maxLength else { return false }
                total += chunk.chunk.content.count + configuration.chunkSeparator.count
                return true
            }
        }

        return selected
            .map(\.chunk.content)
            .joined(separator: configuration.chunkSeparator)
    }

    // MARK: - Index management

    /// Remove all chunks belonging to a document (for re-indexing after updates).
    public func remove(documentId: UUID) async {
        await store.remove(documentId: documentId)
    }

    /// Total number of indexed chunks.
    public var indexedChunkCount: Int {
        get async { await store.count }
    }
}
