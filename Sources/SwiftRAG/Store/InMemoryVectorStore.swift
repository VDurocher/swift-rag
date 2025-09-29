import Foundation

// MARK: - InMemoryVectorStore

/// A fast, actor-isolated vector store that keeps all embeddings in memory.
///
/// Uses a brute-force linear scan for similarity search — O(n) per query.
/// Suitable for up to ~50,000 chunks on a modern device.
/// For larger corpora, replace with a disk-backed HNSW implementation.
///
/// ```swift
/// let store = InMemoryVectorStore()
/// await store.insert(chunk: chunk, embedding: vector)
/// let results = await store.search(query: queryVector, topK: 5)
/// ```
public actor InMemoryVectorStore: VectorStore {

    private struct IndexedChunk {
        let chunk: Chunk
        let embedding: EmbeddingVector
    }

    private var index: [IndexedChunk] = []
    private let metric: SimilarityMetric

    /// - Parameter metric: Distance function used for all similarity queries.
    ///   Defaults to `.cosine`, which is metric-agnostic and works well with
    ///   any normalised embedding provider.
    public init(metric: SimilarityMetric = .cosine) {
        self.metric = metric
    }

    // MARK: - VectorStore

    public func insert(chunk: Chunk, embedding: EmbeddingVector) {
        index.append(IndexedChunk(chunk: chunk, embedding: embedding))
    }

    public func search(query: EmbeddingVector, topK: Int) -> [ScoredChunk] {
        guard !index.isEmpty else { return [] }

        // Score every indexed chunk against the query
        let scored: [ScoredChunk] = index.map { item in
            ScoredChunk(
                chunk: item.chunk,
                score: metric.similarity(query, item.embedding)
            )
        }

        // Return top-k sorted by descending score
        return scored
            .sorted { $0.score > $1.score }
            .prefix(max(0, topK))
            .map { $0 }
    }

    public func remove(documentId: UUID) {
        index.removeAll { $0.chunk.documentId == documentId }
    }

    public var count: Int { index.count }

    // MARK: - Extras

    /// Remove all indexed chunks.
    public func flush() {
        index.removeAll()
    }

    /// All unique document IDs currently in the index.
    public var indexedDocumentIDs: Set<UUID> {
        Set(index.map(\.chunk.documentId))
    }
}
