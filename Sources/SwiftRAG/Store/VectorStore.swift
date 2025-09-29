import Foundation

/// Persistent or in-memory store that indexes chunk embeddings and supports
/// approximate nearest-neighbour search.
///
/// Conforming types must be `Sendable` (actors satisfy this requirement).
public protocol VectorStore: Sendable {

    /// Insert a chunk and its pre-computed embedding.
    func insert(chunk: Chunk, embedding: EmbeddingVector) async

    /// Return the `topK` chunks most similar to `query`, sorted descending by score.
    func search(query: EmbeddingVector, topK: Int) async -> [ScoredChunk]

    /// Delete all chunks belonging to `documentId`.
    func remove(documentId: UUID) async

    /// Total number of indexed chunks.
    var count: Int { get async }
}
