import Foundation

/// A ``Chunk`` paired with its similarity score from a vector search.
public struct ScoredChunk: Sendable {

    public let chunk: Chunk
    /// Similarity score in the range [0, 1] (or [−1, 1] for raw dot-product).
    /// Higher is more relevant.
    public let score: Float

    public init(chunk: Chunk, score: Float) {
        self.chunk = chunk
        self.score = score
    }
}

public extension ScoredChunk {

    /// True when the score exceeds a conventional relevance threshold.
    var isRelevant: Bool { score >= 0.1 }
}
