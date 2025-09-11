import Foundation

/// The distance function used when comparing query and document embeddings.
public enum SimilarityMetric: Sendable, Hashable {

    /// Cosine similarity — angle between vectors, range [−1, 1].
    /// Best general-purpose choice; invariant to vector magnitude.
    case cosine

    /// Raw dot product — equivalent to cosine when vectors are unit-normalised.
    /// Slightly faster than cosine when embeddings are already normalised.
    case dotProduct

    /// Euclidean distance mapped to similarity via 1 / (1 + d), range (0, 1].
    /// Penalises both direction *and* magnitude differences.
    case euclidean

    /// Compute the similarity between two vectors using this metric.
    /// Higher values always mean more similar, regardless of which metric is used.
    public func similarity(_ a: EmbeddingVector, _ b: EmbeddingVector) -> Float {
        switch self {
        case .cosine:      return a.cosineSimilarity(to: b)
        case .dotProduct:  return a.dot(b)
        case .euclidean:   return a.euclideanSimilarity(to: b)
        }
    }
}
