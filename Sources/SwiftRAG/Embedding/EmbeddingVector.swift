import Foundation

// MARK: - EmbeddingVector

/// A dense vector representation of a piece of text.
///
/// Wraps a `[Float]` array and exposes common similarity metrics.
/// All similarity computations are pure and run on the calling thread — no actors needed.
public struct EmbeddingVector: Sendable, Equatable {

    public let values: [Float]

    public var dimensions: Int { values.count }

    public init(_ values: [Float]) {
        precondition(!values.isEmpty, "EmbeddingVector must have at least one dimension")
        self.values = values
    }

    // MARK: - Norms

    /// L2 (Euclidean) magnitude of the vector.
    public var magnitude: Float {
        sqrt(values.reduce(0) { $0 + $1 * $1 })
    }

    /// Returns a unit vector (L2 norm = 1).
    /// Returns the original vector unchanged when its magnitude is zero.
    public func normalized() -> EmbeddingVector {
        let mag = magnitude
        guard mag > 0 else { return self }
        return EmbeddingVector(values.map { $0 / mag })
    }

    // MARK: - Similarity metrics

    /// Raw dot product — equals cosine similarity when both vectors are unit vectors.
    /// - Precondition: Both vectors must have the same number of dimensions.
    public func dot(_ other: EmbeddingVector) -> Float {
        precondition(dimensions == other.dimensions, "Vector dimensions must match (\(dimensions) vs \(other.dimensions))")
        return zip(values, other.values).reduce(0) { $0 + $1.0 * $1.1 }
    }

    /// Cosine similarity in the range [−1, 1].
    /// Returns 0 when either vector has zero magnitude.
    /// - Precondition: Both vectors must have the same number of dimensions.
    public func cosineSimilarity(to other: EmbeddingVector) -> Float {
        let denominator = magnitude * other.magnitude
        guard denominator > 0 else { return 0 }
        return dot(other) / denominator
    }

    /// Euclidean (L2) distance — lower means more similar.
    /// - Precondition: Both vectors must have the same number of dimensions.
    public func euclideanDistance(to other: EmbeddingVector) -> Float {
        precondition(dimensions == other.dimensions, "Vector dimensions must match")
        return sqrt(zip(values, other.values).reduce(0) { acc, pair in
            let diff = pair.0 - pair.1
            return acc + diff * diff
        })
    }

    /// Euclidean similarity mapped to [0, 1] via 1 / (1 + distance).
    public func euclideanSimilarity(to other: EmbeddingVector) -> Float {
        1 / (1 + euclideanDistance(to: other))
    }
}

// MARK: - Arithmetic

public extension EmbeddingVector {

    /// Element-wise addition.
    static func + (lhs: EmbeddingVector, rhs: EmbeddingVector) -> EmbeddingVector {
        precondition(lhs.dimensions == rhs.dimensions)
        return EmbeddingVector(zip(lhs.values, rhs.values).map { $0 + $1 })
    }

    /// Element-wise average of a non-empty collection of vectors (mean pooling).
    static func meanPool(_ vectors: [EmbeddingVector]) -> EmbeddingVector {
        precondition(!vectors.isEmpty, "Cannot mean-pool an empty collection")
        let dims = vectors[0].dimensions
        var sum = [Float](repeating: 0, count: dims)
        for vector in vectors {
            precondition(vector.dimensions == dims)
            for i in 0..<dims { sum[i] += vector.values[i] }
        }
        let count = Float(vectors.count)
        return EmbeddingVector(sum.map { $0 / count })
    }
}
