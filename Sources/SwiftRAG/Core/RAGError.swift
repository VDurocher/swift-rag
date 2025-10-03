import Foundation

/// Errors thrown by ``RAGPipeline``.
public enum RAGError: Error, Sendable {

    /// A document with empty content was passed to ``RAGPipeline/index(_:)``.
    case emptyDocument(id: UUID)

    /// The query string was empty or whitespace-only.
    case emptyQuery

    /// The embedding provider returned a vector whose dimensions do not match
    /// the existing index. Mixing providers is not supported.
    case embeddingDimensionMismatch(expected: Int, got: Int)

    /// A document that was supposed to exist in the index could not be found.
    case documentNotFound(id: UUID)
}

extension RAGError: LocalizedError {

    public var errorDescription: String? {
        switch self {
        case .emptyDocument(let id):
            return "Cannot index document \(id): content is empty."
        case .emptyQuery:
            return "Query must not be empty."
        case .embeddingDimensionMismatch(let expected, let got):
            return "Embedding dimension mismatch: index expects \(expected), provider returned \(got)."
        case .documentNotFound(let id):
            return "Document \(id) was not found in the index."
        }
    }
}
