import Foundation

// MARK: - RAGConfiguration

/// Tuning parameters for a ``RAGPipeline``.
public struct RAGConfiguration: Sendable {

    /// Default number of chunks returned by ``RAGPipeline/query(_:topK:)``.
    public let defaultTopK: Int

    /// Chunks whose similarity score falls below this threshold are excluded
    /// from ``RAGPipeline/buildContext(for:topK:)``.
    public let minimumScore: Float

    /// Maximum total characters allowed in the context string produced by
    /// ``RAGPipeline/buildContext(for:topK:)``.
    /// `nil` = no limit.
    public let maxContextLength: Int?

    /// String inserted between consecutive chunks in the context string.
    public let chunkSeparator: String

    public init(
        defaultTopK: Int = 5,
        minimumScore: Float = 0.05,
        maxContextLength: Int? = nil,
        chunkSeparator: String = "\n\n---\n\n"
    ) {
        precondition(defaultTopK > 0, "defaultTopK must be positive")
        precondition(minimumScore >= 0, "minimumScore must be non-negative")
        self.defaultTopK = defaultTopK
        self.minimumScore = minimumScore
        self.maxContextLength = maxContextLength
        self.chunkSeparator = chunkSeparator
    }
}

// MARK: - Presets

public extension RAGConfiguration {

    /// Good starting point for most use cases.
    static let `default` = RAGConfiguration()

    /// Conservative: only highly relevant chunks, short context window.
    static let precise = RAGConfiguration(
        defaultTopK: 3,
        minimumScore: 0.2,
        maxContextLength: 2000
    )

    /// Broad: cast a wide net, long context window.
    static let broad = RAGConfiguration(
        defaultTopK: 10,
        minimumScore: 0.0,
        maxContextLength: 8000
    )
}
