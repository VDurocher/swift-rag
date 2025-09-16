import Foundation

// MARK: - Protocol

/// Converts text into a dense ``EmbeddingVector``.
///
/// Conforming types range from fully offline (``TFIDFEmbeddingProvider``) to
/// cloud-backed (e.g. an OpenAI adapter). Every implementation must be `Sendable`
/// so it can be stored inside a Swift 6 actor.
public protocol EmbeddingProvider: Sendable {

    /// Number of dimensions in the vectors produced by this provider.
    var dimensions: Int { get }

    /// Embed a single piece of text.
    func embed(_ text: String) async throws -> EmbeddingVector

    /// Embed multiple texts. The default implementation uses a `ThrowingTaskGroup`
    /// to run each embedding concurrently. Override for providers that expose a
    /// native batch endpoint.
    func embedBatch(_ texts: [String]) async throws -> [EmbeddingVector]
}

// MARK: - Default implementations

public extension EmbeddingProvider {

    func embedBatch(_ texts: [String]) async throws -> [EmbeddingVector] {
        try await withThrowingTaskGroup(of: (Int, EmbeddingVector).self) { group in
            for (index, text) in texts.enumerated() {
                group.addTask { (index, try await self.embed(text)) }
            }
            var results = [(Int, EmbeddingVector)]()
            results.reserveCapacity(texts.count)
            for try await result in group {
                results.append(result)
            }
            // Results arrive in completion order — restore original order
            return results.sorted { $0.0 < $1.0 }.map(\.1)
        }
    }
}

// MARK: - Errors

public enum EmbeddingError: Error, Sendable {
    /// The input text was empty or contained only whitespace.
    case emptyInput
    /// The provider produced a vector of the wrong size.
    case dimensionMismatch(expected: Int, got: Int)
    /// The underlying API returned an unexpected response.
    case providerError(String)
}
