import Foundation

// MARK: - TFIDFEmbeddingProvider

/// Offline, zero-dependency text embeddings using TF-IDF with the hashing trick.
///
/// ## How it works
///
/// 1. **Tokenise** — lowercase and split on punctuation/whitespace.
/// 2. **Term frequency** — count how often each token appears in the input text,
///    normalised by total token count.
/// 3. **Inverse document frequency** — tokens that appear in many indexed documents
///    are down-weighted. IDF uses the smoothed formula:
///    `log((N + 1) / (df + 1)) + 1`.
/// 4. **Hashing trick** — each token is mapped to a fixed index in [0, `dimensions`)
///    using a deterministic hash. This avoids maintaining a vocabulary.
/// 5. **L2 normalise** — the final vector is unit-normalised so cosine similarity
///    equals the dot product.
///
/// ## Offline usage
///
/// No API key, no network call, no external dependency. Works on-device on iOS and macOS.
///
/// ```swift
/// let embedder = TFIDFEmbeddingProvider()
///
/// // Optional: improve IDF weights by indexing your corpus first
/// await embedder.updateCorpus(with: documents.map(\.content))
///
/// let vector = try await embedder.embed("Swift actors and async/await")
/// ```
///
/// ## Limitations
///
/// TF-IDF does not capture semantic meaning — "quick" and "fast" are treated as
/// unrelated tokens. For semantic similarity, replace this provider with an
/// API-backed one (e.g. OpenAI `text-embedding-3-small`).
public actor TFIDFEmbeddingProvider: EmbeddingProvider {

    public nonisolated let dimensions: Int

    /// Document frequency table: hash index → number of documents containing it.
    private var documentFrequencies: [Int: Int] = [:]
    private var totalDocuments: Int = 0

    /// - Parameter dimensions: Size of the embedding vectors. Higher values reduce
    ///   hash collisions at the cost of memory. Default: 512.
    public init(dimensions: Int = 512) {
        precondition(dimensions > 0, "dimensions must be positive")
        self.dimensions = dimensions
    }

    // MARK: - Corpus indexing

    /// Update IDF statistics from a set of documents.
    ///
    /// Call this before embedding queries for the best retrieval quality.
    /// Multiple calls are additive — you can index documents incrementally.
    public func updateCorpus(with texts: [String]) {
        for text in texts {
            let uniqueHashes = Set(tokenize(text).map { featureHash($0) })
            for hash in uniqueHashes {
                documentFrequencies[hash, default: 0] += 1
            }
            totalDocuments += 1
        }
    }

    // MARK: - EmbeddingProvider

    public func embed(_ text: String) async throws -> EmbeddingVector {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw EmbeddingError.emptyInput }

        let tokens = tokenize(trimmed)
        guard !tokens.isEmpty else { throw EmbeddingError.emptyInput }

        // Compute raw term frequencies
        var rawFrequencies: [Int: Float] = [:]
        for token in tokens {
            rawFrequencies[featureHash(token), default: 0] += 1
        }

        let tokenCount = Float(tokens.count)
        var vector = [Float](repeating: 0, count: dimensions)

        for (hash, rawCount) in rawFrequencies {
            let tf = rawCount / tokenCount
            let idf = smoothedIDF(for: hash)
            vector[hash] += tf * idf
        }

        return EmbeddingVector(vector).normalized()
    }

    // MARK: - Private helpers

    /// Deterministic hash: maps a token to [0, dimensions) using a djb2-inspired mixer.
    private func featureHash(_ token: String) -> Int {
        var hash = 5381
        for scalar in token.unicodeScalars {
            hash = ((hash << 5) &+ hash) &+ Int(scalar.value)
        }
        return abs(hash) % dimensions
    }

    /// Smoothed IDF: log((N + 1) / (df + 1)) + 1.
    /// Returns log(2) + 1 ≈ 1.69 for unseen tokens (df = 0, N = 0).
    private func smoothedIDF(for hashIndex: Int) -> Float {
        let df = documentFrequencies[hashIndex] ?? 0
        let n = max(totalDocuments, 1)
        return log(Float(n + 1) / Float(df + 1)) + 1
    }

    /// Lowercase and split on whitespace + punctuation, dropping single-character tokens.
    private func tokenize(_ text: String) -> [String] {
        text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count > 1 }
    }
}
