import XCTest
@testable import SwiftRAG

final class TFIDFEmbeddingProviderTests: XCTestCase {

    // MARK: - Basic embedding

    func testEmbedProducesVectorWithCorrectDimensions() async throws {
        let provider = TFIDFEmbeddingProvider(dimensions: 128)
        let vector = try await provider.embed("hello world")
        XCTAssertEqual(vector.dimensions, 128)
    }

    func testEmbedNormalisesOutput() async throws {
        let provider = TFIDFEmbeddingProvider()
        let vector = try await provider.embed("Swift is a powerful language")
        XCTAssertEqual(vector.magnitude, 1.0, accuracy: 1e-5)
    }

    func testEmbedThrowsOnEmptyString() async {
        let provider = TFIDFEmbeddingProvider()
        do {
            _ = try await provider.embed("   ")
            XCTFail("Expected EmbeddingError.emptyInput")
        } catch EmbeddingError.emptyInput {
            // expected
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    // MARK: - Determinism

    func testSameInputProducesSameVector() async throws {
        let provider = TFIDFEmbeddingProvider()
        let a = try await provider.embed("deterministic output")
        let b = try await provider.embed("deterministic output")
        XCTAssertEqual(a.values, b.values)
    }

    // MARK: - Similarity ordering

    func testSimilarTextsScoreHigherThanDissimilar() async throws {
        let provider = TFIDFEmbeddingProvider()
        let query    = try await provider.embed("Swift actor concurrency")
        let similar  = try await provider.embed("actors in Swift concurrent programming")
        let unrelated = try await provider.embed("baking bread recipe flour yeast")

        let scoreSimilar   = query.cosineSimilarity(to: similar)
        let scoreUnrelated = query.cosineSimilarity(to: unrelated)
        XCTAssertGreaterThan(scoreSimilar, scoreUnrelated)
    }

    // MARK: - Corpus update

    func testCorpusUpdateChangesIDFWeights() async throws {
        let provider = TFIDFEmbeddingProvider()
        let before = try await provider.embed("swift programming language")

        // Index many documents containing "swift" — its IDF should drop
        let corpus = (0..<20).map { _ in "swift is great" }
        await provider.updateCorpus(with: corpus)

        let after = try await provider.embed("swift programming language")

        // Embeddings should differ after IDF update
        XCTAssertNotEqual(before.values, after.values)
    }

    // MARK: - Batch

    func testBatchEmbedReturnsCorrectCount() async throws {
        let provider = TFIDFEmbeddingProvider()
        let texts = ["first text", "second text", "third text"]
        let vectors = try await provider.embedBatch(texts)
        XCTAssertEqual(vectors.count, texts.count)
    }

    func testBatchEmbedMatchesSingleEmbed() async throws {
        let provider = TFIDFEmbeddingProvider()
        let texts = ["hello world", "foo bar baz"]
        let batch = try await provider.embedBatch(texts)
        let single0 = try await provider.embed(texts[0])
        let single1 = try await provider.embed(texts[1])
        XCTAssertEqual(batch[0].values, single0.values)
        XCTAssertEqual(batch[1].values, single1.values)
    }
}
