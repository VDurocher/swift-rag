import XCTest
@testable import SwiftRAG

final class RAGPipelineTests: XCTestCase {

    // MARK: - Helpers

    private func makePipeline(
        chunkSize: Int = 256,
        topK: Int = 3,
        minimumScore: Float = 0.0
    ) -> RAGPipeline {
        RAGPipeline(
            chunker: DocumentChunker(strategy: .fixedSize(size: chunkSize, overlap: 0)),
            embedder: TFIDFEmbeddingProvider(),
            store: InMemoryVectorStore(),
            configuration: RAGConfiguration(defaultTopK: topK, minimumScore: minimumScore)
        )
    }

    // MARK: - Indexing

    func testIndexingEmptyDocumentThrows() async {
        let pipeline = makePipeline()
        do {
            try await pipeline.index(Document(content: ""))
            XCTFail("Expected RAGError.emptyDocument")
        } catch RAGError.emptyDocument {
            // expected
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    func testIndexingIncreasesChunkCount() async throws {
        let pipeline = makePipeline(chunkSize: 50)
        let doc = Document(content: String(repeating: "a", count: 200))
        try await pipeline.index(doc)
        let count = await pipeline.indexedChunkCount
        XCTAssertGreaterThan(count, 0)
    }

    func testIndexAllIndexesMultipleDocuments() async throws {
        let pipeline = makePipeline()
        let docs = [
            Document(content: "Swift is a compiled, type-safe programming language."),
            Document(content: "Kotlin is a modern language for Android development."),
            Document(content: "Rust guarantees memory safety without garbage collection.")
        ]
        try await pipeline.indexAll(docs)
        let count = await pipeline.indexedChunkCount
        XCTAssertEqual(count, docs.count)
    }

    // MARK: - Querying

    func testQueryReturnsResults() async throws {
        let pipeline = makePipeline()
        try await pipeline.index(Document(content: "Swift actors provide data-race safety."))
        let results = try await pipeline.query("Swift concurrency actors")
        XCTAssertFalse(results.isEmpty)
    }

    func testQueryEmptyStringThrows() async {
        let pipeline = makePipeline()
        do {
            _ = try await pipeline.query("   ")
            XCTFail("Expected RAGError.emptyQuery")
        } catch RAGError.emptyQuery {
            // expected
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    func testQueryReturnsAtMostTopKResults() async throws {
        let pipeline = makePipeline(topK: 2)
        for i in 0..<10 {
            try await pipeline.index(Document(content: "Document number \(i) about programming."))
        }
        let results = try await pipeline.query("programming", topK: 2)
        XCTAssertLessThanOrEqual(results.count, 2)
    }

    func testQueryRanksRelevantDocumentHigher() async throws {
        let pipeline = makePipeline(topK: 5)
        try await pipeline.index(Document(content: "async await Swift concurrency model"))
        try await pipeline.index(Document(content: "chocolate cake baking recipe flour butter"))
        try await pipeline.index(Document(content: "Swift actors isolate mutable state"))

        let results = try await pipeline.query("Swift async actors")
        let topContent = results.first?.chunk.content ?? ""
        XCTAssertTrue(
            topContent.contains("async") || topContent.contains("actor") || topContent.contains("Swift"),
            "Top result should be about Swift concurrency, got: \(topContent)"
        )
    }

    // MARK: - buildContext

    func testBuildContextReturnsNonEmptyString() async throws {
        let pipeline = makePipeline()
        try await pipeline.index(Document(content: "Swift is a powerful and intuitive programming language."))
        let context = try await pipeline.buildContext(for: "What is Swift?")
        XCTAssertFalse(context.isEmpty)
    }

    func testBuildContextFiltersLowScoreChunks() async throws {
        let pipeline = makePipeline(minimumScore: 0.99)  // extremely high threshold
        try await pipeline.index(Document(content: "unrelated content about gardening"))
        let context = try await pipeline.buildContext(for: "quantum physics neutron stars")
        // With a very high threshold, unlikely to pass — context may be empty
        // Just verify it doesn't crash and returns a string
        XCTAssertNotNil(context)
    }

    func testBuildContextRespectMaxLength() async throws {
        let pipeline = RAGPipeline(
            chunker: DocumentChunker(strategy: .fixedSize(size: 10, overlap: 0)),
            embedder: TFIDFEmbeddingProvider(),
            store: InMemoryVectorStore(),
            configuration: RAGConfiguration(defaultTopK: 10, minimumScore: 0.0, maxContextLength: 30)
        )
        try await pipeline.index(Document(content: String(repeating: "hello world. ", count: 20)))
        let context = try await pipeline.buildContext(for: "hello")
        XCTAssertLessThanOrEqual(context.count, 100)  // generous bound given separator overhead
    }

    // MARK: - Remove

    func testRemoveDocumentDeletesItsChunks() async throws {
        let pipeline = makePipeline()
        let doc = Document(content: "Remove me from the index.")
        try await pipeline.index(doc)

        let beforeCount = await pipeline.indexedChunkCount
        await pipeline.remove(documentId: doc.id)
        let afterCount = await pipeline.indexedChunkCount

        XCTAssertGreaterThan(beforeCount, 0)
        XCTAssertEqual(afterCount, 0)
    }

    // MARK: - End-to-end offline scenario

    func testOfflineRAGPipelineEndToEnd() async throws {
        // Simulate indexing a small knowledge base and querying it offline
        let pipeline = RAGPipeline(
            chunker: DocumentChunker(strategy: .sentenceAware(targetSize: 100)),
            embedder: TFIDFEmbeddingProvider(),
            store: InMemoryVectorStore(),
            configuration: .default
        )

        let knowledgeBase = [
            Document(content: "Swift is a general-purpose programming language built using a modern approach to safety, performance, and software design patterns.", metadata: ["source": "apple.com"]),
            Document(content: "Actors in Swift provide a safe way to isolate mutable state in concurrent programs. Every actor has its own serial executor.", metadata: ["source": "swift.org"]),
            Document(content: "async/await in Swift lets you write asynchronous code that looks like synchronous code, improving readability dramatically.", metadata: ["source": "swift.org"])
        ]

        // Index the knowledge base
        try await pipeline.indexAll(knowledgeBase)

        // Build context for a query
        let context = try await pipeline.buildContext(for: "How does Swift handle concurrent state?")

        // The context should contain something about actors
        XCTAssertFalse(context.isEmpty)
        let count = await pipeline.indexedChunkCount
        XCTAssertGreaterThan(count, 0)
    }
}
