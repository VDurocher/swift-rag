import XCTest
@testable import SwiftRAG

final class InMemoryVectorStoreTests: XCTestCase {

    private func makeChunk(documentId: UUID = UUID(), index: Int = 0, content: String = "test") -> Chunk {
        Chunk(documentId: documentId, content: content, index: index, characterRange: 0..<content.count)
    }

    // MARK: - Insert & count

    func testCountStartsAtZero() async {
        let store = InMemoryVectorStore()
        let count = await store.count
        XCTAssertEqual(count, 0)
    }

    func testCountIncreasesAfterInsert() async {
        let store = InMemoryVectorStore()
        await store.insert(chunk: makeChunk(), embedding: EmbeddingVector([1, 0]))
        let count = await store.count
        XCTAssertEqual(count, 1)
    }

    // MARK: - Search

    func testSearchOnEmptyStoreReturnsEmpty() async {
        let store = InMemoryVectorStore()
        let results = await store.search(query: EmbeddingVector([1, 0]), topK: 5)
        XCTAssertTrue(results.isEmpty)
    }

    func testSearchReturnsMostSimilarFirst() async {
        let store = InMemoryVectorStore(metric: .cosine)

        let chunkA = makeChunk(content: "A")
        let chunkB = makeChunk(content: "B")

        await store.insert(chunk: chunkA, embedding: EmbeddingVector([1, 0]).normalized())
        await store.insert(chunk: chunkB, embedding: EmbeddingVector([0, 1]).normalized())

        let query   = EmbeddingVector([1, 0]).normalized()
        let results = await store.search(query: query, topK: 2)

        XCTAssertEqual(results.first?.chunk.content, "A")
        XCTAssertGreaterThan(results[0].score, results[1].score)
    }

    func testSearchRespectsTopK() async {
        let store = InMemoryVectorStore()
        for i in 0..<10 {
            await store.insert(chunk: makeChunk(index: i), embedding: EmbeddingVector([Float(i), 0]))
        }
        let results = await store.search(query: EmbeddingVector([1, 0]), topK: 3)
        XCTAssertEqual(results.count, 3)
    }

    func testTopKLargerThanIndexReturnsAll() async {
        let store = InMemoryVectorStore()
        await store.insert(chunk: makeChunk(), embedding: EmbeddingVector([1, 0]))
        let results = await store.search(query: EmbeddingVector([1, 0]), topK: 100)
        XCTAssertEqual(results.count, 1)
    }

    // MARK: - Remove

    func testRemoveDeletesChunksByDocumentId() async {
        let store = InMemoryVectorStore()
        let docId = UUID()
        await store.insert(chunk: makeChunk(documentId: docId), embedding: EmbeddingVector([1, 0]))
        await store.insert(chunk: makeChunk(documentId: docId), embedding: EmbeddingVector([0, 1]))
        await store.insert(chunk: makeChunk(),                   embedding: EmbeddingVector([1, 1]))

        await store.remove(documentId: docId)
        let count = await store.count
        XCTAssertEqual(count, 1)
    }

    func testRemoveNonExistentDocumentIdIsNoOp() async {
        let store = InMemoryVectorStore()
        await store.insert(chunk: makeChunk(), embedding: EmbeddingVector([1, 0]))
        await store.remove(documentId: UUID())
        let count = await store.count
        XCTAssertEqual(count, 1)
    }

    // MARK: - Flush

    func testFlushEmptiesStore() async {
        let store = InMemoryVectorStore()
        await store.insert(chunk: makeChunk(), embedding: EmbeddingVector([1, 0]))
        await store.flush()
        let count = await store.count
        XCTAssertEqual(count, 0)
    }

    // MARK: - Similarity metrics

    func testEuclideanMetricScoresCorrectly() async {
        let store = InMemoryVectorStore(metric: .euclidean)
        let chunkA = makeChunk(content: "near")
        let chunkB = makeChunk(content: "far")
        await store.insert(chunk: chunkA, embedding: EmbeddingVector([1, 0]))
        await store.insert(chunk: chunkB, embedding: EmbeddingVector([10, 0]))

        let results = await store.search(query: EmbeddingVector([1.1, 0]), topK: 2)
        XCTAssertEqual(results.first?.chunk.content, "near")
    }
}
