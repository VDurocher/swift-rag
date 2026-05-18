import XCTest
@testable import SwiftRAG

final class RAGMetricsTests: XCTestCase {

    func testInitialStateIsEmpty() async {
        let metrics = RAGMetrics()
        let count = await metrics.queryCount
        let chunks = await metrics.totalChunksIndexed
        XCTAssertEqual(count, 0)
        XCTAssertEqual(chunks, 0)
    }

    func testRecordQueryUpdatesCount() async {
        let metrics = RAGMetrics()
        await metrics.recordQuery("test", topK: 5, resultCount: 3, topScore: 0.85, latency: 0.05)
        let count = await metrics.queryCount
        XCTAssertEqual(count, 1)
    }

    func testAverageQueryLatency() async {
        let metrics = RAGMetrics()
        await metrics.recordQuery("q1", topK: 5, resultCount: 3, topScore: 0.8, latency: 0.1)
        await metrics.recordQuery("q2", topK: 5, resultCount: 3, topScore: 0.9, latency: 0.3)
        let avg = await metrics.averageQueryLatency
        XCTAssertEqual(avg, 0.2, accuracy: 0.001)
    }

    func testAverageTopScore() async {
        let metrics = RAGMetrics()
        await metrics.recordQuery("q1", topK: 3, resultCount: 2, topScore: 0.6, latency: 0.05)
        await metrics.recordQuery("q2", topK: 3, resultCount: 2, topScore: 0.8, latency: 0.05)
        let avg = await metrics.averageTopScore
        XCTAssertEqual(avg, 0.7, accuracy: 0.001)
    }

    func testRecordIndexUpdatesChunkCount() async {
        let metrics = RAGMetrics()
        await metrics.recordIndex(documentID: "doc1", chunkCount: 5, latency: 0.02)
        await metrics.recordIndex(documentID: "doc2", chunkCount: 3, latency: 0.01)
        let total = await metrics.totalChunksIndexed
        let docs = await metrics.totalDocumentsIndexed
        XCTAssertEqual(total, 8)
        XCTAssertEqual(docs, 2)
    }

    func testResetClearsAll() async {
        let metrics = RAGMetrics()
        await metrics.recordQuery("q", topK: 5, resultCount: 1, topScore: 0.5, latency: 0.1)
        await metrics.recordIndex(documentID: "d", chunkCount: 4, latency: 0.02)
        await metrics.reset()
        let count = await metrics.queryCount
        let chunks = await metrics.totalChunksIndexed
        XCTAssertEqual(count, 0)
        XCTAssertEqual(chunks, 0)
    }
}
