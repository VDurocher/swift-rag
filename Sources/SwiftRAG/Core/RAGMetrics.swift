import Foundation

// MARK: - RAGMetrics

/// Records performance and quality metrics for a RAG pipeline session.
///
/// Attach to a `RAGPipeline` to track indexing throughput, query latency,
/// and result quality over time.
///
/// ```swift
/// let metrics = RAGMetrics()
/// let pipeline = RAGPipeline(embedding: provider, store: store, metrics: metrics)
/// let context = try await pipeline.buildContext(for: "What is Swift concurrency?")
/// print(metrics.averageQueryLatency)
/// ```
public actor RAGMetrics {

    // MARK: - QueryRecord

    public struct QueryRecord: Sendable {
        public let query: String
        public let topK: Int
        public let resultCount: Int
        public let topScore: Float
        public let latency: TimeInterval
        public let timestamp: Date
    }

    // MARK: - IndexRecord

    public struct IndexRecord: Sendable {
        public let documentID: String
        public let chunkCount: Int
        public let latency: TimeInterval
        public let timestamp: Date
    }

    // MARK: - State

    private var queryRecords: [QueryRecord] = []
    private var indexRecords: [IndexRecord] = []

    // MARK: - Recording

    public func recordQuery(
        _ query: String,
        topK: Int,
        resultCount: Int,
        topScore: Float,
        latency: TimeInterval
    ) {
        queryRecords.append(QueryRecord(
            query: query,
            topK: topK,
            resultCount: resultCount,
            topScore: topScore,
            latency: latency,
            timestamp: Date()
        ))
    }

    public func recordIndex(documentID: String, chunkCount: Int, latency: TimeInterval) {
        indexRecords.append(IndexRecord(
            documentID: documentID,
            chunkCount: chunkCount,
            latency: latency,
            timestamp: Date()
        ))
    }

    // MARK: - Aggregates

    /// Average latency across all queries, in seconds.
    public var averageQueryLatency: TimeInterval {
        guard !queryRecords.isEmpty else { return 0 }
        return queryRecords.map(\.latency).reduce(0, +) / Double(queryRecords.count)
    }

    /// Average top-result cosine score across all queries.
    public var averageTopScore: Float {
        guard !queryRecords.isEmpty else { return 0 }
        return queryRecords.map(\.topScore).reduce(0, +) / Float(queryRecords.count)
    }

    /// Total number of chunks indexed.
    public var totalChunksIndexed: Int {
        indexRecords.map(\.chunkCount).reduce(0, +)
    }

    /// Total number of documents indexed.
    public var totalDocumentsIndexed: Int {
        indexRecords.count
    }

    /// Number of queries recorded.
    public var queryCount: Int { queryRecords.count }

    /// Resets all recorded metrics.
    public func reset() {
        queryRecords.removeAll()
        indexRecords.removeAll()
    }
}
