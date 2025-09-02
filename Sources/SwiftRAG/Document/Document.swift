import Foundation

/// A source document to be indexed and retrieved.
///
/// Documents are the top-level unit of content. Before being stored they are
/// split into ``Chunk``s by a ``DocumentChunker``.
public struct Document: Sendable, Identifiable, Hashable {

    public let id: UUID
    public let content: String
    /// Arbitrary key-value pairs (title, source URL, author, date, …).
    public let metadata: [String: String]

    public init(
        id: UUID = UUID(),
        content: String,
        metadata: [String: String] = [:]
    ) {
        self.id = id
        self.content = content
        self.metadata = metadata
    }
}
