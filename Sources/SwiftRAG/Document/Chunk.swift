import Foundation

/// A text fragment produced by splitting a ``Document``.
///
/// Chunks are the atomic unit stored in the ``VectorStore``. Each chunk carries
/// a reference back to its source document and its position within it.
public struct Chunk: Sendable, Identifiable, Hashable {

    public let id: UUID
    /// The document this chunk was extracted from.
    public let documentId: UUID
    public let content: String
    /// Zero-based position among all chunks of the same document.
    public let index: Int
    /// Character range within the original document content.
    public let characterRange: Range<Int>
    /// Inherited + chunk-specific metadata (e.g. page number, section title).
    public let metadata: [String: String]

    public init(
        id: UUID = UUID(),
        documentId: UUID,
        content: String,
        index: Int,
        characterRange: Range<Int>,
        metadata: [String: String] = [:]
    ) {
        self.id = id
        self.documentId = documentId
        self.content = content
        self.index = index
        self.characterRange = characterRange
        self.metadata = metadata
    }
}
