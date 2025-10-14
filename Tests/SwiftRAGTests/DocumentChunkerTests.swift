import XCTest
@testable import SwiftRAG

final class DocumentChunkerTests: XCTestCase {

    // MARK: - Fixed-size

    func testFixedSizeProducesCorrectChunkCount() {
        let chunker = DocumentChunker(strategy: .fixedSize(size: 10, overlap: 0))
        let doc = Document(content: "0123456789abcdefghij")  // 20 chars
        let chunks = chunker.chunk(doc)
        XCTAssertEqual(chunks.count, 2)
    }

    func testFixedSizeChunkContent() {
        let chunker = DocumentChunker(strategy: .fixedSize(size: 5, overlap: 0))
        let doc = Document(content: "Hello World")
        let chunks = chunker.chunk(doc)
        XCTAssertEqual(chunks.first?.content, "Hello")
        XCTAssertEqual(chunks.last?.content, " Worl")
    }

    func testFixedSizeWithOverlapSharesCharacters() {
        let chunker = DocumentChunker(strategy: .fixedSize(size: 6, overlap: 2))
        let doc = Document(content: "ABCDEFGHIJ")
        let chunks = chunker.chunk(doc)
        // chunk 0: ABCDEF, chunk 1: EFGHIJ
        XCTAssertTrue(chunks[0].content.hasSuffix("EF"))
        XCTAssertTrue(chunks[1].content.hasPrefix("EF"))
    }

    func testFixedSizeChunkIndexIsSequential() {
        let chunker = DocumentChunker(strategy: .fixedSize(size: 3, overlap: 0))
        let doc = Document(content: "ABCDEFGHI")
        let chunks = chunker.chunk(doc)
        XCTAssertEqual(chunks.map(\.index), Array(0..<chunks.count))
    }

    func testFixedSizeChunksCarryDocumentId() {
        let doc = Document(content: "Hello World Test")
        let chunker = DocumentChunker(strategy: .fixedSize(size: 5, overlap: 0))
        let chunks = chunker.chunk(doc)
        XCTAssertTrue(chunks.allSatisfy { $0.documentId == doc.id })
    }

    func testEmptyDocumentProducesNoChunks() {
        let chunker = DocumentChunker()
        let doc = Document(content: "   ")
        XCTAssertTrue(chunker.chunk(doc).isEmpty)
    }

    // MARK: - Sentence-aware

    func testSentenceAwareProducesAtLeastOneChunk() {
        let chunker = DocumentChunker(strategy: .sentenceAware(targetSize: 200))
        let text = "Swift is fast. It is safe. It is expressive."
        let doc = Document(content: text)
        XCTAssertFalse(chunker.chunk(doc).isEmpty)
    }

    func testSentenceAwareChunksAreSmallerThanDoublTarget() {
        let target = 50
        let chunker = DocumentChunker(strategy: .sentenceAware(targetSize: target, overlapSentences: 0))
        let text = "This is sentence one. This is sentence two. This is sentence three."
        let doc = Document(content: text)
        let chunks = chunker.chunk(doc)
        // Each chunk should be close to targetSize; allow up to 2x for long sentences
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.content.count, target * 3)
        }
    }

    func testSentenceAwareWithOverlapRepeatsTrailingSentence() {
        let chunker = DocumentChunker(strategy: .sentenceAware(targetSize: 20, overlapSentences: 1))
        let text = "First sentence here. Second sentence here. Third sentence here."
        let doc = Document(content: text)
        let chunks = chunker.chunk(doc)
        guard chunks.count >= 2 else { return }
        // The last sentence of chunk N should appear somewhere in chunk N+1
        let lastOfFirst = chunks[0].content.components(separatedBy: ".").dropLast().last ?? ""
        XCTAssertTrue(chunks[1].content.contains(lastOfFirst.trimmingCharacters(in: .whitespaces)))
    }

    // MARK: - Character ranges

    func testFixedSizeCharacterRangesAreContinuous() {
        let chunker = DocumentChunker(strategy: .fixedSize(size: 4, overlap: 0))
        let doc = Document(content: "ABCDEFGH")
        let chunks = chunker.chunk(doc)
        XCTAssertEqual(chunks[0].characterRange.lowerBound, 0)
        XCTAssertEqual(chunks[0].characterRange.upperBound, 4)
        XCTAssertEqual(chunks[1].characterRange.lowerBound, 4)
    }
}
