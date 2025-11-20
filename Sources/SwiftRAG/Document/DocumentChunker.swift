import Foundation

// MARK: - Chunking strategies

/// Controls how a ``DocumentChunker`` splits documents.
public enum ChunkingStrategy: Sendable {

    /// Split at a fixed character count with an optional overlap window.
    ///
    /// - Parameters:
    ///   - size: Target character count per chunk.
    ///   - overlap: Characters shared between consecutive chunks. Must be < size.
    case fixedSize(size: Int, overlap: Int = 0)

    /// Respect sentence boundaries while targeting an approximate size.
    ///
    /// Sentences are accumulated until adding the next one would exceed
    /// `targetSize`. The overlap is a number of trailing sentences carried
    /// into the next chunk.
    ///
    /// - Parameters:
    ///   - targetSize: Soft character limit per chunk.
    ///   - overlapSentences: Trailing sentences to repeat in the next chunk.
    case sentenceAware(targetSize: Int, overlapSentences: Int = 1)
}

// MARK: - Chunker

/// Splits ``Document``s into overlapping ``Chunk``s suitable for embedding.
public struct DocumentChunker: Sendable {

    private let strategy: ChunkingStrategy

    public init(strategy: ChunkingStrategy = .fixedSize(size: 512, overlap: 64)) {
        if case .fixedSize(let size, let overlap) = strategy {
            precondition(overlap >= 0, "Overlap must be non-negative")
            precondition(overlap < size, "Overlap must be smaller than chunk size")
        }
        if case .sentenceAware(let targetSize, let overlapSentences) = strategy {
            precondition(targetSize > 0, "targetSize must be positive")
            precondition(overlapSentences >= 0, "overlapSentences must be non-negative")
        }
        self.strategy = strategy
    }

    /// Split `document` into an ordered array of ``Chunk``s.
    /// Returns an empty array when the document content is empty.
    public func chunk(_ document: Document) -> [Chunk] {
        let content = document.content
        guard !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return []
        }

        switch strategy {
        case .fixedSize(let size, let overlap):
            return fixedSizeChunks(document: document, size: size, overlap: overlap)
        case .sentenceAware(let targetSize, let overlapSentences):
            return sentenceAwareChunks(
                document: document,
                targetSize: targetSize,
                overlapSentences: overlapSentences
            )
        }
    }

    // MARK: - Fixed-size

    private func fixedSizeChunks(document: Document, size: Int, overlap: Int) -> [Chunk] {
        let content = document.content
        let chars = Array(content.unicodeScalars)
        guard !chars.isEmpty else { return [] }

        var chunks: [Chunk] = []
        var start = 0
        var index = 0

        while start < chars.count {
            let end = min(start + size, chars.count)
            let rangeSlice = chars[start..<end]
            let text = String(String.UnicodeScalarView(rangeSlice))

            chunks.append(Chunk(
                documentId: document.id,
                content: text,
                index: index,
                characterRange: start..<end,
                metadata: document.metadata
            ))

            let step = size - overlap
            start += step > 0 ? step : size
            index += 1
        }

        return chunks
    }

    // MARK: - Sentence-aware

    private func sentenceAwareChunks(
        document: Document,
        targetSize: Int,
        overlapSentences: Int
    ) -> [Chunk] {
        let sentences = splitSentences(document.content)
        guard !sentences.isEmpty else { return [] }

        var chunks: [Chunk] = []
        var chunkIndex = 0
        var sentenceIndex = 0

        while sentenceIndex < sentences.count {
            var accumulated: [String] = []
            var charCount = 0
            var localIndex = sentenceIndex

            // Accumulate sentences until we reach targetSize
            while localIndex < sentences.count {
                let sentence = sentences[localIndex].text
                if charCount + sentence.count > targetSize && !accumulated.isEmpty {
                    break
                }
                accumulated.append(sentence)
                charCount += sentence.count + 1 // +1 for joining space
                localIndex += 1
            }

            // Compute the character range in the original document
            let startOffset = sentences[sentenceIndex].offset
            let lastIncluded = localIndex - 1
            let endOffset = sentences[lastIncluded].offset + sentences[lastIncluded].text.count

            let text = accumulated.joined(separator: " ")
            chunks.append(Chunk(
                documentId: document.id,
                content: text,
                index: chunkIndex,
                characterRange: startOffset..<endOffset,
                metadata: document.metadata
            ))

            // Advance, keeping overlapSentences sentences from this chunk
            let consumed = localIndex - sentenceIndex
            let advance = max(1, consumed - overlapSentences)
            sentenceIndex += advance
            chunkIndex += 1
        }

        return chunks
    }

    // MARK: - Sentence splitter

    private struct OffsetSentence {
        let text: String
        let offset: Int
    }

    /// Split text into sentences using punctuation heuristics.
    /// Handles abbreviations by requiring an uppercase character after the boundary.
    private func splitSentences(_ text: String) -> [OffsetSentence] {
        var sentences: [OffsetSentence] = []
        var current = ""
        var currentOffset = 0
        let chars = Array(text)
        var i = 0

        while i < chars.count {
            current.append(chars[i])

            let isTerminator = ".!?".contains(chars[i])
            if isTerminator {
                // Look past whitespace
                var j = i + 1
                while j < chars.count && chars[j].isWhitespace { j += 1 }

                let nextIsUpperOrEnd = j >= chars.count || chars[j].isUppercase || chars[j] == "\n"
                if nextIsUpperOrEnd {
                    let trimmed = current.trimmingCharacters(in: .whitespaces)
                    if !trimmed.isEmpty {
                        sentences.append(OffsetSentence(text: trimmed, offset: currentOffset))
                    }
                    currentOffset = j
                    current = ""
                    i = j
                    continue
                }
            }

            i += 1
        }

        let trimmed = current.trimmingCharacters(in: .whitespaces)
        if !trimmed.isEmpty {
            sentences.append(OffsetSentence(text: trimmed, offset: currentOffset))
        }

        return sentences
    }
}
