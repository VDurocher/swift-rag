import XCTest
@testable import SwiftRAG

final class EmbeddingVectorTests: XCTestCase {

    // MARK: - Magnitude

    func testMagnitudeOfUnitVector() {
        let v = EmbeddingVector([1, 0, 0])
        XCTAssertEqual(v.magnitude, 1.0, accuracy: 1e-6)
    }

    func testMagnitudeOfZeroVector() {
        let v = EmbeddingVector([0, 0, 0])
        XCTAssertEqual(v.magnitude, 0.0, accuracy: 1e-6)
    }

    func testMagnitudeGeneral() {
        let v = EmbeddingVector([3, 4])   // magnitude = 5
        XCTAssertEqual(v.magnitude, 5.0, accuracy: 1e-5)
    }

    // MARK: - Normalisation

    func testNormalizedVectorHasUnitMagnitude() {
        let v = EmbeddingVector([3, 4]).normalized()
        XCTAssertEqual(v.magnitude, 1.0, accuracy: 1e-6)
    }

    func testNormalizedZeroVectorIsUnchanged() {
        let v = EmbeddingVector([0, 0, 0]).normalized()
        XCTAssertEqual(v.values, [0, 0, 0])
    }

    // MARK: - Dot product

    func testDotProductOrthogonalVectors() {
        let a = EmbeddingVector([1, 0])
        let b = EmbeddingVector([0, 1])
        XCTAssertEqual(a.dot(b), 0, accuracy: 1e-6)
    }

    func testDotProductParallelVectors() {
        let a = EmbeddingVector([1, 0]).normalized()
        let b = EmbeddingVector([2, 0]).normalized()
        XCTAssertEqual(a.dot(b), 1.0, accuracy: 1e-5)
    }

    // MARK: - Cosine similarity

    func testCosineSimilarityIdenticalVectors() {
        let v = EmbeddingVector([1, 2, 3])
        XCTAssertEqual(v.cosineSimilarity(to: v), 1.0, accuracy: 1e-5)
    }

    func testCosineSimilarityOppositeVectors() {
        let a = EmbeddingVector([1, 0])
        let b = EmbeddingVector([-1, 0])
        XCTAssertEqual(a.cosineSimilarity(to: b), -1.0, accuracy: 1e-5)
    }

    func testCosineSimilarityOrthogonalVectors() {
        let a = EmbeddingVector([1, 0])
        let b = EmbeddingVector([0, 1])
        XCTAssertEqual(a.cosineSimilarity(to: b), 0.0, accuracy: 1e-5)
    }

    func testCosineSimilaritySymmetry() {
        let a = EmbeddingVector([1, 2, 3])
        let b = EmbeddingVector([4, 5, 6])
        XCTAssertEqual(a.cosineSimilarity(to: b), b.cosineSimilarity(to: a), accuracy: 1e-5)
    }

    // MARK: - Euclidean distance

    func testEuclideanDistanceSameVector() {
        let v = EmbeddingVector([1, 2, 3])
        XCTAssertEqual(v.euclideanDistance(to: v), 0.0, accuracy: 1e-6)
    }

    func testEuclideanDistanceKnownValue() {
        let a = EmbeddingVector([0, 0])
        let b = EmbeddingVector([3, 4])
        XCTAssertEqual(a.euclideanDistance(to: b), 5.0, accuracy: 1e-5)
    }

    func testEuclideanSimilarityDecaysWithDistance() {
        let origin = EmbeddingVector([0, 0])
        let near   = EmbeddingVector([1, 0])
        let far    = EmbeddingVector([10, 0])
        XCTAssertGreaterThan(origin.euclideanSimilarity(to: near),
                             origin.euclideanSimilarity(to: far))
    }

    // MARK: - Arithmetic

    func testMeanPoolAverage() {
        let a = EmbeddingVector([2, 4])
        let b = EmbeddingVector([4, 8])
        let mean = EmbeddingVector.meanPool([a, b])
        XCTAssertEqual(mean.values[0], 3.0, accuracy: 1e-6)
        XCTAssertEqual(mean.values[1], 6.0, accuracy: 1e-6)
    }

    func testAdditionElementWise() {
        let a = EmbeddingVector([1, 2])
        let b = EmbeddingVector([3, 4])
        let sum = a + b
        XCTAssertEqual(sum.values, [4, 6])
    }
}
