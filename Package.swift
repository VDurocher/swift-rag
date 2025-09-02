// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SwiftRAG",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
        .watchOS(.v9),
        .tvOS(.v16)
    ],
    products: [
        .library(name: "SwiftRAG", targets: ["SwiftRAG"])
    ],
    targets: [
        .target(
            name: "SwiftRAG",
            path: "Sources/SwiftRAG"
        ),
        .testTarget(
            name: "SwiftRAGTests",
            dependencies: ["SwiftRAG"],
            path: "Tests/SwiftRAGTests"
        )
    ]
)
