// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "WaveLab",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "WaveLabCore", targets: ["WaveLabCore"]),
        .executable(name: "WaveLabApp", targets: ["WaveLabApp"])
    ],
    dependencies: [
        // LaTeX typesetting with OpenType math fonts, drawn with Core Text.
        .package(url: "https://github.com/mgriebling/SwiftMath.git", from: "1.7.0")
    ],
    targets: [
        .target(
            name: "WaveLabCore",
            resources: [
                .copy("Kernels/Kernels.metal")
            ]
        ),
        .executableTarget(
            name: "WaveLabApp",
            dependencies: [
                "WaveLabCore",
                .product(name: "SwiftMath", package: "SwiftMath")
            ],
            resources: [
                .copy("Shaders/RenderShaders.metal")
            ]
        ),
        .testTarget(
            name: "WaveLabCoreTests",
            dependencies: [
                "WaveLabCore",
                .product(name: "SwiftMath", package: "SwiftMath")
            ]
        )
    ]
)
