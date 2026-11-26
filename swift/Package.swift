// swift-tools-version: 6.3
import PackageDescription

let useModelWMO = Context.environment["AUTOSPIRE_SWIFT_MODEL_WMO"] == "1"

let package = Package(
    name: "AutoSpire",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "AutoSpireCore", targets: ["AutoSpireCore"]),
        .library(name: "AutoSpireBridge", targets: ["AutoSpireBridge"]),
        .library(name: "AutoSpireModel", targets: ["AutoSpireModel"]),
        .executable(name: "autospire", targets: ["AutoSpireCLI"]),
        .executable(name: "autospire-model", targets: ["AutoSpireModelCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-protobuf.git", exact: "1.39.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.33.0"),
    ],
    targets: [
        .target(name: "AutoSpireCore"),
        .target(name: "AutoSpireBridge", dependencies: [
            "AutoSpireCore",
            .product(name: "SwiftProtobuf", package: "swift-protobuf"),
        ]),
        .target(
            name: "AutoSpireModel",
            dependencies: [
                "AutoSpireCore",
                "AutoSpireBridge",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            resources: [.copy("SceneAttentionMetal")],
            swiftSettings: useModelWMO ? [
                // SwiftPM's debug plan expects one object per source, so use threaded WMO.
                .unsafeFlags(["-whole-module-optimization", "-disable-batch-mode", "-num-threads", "1"],
                             .when(configuration: .debug)),
            ] : []),
        .executableTarget(name: "AutoSpireCLI", dependencies: ["AutoSpireCore", "AutoSpireBridge"]),
        .executableTarget(
            name: "AutoSpireModelCLI",
            dependencies: [
                "AutoSpireCore", "AutoSpireBridge", "AutoSpireModel",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ]),
        .testTarget(name: "AutoSpireCoreTests", dependencies: ["AutoSpireCore"]),
        .testTarget(name: "AutoSpireBridgeTests", dependencies: ["AutoSpireBridge", "AutoSpireCore"]),
        .testTarget(
            name: "AutoSpireModelTests",
            dependencies: [
                "AutoSpireModel", "AutoSpireCore", "AutoSpireBridge",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ]),
    ])
