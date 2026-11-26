import AutoSpireBridge
import AutoSpireCore
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXNN

public struct LoadedTrainingCheckpoint {
    public let configuration: SceneModelConfiguration
    public let vocabulary: EntityVocabulary
    public let model: ScenePolicy
    public let optimizer: GRPOOptimizer
    public let completedRounds: Int
    public let experimentID: String
    public let policyID: String
}

public enum TrainingCheckpointError: Error, Equatable, LocalizedError {
    case invalid(String)
    case alreadyExists(String)

    public var errorDescription: String? {
        switch self {
        case .invalid(let reason): "Invalid training checkpoint: \(reason)"
        case .alreadyExists(let path): "Checkpoint already exists at \(path)"
        }
    }
}

public enum TrainingCheckpoint {
    private static let modelFilename = "model.safetensors"
    private static let adamFilename = "adam.safetensors"
    private static let optimizerFilename = "optimizer.safetensors"
    private static let manifestFilename = "checkpoint.json"
    private static let policyInputSchema = "scene-transformer-input-v4"

    /// Publish one immutable round in a new directory on the checkpoint volume.
    public static func save(
        in directory: URL, configuration: SceneModelConfiguration, vocabulary: EntityVocabulary,
        model: ScenePolicy, optimizer: GRPOOptimizer, completedRounds: Int, experimentID: String
    ) throws -> String {
        guard completedRounds >= 0, !experimentID.isEmpty else {
            throw TrainingCheckpointError.invalid("completedRounds and experimentID are required")
        }
        guard model.checkpointConfiguration == configuration, model.checkpointVocabulary == vocabulary else {
            throw TrainingCheckpointError.invalid("configuration and vocabulary must match the model")
        }
        let usesMuon = optimizer.configuration.kind == .muon
        if usesMuon, optimizer.muonParameterNames != GRPOOptimizer.hiddenMatrixNames(for: model) {
            throw TrainingCheckpointError.invalid("Muon parameter groups do not match the model")
        }
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let buffers = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
        try validateOptimizerBuffers(buffers, weights: weights, optimizer: optimizer)

        let manager = FileManager.default
        let parent = directory.deletingLastPathComponent()
        try manager.createDirectory(at: parent, withIntermediateDirectories: true)
        let stage = parent.appendingPathComponent(".grpo-checkpoint-\(UUID().uuidString)", isDirectory: true)
        try manager.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: stage) }

        let binding = PolicyBinding(
            inputSchema: policyInputSchema, observationSchema: ModelObservationProjection.schema,
            historySchema: LiveArchiveIdentity.historySchema, actionSchema: Publication.actionIRSchema,
            actionCodec: ActionCodec.version, samplingRule: OnlineScenePolicy.samplingRuleVersion,
            configuration: configuration, vocabulary: vocabulary,
            weightsSHA256: try tensorSHA256(weights))
        let buffersSHA256 = try tensorSHA256(buffers)
        let muon = usesMuon ? MuonBinding(
            configuration: optimizer.configuration, parameterNames: optimizer.muonParameterNames.sorted(),
            buffersSHA256: buffersSHA256) : nil
        let manifest = Manifest(
            policy: binding, policyID: try binding.identifier(),
            adam: usesMuon ? nil : optimizer.configuration.adamParameters,
            adamSHA256: usesMuon ? nil : buffersSHA256, muon: muon, optimizerID: try muon?.identifier(),
            completedRounds: completedRounds, experimentID: experimentID)

        let weightsFile = stage.appendingPathComponent(modelFilename)
        let buffersFile = stage.appendingPathComponent(usesMuon ? optimizerFilename : adamFilename)
        let manifestFile = stage.appendingPathComponent(manifestFilename)
        try MLX.save(arrays: weights, url: weightsFile)
        try MLX.save(arrays: buffers, url: buffersFile)
        try encoded(manifest).write(to: manifestFile)
        for file in [weightsFile, buffersFile, manifestFile, stage] { try synchronize(file) }
        let destination = directory.path(percentEncoded: false)
        if renamex_np(stage.path(percentEncoded: false), destination, UInt32(RENAME_EXCL)) != 0 {
            let code = errno
            if code == EEXIST { throw TrainingCheckpointError.alreadyExists(destination) }
            throw fileError(code, path: destination)
        }
        try synchronize(parent)
        return manifest.policyID
    }

    public static func load(from directory: URL) throws -> LoadedTrainingCheckpoint {
        let manifest = try readManifest(from: directory)
        let (model, weights) = try readModel(from: directory, manifest: manifest)
        let optimizer: GRPOOptimizer
        let fileName: String
        let buffersSHA256: String
        if let muon = manifest.muon {
            guard manifest.adam == nil, manifest.adamSHA256 == nil, muon.configuration.kind == .muon,
                  try muon.identifier() == manifest.optimizerID else {
                throw TrainingCheckpointError.invalid("Muon manifest does not match its identity")
            }
            optimizer = try muon.configuration.makeOptimizer(for: model)
            guard optimizer.muonParameterNames.sorted() == muon.parameterNames else {
                throw TrainingCheckpointError.invalid("Muon parameter groups do not match the model")
            }
            fileName = optimizerFilename
            buffersSHA256 = muon.buffersSHA256
        } else {
            guard let adam = manifest.adam, let digest = manifest.adamSHA256, manifest.optimizerID == nil else {
                throw TrainingCheckpointError.invalid("missing Adam configuration or tensor identity")
            }
            optimizer = try GRPOOptimizerConfiguration(adamParameters: adam).makeOptimizer(for: model)
            fileName = adamFilename
            buffersSHA256 = digest
        }
        let buffers = try MLX.loadArrays(url: directory.appendingPathComponent(fileName))
        try validateOptimizerBuffers(buffers, weights: weights, optimizer: optimizer)
        guard try tensorSHA256(buffers) == buffersSHA256 else {
            throw TrainingCheckpointError.invalid("optimizer buffers do not match their identity")
        }
        optimizer.update(parameters: ModuleParameters.unflattened(buffers))
        return LoadedTrainingCheckpoint(
            configuration: manifest.policy.configuration, vocabulary: manifest.policy.vocabulary,
            model: model, optimizer: optimizer, completedRounds: manifest.completedRounds,
            experimentID: manifest.experimentID, policyID: manifest.policyID)
    }

    public static func loadOnlinePolicy(from directory: URL) throws -> (policy: OnlineScenePolicy, policyID: String) {
        let manifest = try readManifest(from: directory)
        let (model, _) = try readModel(from: directory, manifest: manifest)
        return (OnlineScenePolicy(model: model), manifest.policyID)
    }

    private static func readManifest(from directory: URL) throws -> Manifest {
        let manifestFile = directory.appendingPathComponent(manifestFilename)
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestFile))
        let policy = manifest.policy
        guard manifest.completedRounds >= 0, !manifest.experimentID.isEmpty,
              policy.inputSchema == policyInputSchema, policy.observationSchema == ModelObservationProjection.schema,
              policy.historySchema == LiveArchiveIdentity.historySchema, policy.actionSchema == Publication.actionIRSchema,
              policy.actionCodec == ActionCodec.version, policy.samplingRule == OnlineScenePolicy.samplingRuleVersion,
              try policy.identifier() == manifest.policyID else {
            throw TrainingCheckpointError.invalid("manifest and policy input identity disagree")
        }
        return manifest
    }

    private static func readModel(
        from directory: URL, manifest: Manifest
    ) throws -> (ScenePolicy, [String: MLXArray]) {
        let model = try manifest.policy.configuration.makePolicy(vocabulary: manifest.policy.vocabulary)
        let weights = try MLX.loadArrays(url: directory.appendingPathComponent(modelFilename))
        let expected = model.parameters().flattened()
        guard expected.count == weights.count, expected.allSatisfy({
            weights[$0.0]?.shape == $0.1.shape && weights[$0.0]?.dtype == $0.1.dtype
        }) else {
            throw TrainingCheckpointError.invalid("model parameter names, shapes or dtypes do not match the configuration")
        }
        guard try tensorSHA256(weights) == manifest.policy.weightsSHA256 else {
            throw TrainingCheckpointError.invalid("model parameters do not match their identity")
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        return (model, weights)
    }

    private static func validateOptimizerBuffers(
        _ buffers: [String: MLXArray], weights: [String: MLXArray], optimizer: GRPOOptimizer
    ) throws {
        guard optimizer.configuration.kind == .muon else {
            try validateAdamBuffers(buffers, weights: weights)
            return
        }
        var adamWBuffers: [String: MLXArray] = [:]
        let muonPrefix = "states.0."
        let adamWPrefix = "states.1."
        for (key, buffer) in buffers {
            if key.hasPrefix(muonPrefix) {
                let name = String(key.dropFirst(muonPrefix.count))
                guard optimizer.muonParameterNames.contains(name), let weight = weights[name],
                      buffer.shape == weight.shape, buffer.dtype == weight.dtype else {
                    throw TrainingCheckpointError.invalid("mismatched Muon momentum buffer for \(name)")
                }
            } else if key.hasPrefix(adamWPrefix) {
                adamWBuffers[String(key.dropFirst(adamWPrefix.count))] = buffer
            } else {
                throw TrainingCheckpointError.invalid("unexpected optimizer buffer \(key)")
            }
        }
        try validateAdamBuffers(adamWBuffers, weights: weights, excluding: optimizer.muonParameterNames)
    }

    private static func validateAdamBuffers(
        _ buffers: [String: MLXArray], weights: [String: MLXArray], excluding: Set<String> = []
    ) throws {
        var activeParameters = Set<String>()
        for key in buffers.keys {
            guard let dot = key.lastIndex(of: "."), ["m", "v", "step"].contains(key[key.index(after: dot)...]) else {
                throw TrainingCheckpointError.invalid("unexpected Adam buffer \(key)")
            }
            activeParameters.insert(String(key[..<dot]))
        }
        for key in activeParameters {
            guard !excluding.contains(key), let weight = weights[key],
                  let m = buffers[key + ".m"], let v = buffers[key + ".v"],
                  let step = buffers[key + ".step"], m.shape == weight.shape, v.shape == weight.shape,
                  m.dtype == weight.dtype, v.dtype == weight.dtype,
                  step.shape.isEmpty, step.dtype == .int32 else {
                throw TrainingCheckpointError.invalid("incomplete or mismatched Adam buffers for \(key)")
            }
        }
    }

    private static func tensorSHA256(_ arrays: [String: MLXArray]) throws -> String {
        var digest = SHA256()
        MLX.eval(Array(arrays.values))
        for (name, array) in arrays.sorted(by: { $0.key < $1.key }) {
            let header = TensorHeader(name: name, dtype: String(describing: array.dtype), shape: array.shape)
            digest.update(data: try encoded(header))
            digest.update(data: Data([0x0a]))
            digest.update(data: array.asData(access: .noCopyIfContiguous).data)
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func encoded(_ value: some Encodable) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(value)
    }

    private static func synchronize(_ url: URL) throws {
        let path = url.path(percentEncoded: false)
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else { throw fileError(errno, path: path) }
        defer { _ = close(descriptor) }
        guard fsync(descriptor) == 0 else { throw fileError(errno, path: path) }
    }

    private static func fileError(_ code: Int32, path: String) -> NSError {
        NSError(domain: NSPOSIXErrorDomain, code: Int(code), userInfo: [NSFilePathErrorKey: path])
    }

    private struct Manifest: Codable {
        let policy: PolicyBinding
        let policyID: String
        let adam: GRPOOptimizerConfiguration.AdamParameters?
        let adamSHA256: String?
        let muon: MuonBinding?
        let optimizerID: String?
        let completedRounds: Int
        let experimentID: String
    }

    private struct MuonBinding: Codable {
        let configuration: GRPOOptimizerConfiguration
        let parameterNames: [String]
        let buffersSHA256: String

        func identifier() throws -> String { sha256Hex(try encoded(self)) }
    }

    private struct PolicyBinding: Codable {
        let inputSchema: String
        let observationSchema: String
        let historySchema: String
        let actionSchema: String
        let actionCodec: String
        let samplingRule: String
        let configuration: SceneModelConfiguration
        let vocabulary: EntityVocabulary
        let weightsSHA256: String

        func identifier() throws -> String { sha256Hex(try encoded(self)) }
    }

    private struct TensorHeader: Encodable {
        let name: String
        let dtype: String
        let shape: [Int]
    }

}
