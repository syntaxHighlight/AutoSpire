import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@testable import AutoSpireModel

@Test func sceneModelConfigurationValidatesDecodedDimensions() throws {
    let configuration = try tinyConfiguration()
    let encoded = try JSONEncoder().encode(configuration)
    #expect(try JSONDecoder().decode(SceneModelConfiguration.self, from: encoded) == configuration)

    let invalid = Data("""
        {"width":8,"heads":3,"historySlots":2,"historyLayers":1,"sceneLayers":1,"decoderLayers":1,"precision":"float32"}
        """.utf8)
    #expect(throws: SceneModelConfigurationError.self) {
        try JSONDecoder().decode(SceneModelConfiguration.self, from: invalid)
    }
    #expect(throws: SceneModelConfigurationError.self) {
        try SceneModelConfiguration(
            width: 8, heads: 2, historySlots: Int.max, historyLayers: 1, sceneLayers: 1, decoderLayers: 1)
    }
}

@Test func trainingCheckpointContinuesAdamAndPreservesFrozenPolicyIdentity() throws {
    try Device.withDefaultDevice(.cpu) {
        let configuration = try tinyConfiguration()
        let token = ModelToken(EntityRecord(kind: "unit", fields: ["name": .string("sample"), "hp": .number(5)]))
        let vocabulary = EntityVocabulary(tokens: [token])
        let model = try configuration.makePolicy(vocabulary: vocabulary, seed: 21)
        let optimizerConfiguration = GRPOOptimizerConfiguration.adam(
            learningRate: 0.007, betas: (0.8, 0.92), epsilon: 0.002, biasCorrection: true)
        let optimizer = try optimizerConfiguration.makeOptimizer(for: model)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }

        let start = directory.appendingPathComponent("round-0")
        let startID = try TrainingCheckpoint.save(
            in: start, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
            completedRounds: 0, experimentID: "experiment")
        let frozenStart = try TrainingCheckpoint.load(from: start)
        #expect(frozenStart.policyID == startID && frozenStart.optimizer.state().flattened().isEmpty)
        #expect(FileManager.default.fileExists(atPath: start.appendingPathComponent("adam.safetensors").path))
        #expect(try TrainingCheckpoint.loadOnlinePolicy(from: start).policyID == startID)
        let seededAgain = try configuration.makePolicy(vocabulary: vocabulary, seed: 21)
        #expect(equalParameters(seededAgain.parameters(), frozenStart.model.parameters()))

        optimizerStep(model, optimizer: optimizer, scale: 0.03)
        #expect(!equalParameters(frozenStart.model.parameters(), model.parameters()))
        let round = directory.appendingPathComponent("round-1")
        let roundID = try TrainingCheckpoint.save(
            in: round, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
            completedRounds: 1, experimentID: "experiment")
        #expect(roundID != startID)

        let resumed = try TrainingCheckpoint.load(from: round)
        #expect(resumed.completedRounds == 1 && resumed.experimentID == "experiment" && resumed.policyID == roundID)
        #expect(resumed.configuration == configuration && resumed.vocabulary == vocabulary)
        #expect(equalParameters(resumed.model.parameters(), model.parameters()))
        #expect(equalParameters(resumed.optimizer.state(), optimizer.state()))
        #expect(resumed.optimizer.configuration == optimizerConfiguration)

        let copiedRound = directory.appendingPathComponent("copy-round-1")
        #expect(try TrainingCheckpoint.save(
            in: copiedRound, configuration: resumed.configuration, vocabulary: resumed.vocabulary,
            model: resumed.model, optimizer: resumed.optimizer, completedRounds: 1,
            experimentID: "experiment") == roundID)

        optimizerStep(model, optimizer: optimizer, scale: -0.09)
        optimizerStep(resumed.model, optimizer: resumed.optimizer, scale: -0.09)
        #expect(equalParameters(resumed.model.parameters(), model.parameters()))
        #expect(equalParameters(resumed.optimizer.state(), optimizer.state()))
    }
}

@Test func trainingCheckpointRejectsOverwriteMismatchedVocabularyAndCorruption() throws {
    try Device.withDefaultDevice(.cpu) {
        let configuration = try tinyConfiguration()
        let first = ModelToken(EntityRecord(kind: "unit", fields: ["name": .string("sample-a")]))
        let second = ModelToken(EntityRecord(kind: "unit", fields: ["name": .string("sample-b")]))
        let vocabulary = EntityVocabulary(tokens: [first])
        let model = try configuration.makePolicy(vocabulary: vocabulary, seed: 7)
        let optimizer = try GRPOOptimizerConfiguration.adam(learningRate: 0.001).makeOptimizer(for: model)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let round = directory.appendingPathComponent("round-0")

        #expect(throws: TrainingCheckpointError.self) {
            try TrainingCheckpoint.save(
                in: round, configuration: configuration, vocabulary: EntityVocabulary(tokens: [second]),
                model: model, optimizer: optimizer, completedRounds: 0, experimentID: "experiment")
        }
        let originalID = try TrainingCheckpoint.save(
            in: round, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
            completedRounds: 0, experimentID: "experiment")
        optimizerStep(model, optimizer: optimizer, scale: 0.2)
        #expect(throws: TrainingCheckpointError.alreadyExists(round.path(percentEncoded: false))) {
            try TrainingCheckpoint.save(
                in: round, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
                completedRounds: 1, experimentID: "experiment")
        }
        #expect(try TrainingCheckpoint.load(from: round).policyID == originalID)

        let incomplete = directory.appendingPathComponent("incomplete")
        try FileManager.default.createDirectory(at: incomplete, withIntermediateDirectories: false)
        #expect(throws: (any Error).self) { try TrainingCheckpoint.load(from: incomplete) }

        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
            url: round.appendingPathComponent("model.safetensors"))
        #expect(throws: TrainingCheckpointError.invalid("model parameters do not match their identity")) {
            try TrainingCheckpoint.loadOnlinePolicy(from: round)
        }
    }
}

@Test func muonOptimizerConfigurationValidatesAndPreservesHyperparameters() throws {
    let configuration = try JSONDecoder().decode(GRPOOptimizerConfiguration.self, from: Data("""
        {"kind":"muon","learningRate":0.004,"adamWLearningRate":0.002,"weightDecay":0.03}
        """.utf8))
    #expect(configuration == .muon(learningRate: 0.004, adamWLearningRate: 0.002, weightDecay: 0.03))
    let custom = GRPOOptimizerConfiguration.muon(
        learningRate: 0.005, adamWLearningRate: 0.003, weightDecay: 0.02,
        muonWeightDecay: 0.06, momentum: 0.9, nesterov: false, nsSteps: 3, adamWBetas: (0.8, 0.95),
        adamWEpsilon: 1e-6, adamWBiasCorrection: true)
    let encoded = try JSONEncoder().encode(custom)
    #expect(try JSONDecoder().decode(GRPOOptimizerConfiguration.self, from: encoded) == custom)
    #expect(throws: GRPOOptimizerConfigurationError.self) {
        try GRPOOptimizerConfiguration.muon(
            learningRate: 0.004, adamWLearningRate: 0.002, momentum: 1).validate()
    }
    #expect(throws: GRPOOptimizerConfigurationError.self) {
        try JSONDecoder().decode(GRPOOptimizerConfiguration.self, from: Data("""
            {"kind":"adam","learningRate":0.002,"momentum":0.8}
            """.utf8))
    }
}

@Test func trainingCheckpointContinuesMuonAndAdamWWithTheSamePolicyIdentity() throws {
    try Device.withDefaultDevice(.cpu) {
        let (configuration, vocabulary, model, optimizer) = try muonFixture()
        #expect(optimizer.muonParameterNames.contains("backbone.layers.blocks.0.selfAttention.query_proj.weight"))
        #expect(optimizer.muonParameterNames.contains("history.temporal.blocks.0.feedForwardIn.weight"))
        #expect(optimizer.muonParameterNames.contains("history.poolIn.weight"))
        #expect(optimizer.muonParameterNames.contains(
            "actionDecoder.layers.blocks.0.memoryAttention.attention.query_proj.weight"))
        for name in [
            "backbone.segment_embeddings", "backbone.action_queries", "backbone.relation_weights",
            "encoder.mechanismTags.weight", "history.poolIn.bias", "history.pooling_queries",
            "history.readout.weight", "rootEnergy.weight", "suffixQuery.weight",
            "backbone.layers.blocks.0.selfNorm.weight",
        ] {
            #expect(!optimizer.muonParameterNames.contains(name))
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let adam = try GRPOOptimizerConfiguration.adam(learningRate: 0.009).makeOptimizer(for: model)
        let adamID = try TrainingCheckpoint.save(
            in: directory.appendingPathComponent("adam"), configuration: configuration, vocabulary: vocabulary,
            model: model, optimizer: adam, completedRounds: 0, experimentID: "adam")
        let start = directory.appendingPathComponent("muon-start")
        let muonID = try TrainingCheckpoint.save(
            in: start, configuration: configuration, vocabulary: vocabulary,
            model: model, optimizer: optimizer, completedRounds: 0, experimentID: "muon")
        #expect(muonID == adamID)
        let initial = try TrainingCheckpoint.load(from: start)
        #expect(initial.optimizer.state().flattened().isEmpty)
        #expect(initial.optimizer.configuration == optimizer.configuration)
        #expect(initial.optimizer.muonParameterNames == optimizer.muonParameterNames)
        #expect(try TrainingCheckpoint.loadOnlinePolicy(from: start).policyID == muonID)

        optimizerStep(model, optimizer: optimizer, scale: 0.03)
        let updatedState = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
        #expect(Set(updatedState.keys.filter { $0.hasPrefix("states.0.") }) ==
                Set(optimizer.muonParameterNames.map { "states.0." + $0 }))
        #expect(updatedState["states.1.rootEnergy.weight.m"]?.dtype == .float32)
        #expect(updatedState["states.1.rootEnergy.weight.v"]?.dtype == .float32)
        #expect(updatedState["states.1.rootEnergy.weight.step"]?.item(Int.self) == 1)
        let round = directory.appendingPathComponent("muon-round")
        _ = try TrainingCheckpoint.save(
            in: round, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
            completedRounds: 1, experimentID: "muon")
        let resumed = try TrainingCheckpoint.load(from: round)
        #expect(resumed.optimizer.configuration == optimizer.configuration)
        #expect(equalParameters(resumed.optimizer.state(), optimizer.state()))
        optimizerStep(model, optimizer: optimizer, scale: -0.08)
        optimizerStep(resumed.model, optimizer: resumed.optimizer, scale: -0.08)
        #expect(equalParameters(resumed.model.parameters(), model.parameters()))
        #expect(equalParameters(resumed.optimizer.state(), optimizer.state()))
    }
}

@Test func trainingCheckpointRejectsCorruptedMuonDataAndGroups() throws {
    try Device.withDefaultDevice(.cpu) {
        let (configuration, vocabulary, model, optimizer) = try muonFixture()
        optimizerStep(model, optimizer: optimizer, scale: 0.06)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let policyID = try TrainingCheckpoint.save(
            in: directory, configuration: configuration, vocabulary: vocabulary, model: model, optimizer: optimizer,
            completedRounds: 1, experimentID: "muon")
        let stateFile = directory.appendingPathComponent("optimizer.safetensors")
        let buffers = try MLX.loadArrays(url: stateFile)
        let name = "backbone.layers.blocks.0.selfAttention.query_proj.weight"
        let key = "states.0." + name
        let momentum = try #require(buffers[key])
        var changed = buffers
        changed[key] = momentum + 1
        try MLX.save(arrays: changed, url: stateFile)
        #expect(throws: TrainingCheckpointError.invalid("optimizer buffers do not match their identity")) {
            try TrainingCheckpoint.load(from: directory)
        }
        #expect(try TrainingCheckpoint.loadOnlinePolicy(from: directory).policyID == policyID)

        changed[key] = MLXArray.zeros([1])
        try MLX.save(arrays: changed, url: stateFile)
        #expect(throws: TrainingCheckpointError.invalid("mismatched Muon momentum buffer for \(name)")) {
            try TrainingCheckpoint.load(from: directory)
        }

        changed = buffers
        let headMoment = try #require(buffers["states.1.rootEnergy.weight.m"])
        changed["states.0.rootEnergy.weight"] = headMoment
        try MLX.save(arrays: changed, url: stateFile)
        #expect(throws: TrainingCheckpointError.invalid("mismatched Muon momentum buffer for rootEnergy.weight")) {
            try TrainingCheckpoint.load(from: directory)
        }

        changed = buffers
        changed.removeValue(forKey: "states.1.rootEnergy.weight.v")
        try MLX.save(arrays: changed, url: stateFile)
        #expect(throws: TrainingCheckpointError.invalid("incomplete or mismatched Adam buffers for rootEnergy.weight")) {
            try TrainingCheckpoint.load(from: directory)
        }

        let manifestFile = directory.appendingPathComponent("checkpoint.json")
        var manifest = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: manifestFile)) as? [String: Any])
        var muon = try #require(manifest["muon"] as? [String: Any])
        var options = try #require(muon["configuration"] as? [String: Any])
        options["learningRate"] = 0.2
        muon["configuration"] = options
        manifest["muon"] = muon
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestFile)
        #expect(throws: TrainingCheckpointError.invalid("Muon manifest does not match its identity")) {
            try TrainingCheckpoint.load(from: directory)
        }
    }
}

@Test func muonRoutesOnlyTheGRUGateMatricesToMomentum() throws {
    try Device.withDefaultDevice(.cpu) {
        let configuration = try tinyConfiguration(historyArchitecture: .gru)
        let vocabulary = EntityVocabulary(tokens: [ModelToken(EntityRecord(kind: "unit", fields: [:]))])
        let model = try configuration.makePolicy(vocabulary: vocabulary, seed: 28)
        let optimizer = try GRPOOptimizerConfiguration.muon(
            learningRate: 0.007, adamWLearningRate: 0.004, weightDecay: 0.02).makeOptimizer(for: model)
        #expect(optimizer.configuration.adamWWeightDecay == 0.02)
        #expect(optimizer.configuration.muonWeightDecay == 0)
        let gateNames: Set<String> = ["history.gru.layers.0.Wx", "history.gru.layers.0.Wh"]
        #expect(Set(optimizer.muonParameterNames.filter { $0.hasPrefix("history.gru.") }) == gateNames)
        optimizerStep(model, optimizer: optimizer, scale: 0.04)
        let state = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
        for gateName in gateNames {
            let momentum = try #require(state["states.0." + gateName])
            #expect(momentum.dtype == .float32)
            #expect(max(abs(momentum - (1 - Float(0.95)) * 0.04)).item(Float.self) < 1e-7)
        }
        #expect(state["states.1.history.gru.layers.0.b.m"]?.dtype == .float32)
        #expect(state["states.1.history.gru.layers.0.bhn.m"]?.dtype == .float32)
    }
}

private func tinyConfiguration(historyArchitecture: HistoryArchitecture = .transformer) throws -> SceneModelConfiguration {
    try SceneModelConfiguration(
        width: 8, heads: 2, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1,
        historyArchitecture: historyArchitecture)
}

private func muonFixture() throws -> (SceneModelConfiguration, EntityVocabulary, ScenePolicy, GRPOOptimizer) {
    let configuration = try tinyConfiguration()
    let token = ModelToken(EntityRecord(kind: "unit", fields: ["name": .string("sample"), "hp": .number(5)]))
    let vocabulary = EntityVocabulary(tokens: [token])
    let model = try configuration.makePolicy(vocabulary: vocabulary, seed: 18)
    let optimizer = try GRPOOptimizerConfiguration.muon(
        learningRate: 0.007, adamWLearningRate: 0.004, weightDecay: 0.05,
        muonWeightDecay: 0.01, momentum: 0.86, nesterov: false, nsSteps: 4,
        adamWBiasCorrection: true).makeOptimizer(for: model)
    return (configuration, vocabulary, model, optimizer)
}

private func optimizerStep(_ model: ScenePolicy, optimizer: any Optimizer, scale: Float) {
    optimizer.update(model: model, gradients: model.parameters().mapValues { MLXArray.ones(like: $0) * scale })
    eval(model, optimizer)
}

private func equalParameters(_ lhs: ModuleParameters, _ rhs: ModuleParameters) -> Bool {
    let a = lhs.flattened()
    let b = Dictionary(uniqueKeysWithValues: rhs.flattened())
    return a.count == b.count && a.allSatisfy { name, parameter in
        guard let other = b[name], parameter.dtype == other.dtype else { return false }
        return arrayEqual(parameter, other).item(Bool.self)
    }
}
