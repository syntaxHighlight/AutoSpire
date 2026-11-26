import AutoSpireBridge
import AutoSpireCore
import AutoSpireModel
import Foundation
import MLXOptimizers

@main
struct Train {
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            if arguments.first == "train" {
                try await GRPOExperiment.run(arguments: Array(arguments.dropFirst()))
                return
            }
            if arguments.first == "profile-grpo" {
                try GRPOBenchmark.run(arguments: Array(arguments.dropFirst()))
                return
            }
            guard arguments.count >= 4, arguments[0] == "train-step" else {
                FileHandle.standardError.write(Data(
                    """
                    Usage: autospire-model train <model-config.json> <training-config.json> <experiment-directory>
                           autospire-model train-step <group-directory> <trusted-manifest-sha256> <run-id> ...
                           autospire-model profile-grpo [options] <checkpoint> <group-directory> <trusted-manifest-sha256> <run-id> ...

                    """.utf8))
                exit(2)
            }
            let (archives, reader) = try load(
                directory: URL(fileURLWithPath: arguments[1], isDirectory: true),
                manifestDigest: arguments[2], runIDs: Array(arguments.dropFirst(3)))
            let episodes = try archives.map { try PolicyTrainingStep.episode(from: $0) }
            let policy = try ScenePolicy(
                vocabulary: EntityVocabulary(archiveReader: reader),
                width: 32, heads: 4, historySlots: 4, historyLayers: 1, sceneLayers: 2, decoderLayers: 1)
            let loss = try policy.train(
                episodes: episodes, optimizer: Adam(learningRate: 1e-3), differenceWeight: 0.5)
            let packedScores = try policy.recordedLogProbabilities(episodes: episodes)
            let live = OnlineScenePolicy(model: policy)
            var maximumError: Float = 0
            for (archive, scores) in zip(archives, packedScores) {
                let error = try await verifyReplay(archive, scores: scores, live: live)
                maximumError = max(maximumError, error)
                await live.finish(archive.identity.runID)
            }
            guard maximumError < 1e-4 else {
                throw InputError.invalid("Packed training and incremental scoring disagree by \(maximumError)")
            }
            print(try canonicalJSON(.object([
                "run_ids": .array(archives.map { .string($0.identity.runID) }),
                "steps": .number(Double(episodes.reduce(0) { $0 + $1.count })),
                "loss": .number(Double(loss)),
                "max_replay_log_probability_error": .number(Double(maximumError)),
            ])))
        } catch {
            FileHandle.standardError.write(Data("autospire-model: \(error)\n".utf8))
            exit(1)
        }
    }

    private static func verifyReplay(
        _ archive: VerifiedLiveRun, scores: [Float], live: OnlineScenePolicy
    ) async throws -> Float {
        guard scores.count == archive.policyDecisions.count else {
            throw InputError.invalid("Settled training and causal replay have different decision counts")
        }
        var maximumError: Float = 0
        for (recorded, score) in zip(archive.policyDecisions, scores) {
            let replayed = try await live.logProbability(of: recorded.action, in: recorded.input)
            guard score.isFinite, replayed.isFinite else {
                throw InputError.invalid("Nonfinite replayed complete-action probability")
            }
            maximumError = max(maximumError, abs(score - replayed))
        }
        if let last = archive.policyDecisions.last {
            let sampled = try await live.choose(OnlinePolicyRequest(input: last.input, randomSeed: 0))
            let score = try await live.logProbability(of: sampled.action, in: last.input)
            guard score.isFinite, abs(Double(score) - sampled.logProbability) < 1e-4 else {
                throw InputError.invalid("Online sampling and complete-action scoring disagree")
            }
        }
        return maximumError
    }

    static func load(
        directory: URL, manifestDigest: String, runIDs: [String]
    ) throws -> (runs: [VerifiedLiveRun], reader: LiveArchiveReader) {
        let decoder = JSONDecoder()
        let manifestBytes = try Data(contentsOf: directory.appending(path: "summary.json"))
        guard isContentID(manifestDigest), sha256Hex(manifestBytes) == manifestDigest else {
            throw InputError.invalid("Manifest bytes disagree with the independently recorded digest")
        }
        let manifest = try decoder.decode(JSONValue.self, from: manifestBytes)
        guard manifest["type"]?.stringValue == "online_group_summary",
              let lanes = manifest["lanes"]?.arrayValue else {
            throw InputError.invalid("Expected an online group manifest")
        }
        guard manifest["trajectory_memory"] == nil else {
            throw InputError.invalid("Replay requires an exported diagnostic capture")
        }
        guard Set(runIDs).count == runIDs.count else {
            throw InputError.invalid("Run IDs must be distinct")
        }
        let rows = lanes.flatMap { $0["episodes"]?.arrayValue ?? [$0] }
        let selected = try runIDs.map { runID in
            let matches = rows.filter { $0["run_id"]?.stringValue == runID }
            guard matches.count == 1,
                  let fileName = matches[0]["file"]?.stringValue,
                  !fileName.contains("/"), fileName.hasSuffix(".jsonl") else {
                throw InputError.invalid("Run ID must identify exactly one archived episode file: \(runID)")
            }
            return (fileName, try ArchiveSource(trustedEpisode: matches[0]))
        }
        let catalog = try decoder.decode(JSONValue.self, from: Data(contentsOf: directory.appending(path: "catalog.json")))
        var assets: [String: SharedAsset] = [:]
        let assetBytes = try Data(contentsOf: directory.appending(path: "assets.jsonl"), options: .mappedIfSafe)
        for line in assetBytes.split(separator: 0x0A) {
            let asset = try decoder.decode(SharedAsset.self, from: Data(line))
            guard assets.updateValue(asset, forKey: asset.id) == nil else {
                throw InputError.invalid("Archive declares the same shared asset more than once")
            }
        }
        let reader = try LiveArchiveReader(catalog: catalog, readAsset: { [assets] in assets[$0] })
        let runs = try selected.map { fileName, source in
            try reader.read(file: directory.appending(path: fileName), source: source)
        }
        return (runs, reader)
    }

    enum InputError: Error {
        case invalid(String)
    }
}
