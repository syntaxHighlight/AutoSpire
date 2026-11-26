import AutoSpireCore
import Foundation

public enum LiveArchiveError: Error, Equatable, CustomStringConvertible {
    case invalid(String)

    public var description: String {
        switch self {
        case .invalid(let reason): "Invalid CLI live run: \(reason)"
        }
    }
}

public enum ArchiveStartup: String, Sendable, Equatable {
    case freshProcess = "new_process_os_cache_uncontrolled"
    case reusedProcess = "reused_process"

    var sourceProfile: ArchiveProcessProfile {
        self == .freshProcess ? .freshProcess : .verifiedProfileReset
    }
}

public enum ArchiveProcessProfile: String, Sendable, Equatable {
    case freshProcess = "fresh_process"
    case verifiedProfileReset = "verified_profile_reset"
}

public struct LiveArchiveIdentity: Sendable, Equatable {
    public static let gameBuild = "24724944"
    public static let originalGameSHA256 = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
    public static let catalogFilename = "catalog.json"
    public static let assetsFilename = "assets.jsonl"
    public static let scoreTarget = "victory-binary-v1"
    public static let historySchema = "policy-decisions-v2"
    public static let exactRNGMode = "exact"
    public static let nativeRNGImplementation = "native_v1"

    public let runID: String
    public let engineSHA256: String
    public let gameSHA256: String
    public let seed: String
    public let character: String
    public let ascension: Int
    public let actPool: String
    public let rngMode: String
    public let rngImplementation: String
    public let locale: String
    public let progressProfile: JSONValue
    public let startup: ArchiveStartup
    public let crystalCacheSHA256: String?
    public let policyID: String?
    public let startID: String
    public let grpoSlot: GrpoArchiveSlot?

    public init(
        runID: String,
        engineSHA256: String,
        gameSHA256: String,
        seed: String,
        character: String,
        ascension: Int,
        actPool: String,
        locale: String,
        progressProfile: JSONValue,
        startup: ArchiveStartup = .freshProcess,
        crystalCacheSHA256: String? = nil,
        policyID: String? = nil,
        grpoSlot: GrpoArchiveSlot? = nil,
        rngMode: String = LiveArchiveIdentity.exactRNGMode,
        rngImplementation: String = LiveArchiveIdentity.nativeRNGImplementation
    ) throws {
        guard !runID.isEmpty, isContentID(engineSHA256), isContentID(gameSHA256),
              !seed.isEmpty, !character.isEmpty, !locale.isEmpty, (0...10).contains(ascension),
              ["legacy_default", "standard_unlocked", "native_profile"].contains(actPool),
              !rngMode.isEmpty, !rngImplementation.isEmpty,
              crystalCacheSHA256.map(isContentID) ?? true, policyID.map({ !$0.isEmpty }) ?? true else {
            throw LiveArchiveError.invalid("invalid effective start or publication identity")
        }
        switch progressProfile["source"]?.stringValue {
        case "isolated_default" where progressProfile.hasWireFields("source"),
             "native_progress_copy" where progressProfile.hasWireFields("source", "sha256")
                 && progressProfile["sha256"]?.stringValue.map(isContentID) == true:
            break
        default:
            throw LiveArchiveError.invalid("invalid starting progress profile")
        }
        self.runID = runID
        self.engineSHA256 = engineSHA256
        self.gameSHA256 = gameSHA256
        self.seed = seed
        self.character = character
        self.ascension = ascension
        self.actPool = actPool
        self.rngMode = rngMode
        self.rngImplementation = rngImplementation
        self.locale = locale
        self.progressProfile = progressProfile
        self.startup = startup
        self.crystalCacheSHA256 = crystalCacheSHA256
        self.policyID = policyID
        self.grpoSlot = grpoSlot
        startID = try contentID(kind: "cli_start", value: .object([
            "game": .string(gameSHA256), "engine": .string(engineSHA256), "seed": .string(seed),
            "character": .string(character), "ascension": .number(Double(ascension)), "act_pool": .string(actPool),
            "locale": .string(locale), "progress_profile": progressProfile,
            "rng_mode": .string(rngMode), "rng_implementation": .string(rngImplementation),
        ]))
    }

    public init(json: JSONValue) throws {
        guard json["type"] == .string("identity"),
              let runID = json["run_id"]?.stringValue,
              let engine = json["engine"]?.stringValue, let game = json["game"]?.stringValue,
              let seed = json["seed"]?.stringValue, let character = json["character"]?.stringValue,
              let ascension = json["ascension"]?.intValue, let actPool = json["act_pool"]?.stringValue,
              let rngMode = json["rng_mode"]?.stringValue, let rngImplementation = json["rng_implementation"]?.stringValue,
              let locale = json["locale"]?.stringValue, let profile = json["progress_profile"],
              let rawStartup = json["startup"]?.stringValue, let startup = ArchiveStartup(rawValue: rawStartup),
              let crystalCache = json["crystal_cache_sha256"], crystalCache == .null || crystalCache.stringValue != nil,
              let model = json["model"],
              model == .null || model["history_schema"] == .string(Self.historySchema)
                  && model["policy_id"]?.stringValue != nil,
              json["observation_wire"] == .string(Publication.schema),
              json["model_observation"] == .string(ModelObservationProjection.schema),
              json["catalog_file"] == .string(Self.catalogFilename), json["assets_file"] == .string(Self.assetsFilename)
        else { throw LiveArchiveError.invalid("invalid identity row") }
        try self.init(runID: runID, engineSHA256: engine, gameSHA256: game, seed: seed, character: character,
            ascension: ascension, actPool: actPool, locale: locale, progressProfile: profile, startup: startup,
            crystalCacheSHA256: crystalCache.stringValue, policyID: model["policy_id"]?.stringValue,
            grpoSlot: json["grpo_slot"].map(GrpoArchiveSlot.init(json:)), rngMode: rngMode,
            rngImplementation: rngImplementation)
        guard json["start_id"] == .string(startID) else {
            throw LiveArchiveError.invalid("effective start identity disagrees with the stored start")
        }
    }

    public func publicationID(catalogID: String) throws -> String {
        guard isContentID(catalogID) else { throw LiveArchiveError.invalid("invalid catalog identity") }
        let fields = JSONValue.array([
            .string(engineSHA256), .string(gameSHA256), .string(Publication.schema), .string(locale),
            .string(actPool), .string(catalogID), crystalCacheSHA256.map(JSONValue.string) ?? .null,
        ])
        return sha256Hex(Data(try canonicalJSON(fields).utf8))
    }

    var startReceipt: JSONValue {
        .object([
            "seed": .string(seed), "character": .string(character),
            "ascension": .number(Double(ascension)), "act_pool": .string(actPool),
            "rng_mode": .string(rngMode), "rng_implementation": .string(rngImplementation),
        ])
    }

    public var json: JSONValue {
        var row: [String: JSONValue] = [
            "type": .string("identity"), "run_id": .string(runID), "engine": .string(engineSHA256),
            "game": .string(gameSHA256), "seed": .string(seed), "character": .string(character),
            "ascension": .number(Double(ascension)), "act_pool": .string(actPool), "locale": .string(locale),
            "rng_mode": .string(rngMode), "rng_implementation": .string(rngImplementation),
            "progress_profile": progressProfile, "startup": .string(startup.rawValue),
            "crystal_cache_sha256": crystalCacheSHA256.map(JSONValue.string) ?? .null,
            "observation_wire": .string(Publication.schema), "start_id": .string(startID),
            "model_observation": .string(ModelObservationProjection.schema),
            "catalog_file": .string(Self.catalogFilename), "assets_file": .string(Self.assetsFilename),
            "model": policyID.map {
                .object(["policy_id": .string($0), "history_schema": .string(Self.historySchema)])
            } ?? .null,
        ]
        row["grpo_slot"] = grpoSlot?.json
        return .object(row)
    }
}

/// Origin claims from an already verified independent source, never from the run being read.
public struct ArchiveSource: Sendable, Equatable {
    public let gameBuild: String
    public let gameSHA256: String
    public let engineSHA256: String
    public let runID: String
    public let startID: String
    public let catalogID: String
    public let publicationID: String
    public let initialProcessProfile: ArchiveProcessProfile
    public let prefixSHA256: String
    public let terminalQualification: JSONValue?

    public init(
        gameBuild: String,
        gameSHA256: String,
        engineSHA256: String,
        runID: String,
        startID: String,
        catalogID: String,
        publicationID: String,
        initialProcessProfile: ArchiveProcessProfile,
        prefixSHA256: String,
        terminalQualification: JSONValue? = nil
    ) throws {
        guard gameBuild == LiveArchiveIdentity.gameBuild, gameSHA256 == LiveArchiveIdentity.originalGameSHA256,
              !runID.isEmpty, [engineSHA256, startID, catalogID, publicationID, prefixSHA256].allSatisfy(isContentID)
        else { throw LiveArchiveError.invalid("expected independently attested native build, run and start provenance") }
        self.gameBuild = gameBuild
        self.gameSHA256 = gameSHA256
        self.engineSHA256 = engineSHA256
        self.runID = runID
        self.startID = startID
        self.catalogID = catalogID
        self.publicationID = publicationID
        self.initialProcessProfile = initialProcessProfile
        self.prefixSHA256 = prefixSHA256
        self.terminalQualification = terminalQualification
    }

    public init(json: JSONValue) throws {
        guard json["kind"] == .string("attested_native_cli"),
              let gameBuild = json["game_build"]?.stringValue,
              let game = json["game"]?.stringValue, let engine = json["engine"]?.stringValue,
              let run = json["run_id"]?.stringValue, let start = json["start_id"]?.stringValue,
              let catalog = json["catalog_id"]?.stringValue, let publication = json["publication_id"]?.stringValue,
              let profileName = json["initial_process_profile"]?.stringValue,
              let profile = ArchiveProcessProfile(rawValue: profileName),
              let prefix = json["archive_prefix_sha256"]?.stringValue else {
            throw LiveArchiveError.invalid("expected independently attested native build, run and start provenance")
        }
        try self.init(gameBuild: gameBuild, gameSHA256: game, engineSHA256: engine, runID: run,
            startID: start, catalogID: catalog, publicationID: publication, initialProcessProfile: profile,
            prefixSHA256: prefix, terminalQualification: json["terminal_qualification"])
    }

    /// Extract source claims from an episode in an independently trusted collection manifest.
    public init(trustedEpisode episode: JSONValue) throws {
        let reused = episode["reuse_started"] == .bool(true)
        guard let qualification = episode["terminal_qualification"],
              qualification["version"] == .number(1),
              qualification["target"] == .string(LiveArchiveIdentity.scoreTarget),
              qualification["producer"] == .string("local_fork_release_v1"),
              episode["run_id"] == qualification["run_id"], episode["start_id"] == qualification["start_id"],
              episode["engine"] == qualification["engine_sha256"], episode["game"] == qualification["game_sha256"],
              (episode["cold_process_ready"] == .bool(true)) != reused,
              !reused || qualification["run_progress_scope"] == .string("per_run_v1"),
              let gameBuild = qualification["game_build"]?.stringValue,
              let game = qualification["game_sha256"]?.stringValue,
              let engine = qualification["engine_sha256"]?.stringValue,
              let run = qualification["run_id"]?.stringValue,
              let start = qualification["start_id"]?.stringValue,
              let catalog = qualification["catalog_id"]?.stringValue,
              let publication = qualification["publication_id"]?.stringValue,
              let prefix = qualification["archive_prefix_sha256"]?.stringValue else {
            throw LiveArchiveError.invalid("trusted episode lacks its native startup qualification")
        }
        try self.init(gameBuild: gameBuild, gameSHA256: game, engineSHA256: engine, runID: run,
            startID: start, catalogID: catalog, publicationID: publication,
            initialProcessProfile: reused ? .verifiedProfileReset : .freshProcess,
            prefixSHA256: prefix, terminalQualification: qualification)
    }
}

public struct ArchiveBehavior: Sendable, Equatable {
    public let policyID: String
    public let logProbability: Double

    public init(policyID: String, logProbability: Double) throws {
        guard !policyID.isEmpty, logProbability.isFinite, logProbability <= 0 else {
            throw LiveArchiveError.invalid("invalid recorded behavior probability")
        }
        self.policyID = policyID
        self.logProbability = logProbability
    }

    init(json: JSONValue) throws {
        guard let policy = json["policy_id"]?.stringValue, let probability = json["log_probability"]?.numberValue else {
            throw LiveArchiveError.invalid("invalid recorded behavior probability")
        }
        try self.init(policyID: policy, logProbability: probability)
    }

    public var json: JSONValue {
        .object(["policy_id": .string(policyID), "log_probability": .number(logProbability)])
    }
}
