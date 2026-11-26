import AutoSpireCore

public struct GrpoArchiveSlot: Sendable, Equatable {
    public let planID: String
    public let groupSlot: Int

    init(planID: String, groupSlot: Int) {
        self.planID = planID
        self.groupSlot = groupSlot
    }

    init(json: JSONValue) throws {
        guard json.hasWireFields("plan_id", "group_slot"),
              let planID = json["plan_id"]?.stringValue, isContentID(planID),
              let groupSlot = archiveCount(json["group_slot"]) else {
            throw LiveArchiveError.invalid("invalid GRPO archive slot")
        }
        self.init(planID: planID, groupSlot: groupSlot)
    }

    var json: JSONValue {
        .object(["plan_id": .string(planID), "group_slot": .number(Double(groupSlot))])
    }
}

/// Precommits a single effective start, publication, frozen policy and score for every slot.
public struct GrpoGroupPlan: Sendable {
    public struct Slot: Sendable {
        public let groupSlot: Int
        public let runID: String
        public let policySeed: UInt64

        func seed(for revision: Int) -> UInt64 {
            onlinePolicySeed(base: policySeed, lane: groupSlot, episode: 0, seed: "", revision: revision)
        }

        var json: JSONValue {
            .object([
                "group_slot": .number(Double(groupSlot)), "run_id": .string(runID),
                "policy_seed": .string(String(policySeed)),
            ])
        }
    }

    public let planID: String
    public let startID: String
    public let catalogID: String
    public let publicationID: String
    public let policyID: String
    public let scoreTarget: ArchiveScoreTarget
    public let slots: [Slot]
    public let json: JSONValue

    init(start: LiveArchiveIdentity, catalogID: String, scoreTarget: ArchiveScoreTarget, slots: [Slot]) throws {
        guard let policyID = start.policyID, start.startup == .freshProcess, slots.count >= 2,
              slots.enumerated().allSatisfy({ $0.offset == $0.element.groupSlot && !$0.element.runID.isEmpty }),
              Set(slots.map(\.runID)).count == slots.count,
              Set(slots.map(\.policySeed)).count == slots.count else {
            throw OnlineCollectionError.invalid("GRPO requires at least two preallocated distinct runs and policy streams")
        }
        let publicationID = try start.publicationID(catalogID: catalogID)
        var body: [String: JSONValue] = [
            "type": .string("grpo_group_plan"), "version": .number(1),
            "start": .object([
                "start_id": .string(start.startID), "game_build": .string(LiveArchiveIdentity.gameBuild),
                "engine": .string(start.engineSHA256), "game": .string(start.gameSHA256),
                "seed": .string(start.seed), "character": .string(start.character),
                "ascension": .number(Double(start.ascension)), "act_pool": .string(start.actPool),
                "locale": .string(start.locale), "progress_profile": start.progressProfile,
                "rng_mode": .string(start.rngMode), "rng_implementation": .string(start.rngImplementation),
            ]),
            "catalog_id": .string(catalogID), "publication_id": .string(publicationID),
            "crystal_cache_sha256": start.crystalCacheSHA256.map(JSONValue.string) ?? .null,
            "policy_id": .string(policyID), "score_target": .string(scoreTarget.rawValue),
            "slots": .array(slots.map(\.json)),
        ]
        let id = try contentID(kind: "grpo_group_plan", value: .object(body))
        body["plan_id"] = .string(id)
        startID = start.startID
        self.catalogID = catalogID
        self.publicationID = publicationID
        self.policyID = policyID
        self.scoreTarget = scoreTarget
        self.slots = slots
        planID = id
        json = .object(body)
    }

    func archiveSlot(_ slot: Slot) -> GrpoArchiveSlot {
        .init(planID: planID, groupSlot: slot.groupSlot)
    }

    func check(_ identity: LiveArchiveIdentity, publicationID: String, slot: Slot) throws {
        guard identity.runID == slot.runID, identity.grpoSlot == archiveSlot(slot),
              identity.startID == startID, publicationID == self.publicationID,
              identity.policyID == policyID else {
            throw LiveArchiveError.invalid("run does not match its precommitted GRPO slot, start, publication and policy")
        }
    }
}

public struct GrpoSlotReport: Sendable {
    public let slot: GrpoGroupPlan.Slot
    public let stop: String
    public let steps: Int?
    public let policyDecisions: Int?
    public let outcome: ArchiveOutcome?
    public let score: Double?
    public let failureCode: String?
    public let detail: String?

    var json: JSONValue {
        .object([
            "group_slot": .number(Double(slot.groupSlot)), "run_id": .string(slot.runID),
            "stop": .string(stop), "steps": steps.map { .number(Double($0)) } ?? .null,
            "policy_decisions": policyDecisions.map { .number(Double($0)) } ?? .null,
            "outcome": outcome?.json ?? .null, "score": score.map(JSONValue.number) ?? .null,
            "failure_code": failureCode.map(JSONValue.string) ?? .null,
            "detail": detail.map(JSONValue.string) ?? .null,
        ])
    }
}

/// Ordered and eligible only when all of the original slots have verified receipts and scores.
public struct GrpoGroup: Sendable {
    public let planID: String
    public let runs: [VerifiedLiveRun]
    public let scores: [Double]

    fileprivate init(planID: String, runs: [VerifiedLiveRun], scores: [Double]) {
        self.planID = planID
        self.runs = runs
        self.scores = scores
    }

    var json: JSONValue {
        .object([
            "type": .string("grpo_group"), "plan_id": .string(planID),
            "run_ids": .array(runs.map { .string($0.identity.runID) }),
            "scores": .array(scores.map(JSONValue.number)),
        ])
    }
}

public struct GRPOCollection: Sendable {
    public let plan: GrpoGroupPlan
    public let group: GrpoGroup?
    public let completeRuns: [VerifiedLiveRun]
    public let slots: [GrpoSlotReport]
    public let manifest: JSONValue
    /// Current collection's training-preparation errors, indexed by the original zero-based slot.
    public let preparationFailures: [Int: String]
    public var runs: [VerifiedLiveRun]? { group?.runs }
    public var scores: [Double]? { group?.scores }
}

struct GRPOSlotQualification: Sendable {
    let run: VerifiedLiveRun?
    let report: GrpoSlotReport
}

struct GRPOQualification {
    let group: GrpoGroup?
    let completeRuns: [VerifiedLiveRun]
    let slots: [GrpoSlotReport]
}

func verifyGRPOSlot(
    plan: GrpoGroupPlan, slot: GrpoGroupPlan.Slot, episode: CapturedEpisode
) throws -> GRPOSlotQualification {
    try Task.checkCancellation()
    let row = episode.row
    let stop = row["stop"]?.stringValue ?? "unknown"
    var run: VerifiedLiveRun?
    var score: Double?
    var failureCode: String?
    var detail: String?
    if row["run_id"] != .string(slot.runID) || row["grpo_slot"] != plan.archiveSlot(slot).json {
        failureCode = "slot_mismatch"
    } else if stop != "terminal" || row["failed"] == .bool(true) {
        failureCode = "collection_failure"
        detail = row["failure"]?.stringValue ?? stop
    } else {
        do {
            guard let verified = episode.memoryRun, verified.initial.catalogID == plan.catalogID else {
                throw LiveArchiveError.invalid("in-memory run lacks terminal evidence or disagrees with its catalog")
            }
            try plan.check(verified.identity, publicationID: verified.initial.publicationID, slot: slot)
            run = verified
            if !verified.policyDecisions.allSatisfy({ $0.behavior?.policyID == plan.policyID }) {
                failureCode = "missing_behavior_probability"
            } else {
                score = try verified.score(plan.scoreTarget)
                if score == nil { failureCode = "unknown_score" }
            }
        } catch {
            try Task.checkCancellation()
            failureCode = run == nil ? "invalid_receipt" : "invalid_score"
            detail = String(describing: error)
        }
    }
    return GRPOSlotQualification(run: run, report: .init(
        slot: slot, stop: stop, steps: run?.transitions.count ?? row["counts"]?["trusted_successors"]?.intValue,
        policyDecisions: run?.policyDecisions.count ?? row["counts"]?["substantive"]?.intValue,
        outcome: run?.outcome, score: score, failureCode: failureCode, detail: detail
    ))
}

func assembleGRPOGroup(plan: GrpoGroupPlan, qualifications: [GRPOSlotQualification]) -> GRPOQualification {
    let complete = qualifications.compactMap(\.run)
    let reports = qualifications.map(\.report)
    let scores = reports.compactMap(\.score)
    let group = scores.count == plan.slots.count
        ? GrpoGroup(planID: plan.planID, runs: complete, scores: scores)
        : nil
    return GRPOQualification(group: group, completeRuns: complete, slots: reports)
}
