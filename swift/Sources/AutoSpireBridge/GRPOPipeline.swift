import AutoSpireCore
import Foundation

struct GRPOPipelineResult {
    let episodes: [JSONValue]
    let qualification: GRPOQualification
    let preparationFailures: [Int: String]
    let telemetry: JSONValue
}

struct CapturedEpisode: Sendable {
    let row: JSONValue
    let memoryRun: VerifiedLiveRun?

    init(row: JSONValue, memoryRun: VerifiedLiveRun? = nil) {
        self.row = row
        self.memoryRun = memoryRun
    }
}

actor GRPOPolicyCleanup {
    private let batcher: PolicyBatcher
    private var tasks: [Task<Void, Never>] = []

    init(batcher: PolicyBatcher) { self.batcher = batcher }

    func schedule(runID: String) {
        // Device work already in flight must drain even if the group is cancelled.
        tasks.append(Task { [batcher] in await batcher.finish(runID: runID) })
    }

    /// The group calls this after its capture tasks have exited and stopped scheduling cleanup.
    func drain() async {
        for task in tasks { await task.value }
        tasks.removeAll()
    }
}

private struct CapturedSlot: Sendable {
    let slot: GrpoGroupPlan.Slot
    let episode: CapturedEpisode
    let finished: ContinuousClock.Instant

    var workloadBytes: Int {
        let row = episode.row
        guard row["stop"] == .string("terminal"), row["failed"] != .bool(true) else { return 0 }
        return row["memory_trajectory_bytes"]?.intValue ?? 0
    }
}

private struct QualifiedSlot: Sendable {
    let qualification: GRPOSlotQualification
    let bytes: Int
    let started: ContinuousClock.Instant
    let verified: ContinuousClock.Instant
    let prepared: ContinuousClock.Instant?
    let preparationFailure: String?
    var finished: ContinuousClock.Instant { prepared ?? verified }

    func telemetry(captured: CapturedSlot, origin: ContinuousClock.Instant) -> JSONValue {
        var fields: [String: JSONValue] = [
            "group_slot": .number(Double(captured.slot.groupSlot)),
            "capture_finished_ms": .number(milliseconds(origin.duration(to: captured.finished))),
            "verification_started_ms": .number(milliseconds(origin.duration(to: started))),
            "verification_wall_ms": .number(milliseconds(started.duration(to: verified))),
            "preparation_wall_ms": prepared.map { .number(milliseconds(verified.duration(to: $0))) } ?? .null,
            "preparation_failure": preparationFailure.map(JSONValue.string) ?? .null,
        ]
        fields["memory_trajectory_bytes"] = captured.episode.row["memory_trajectory_bytes"]
        return .object(fields)
    }
}

private enum SlotEvent: Sendable {
    case captured(CapturedSlot)
    case qualified(QualifiedSlot)
}

/// Captures and CPU qualification advance with separate worker limits. The preparation budget
/// limits active work and admits a long run on its own.
func collectGRPOSlots(
    plan: GrpoGroupPlan, captureConcurrency: Int, preparationConcurrency: Int, preparationByteBudget: Int,
    capture: @escaping @Sendable (GrpoGroupPlan.Slot) async -> CapturedEpisode,
    verify: @escaping @Sendable (GrpoGroupPlan.Slot, CapturedEpisode) async throws -> GRPOSlotQualification,
    onVerifiedRun: (@Sendable (Int, VerifiedLiveRun) async throws -> Void)?
) async throws -> GRPOPipelineResult {
    let origin = ContinuousClock.now
    let captureLimit = min(captureConcurrency, plan.slots.count)
    let preparationLimit = max(1, min(preparationConcurrency, plan.slots.count))
    let pipelined = preparationConcurrency > 0
    return try await withThrowingTaskGroup(of: SlotEvent.self) { tasks in
        var nextCapture = 0
        var capturing = 0
        var preparing = 0
        var activeBytes = 0
        var pending: [CapturedSlot] = []
        var completed = 0
        var captures = Array<CapturedSlot?>(repeating: nil, count: plan.slots.count)
        var qualifications = Array<QualifiedSlot?>(repeating: nil, count: plan.slots.count)
        var peakPreparing = 0
        var peakBytes = 0
        var peakPending = 0
        while completed < plan.slots.count {
            try Task.checkCancellation()
            if pipelined || nextCapture == plan.slots.count && capturing == 0 {
                while preparing < preparationLimit, let first = pending.first {
                    let bytes = first.workloadBytes
                    guard preparing == 0 || bytes <= preparationByteBudget - activeBytes else { break }
                    pending.removeFirst()
                    preparing += 1
                    activeBytes += bytes
                    peakPreparing = max(peakPreparing, preparing)
                    peakBytes = max(peakBytes, activeBytes)
                    tasks.addTask {
                        try Task.checkCancellation()
                        let started = ContinuousClock.now
                        let qualification = try await verify(first.slot, first.episode)
                        let verified = ContinuousClock.now
                        var prepared: ContinuousClock.Instant?
                        var preparationFailure: String?
                        if let run = qualification.run, let onVerifiedRun {
                            try Task.checkCancellation()
                            do {
                                try await onVerifiedRun(first.slot.groupSlot, run)
                            } catch {
                                try Task.checkCancellation()
                                preparationFailure = (error as? any LocalizedError)?.errorDescription
                                    ?? String(describing: error)
                            }
                            prepared = .now
                        }
                        return .qualified(.init(qualification: qualification, bytes: bytes, started: started,
                            verified: verified, prepared: prepared, preparationFailure: preparationFailure))
                    }
                }
            }
            // Reserve one receipt slot for each admitted capture. Even when verification is blocked,
            // active engine jobs can publish their receipts and return their workers.
            while capturing < captureLimit, nextCapture < plan.slots.count,
                  !pipelined || capturing + preparing + pending.count < captureLimit + preparationLimit {
                let slot = plan.slots[nextCapture]
                nextCapture += 1
                capturing += 1
                tasks.addTask {
                    try Task.checkCancellation()
                    let episode = await capture(slot)
                    return .captured(.init(slot: slot, episode: episode, finished: .now))
                }
            }
            guard let event = try await tasks.next() else {
                throw OnlineCollectionError.invalid("GRPO pipeline did not complete every planned slot")
            }
            switch event {
            case let .captured(receipt):
                capturing -= 1
                captures[receipt.slot.groupSlot] = receipt
                pending.append(receipt)
                peakPending = max(peakPending, pending.count)
                if !pipelined && nextCapture == plan.slots.count && capturing == 0 {
                    pending.sort { $0.slot.groupSlot < $1.slot.groupSlot }
                }
            case let .qualified(result):
                preparing -= 1
                activeBytes -= result.bytes
                completed += 1
                qualifications[result.qualification.report.slot.groupSlot] = result
            }
        }
        try Task.checkCancellation()
        let captured = captures.compactMap { $0 }
        let qualified = qualifications.compactMap { $0 }
        let captureEnd = captured.map(\.finished).max() ?? origin
        let qualificationEnd = max(captureEnd, qualified.map(\.finished).max() ?? origin)
        let slots = zip(captured, qualified)
        let failures = Dictionary(uniqueKeysWithValues: slots.compactMap { receipt, result in
            result.preparationFailure.map { (receipt.slot.groupSlot, $0) }
        })
        return GRPOPipelineResult(
            episodes: captured.map(\.episode.row),
            qualification: assembleGRPOGroup(plan: plan, qualifications: qualified.map(\.qualification)),
            preparationFailures: failures,
            telemetry: .object([
                "capture_wall_ms": .number(milliseconds(origin.duration(to: captureEnd))),
                "tail_wall_ms": .number(milliseconds(captureEnd.duration(to: qualificationEnd))),
                "verification_service_ms": .number(qualified.reduce(0) {
                    $0 + milliseconds($1.started.duration(to: $1.verified))
                }),
                "preparation_service_ms": .number(qualified.reduce(0) { total, result in
                    total + (result.prepared.map { milliseconds(result.verified.duration(to: $0)) } ?? 0)
                }),
                "queue_wait_ms": .number(slots.reduce(0) { $0 + milliseconds($1.0.finished.duration(to: $1.1.started)) }),
                "peak_preparation_workers": .number(Double(peakPreparing)),
                "peak_preparation_bytes": .number(Double(peakBytes)),
                "peak_pending_verifications": .number(Double(peakPending)),
                "preparation_concurrency": .number(Double(preparationConcurrency)),
                "preparation_byte_budget": .number(Double(preparationByteBudget)),
                "verification_jobs": .number(Double(qualified.count)),
                "preparation_jobs": .number(Double(qualified.filter { $0.prepared != nil }.count)),
                "slots": .array(slots.map { $0.1.telemetry(captured: $0.0, origin: origin) }),
            ])
        )
    }
}
