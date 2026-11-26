import AutoSpireCore

/// A group-boundary search. The pool stays resident at its configured maximum.
struct RolloutConcurrencyTuner {
    struct Decision {
        let previous: Int
        let next: Int
        let reason: String
    }

    private let candidates: [Int]
    private let peakMLXBytes: Int
    private let queueBudget: Double
    private var index = 0
    private var highestCandidate: Int
    private var rates: [Double] = []
    private var referenceRate: Double?

    init(maximumConcurrency: Int, options: GRPOConfiguration.AdaptiveRollout) {
        let standard = [2, 4, 8].filter { $0 < maximumConcurrency }
        candidates = standard + [maximumConcurrency]
        highestCandidate = candidates.count - 1
        peakMLXBytes = options.peakMLXBudgetMiB * (1 << 20)
        queueBudget = options.queueWaitBudgetMilliseconds
    }

    var activeConcurrency: Int { candidates[index] }

    mutating func observe(_ group: JSONValue, peakMLXActiveBytes: Int, qualified: Bool) -> Decision? {
        let batching = group["batching"]
        let requestCount = batching?["rows"]?.numberValue ?? 0
        let queueWait = requestCount > 0 ? (batching?["queue_wait_total_ms"]?.numberValue ?? 0) / requestCount : 0
        if index > 0, peakMLXActiveBytes > peakMLXBytes || queueWait > queueBudget {
            return stepDown(reason: peakMLXActiveBytes > peakMLXBytes ? "mlx_memory_budget" : "policy_wait_budget")
        }
        guard qualified, peakMLXActiveBytes <= peakMLXBytes, queueWait <= queueBudget,
              group["cold_processes_ready"] == .number(0),
              let decisions = group["verified_training_eligible_decisions"]?.numberValue, decisions > 0,
              let wall = group["wall_ms"]?.numberValue, wall > 0 else { return nil }

        rates.append(decisions * 1_000 / wall)
        guard rates.count == 2 else { return nil }
        let rate = (rates[0] + rates[1]) / 2
        rates.removeAll(keepingCapacity: true)
        if let referenceRate, rate <= referenceRate {
            return stepDown(reason: "no_sampling_throughput_gain")
        }
        guard index < highestCandidate else { return nil }
        let previous = activeConcurrency
        referenceRate = rate
        index += 1
        return Decision(previous: previous, next: activeConcurrency, reason: "try_higher_concurrency")
    }

    private mutating func stepDown(reason: String) -> Decision {
        let previous = activeConcurrency
        index -= 1
        highestCandidate = index
        rates.removeAll(keepingCapacity: true)
        referenceRate = nil
        return Decision(previous: previous, next: activeConcurrency, reason: reason)
    }
}
