import AutoSpireCore

public enum PublicationError: Error, Equatable, CustomStringConvertible {
    case invalid(String)

    public var description: String {
        switch self {
        case let .invalid(message): message
        }
    }
}

extension JSONValue {
    func hasWireFields(_ names: String...) -> Bool {
        guard let fields = objectValue else { return false }
        return fields.count == names.count && names.allSatisfy { fields[$0] != nil }
    }

    var wireIndex: Int? {
        guard let index = intValue, (0...Int(Int32.max)).contains(index) else { return nil }
        return index
    }

    var nonemptyWireString: String? {
        guard let value = stringValue, !value.isEmpty else { return nil }
        return value
    }
}

/// A validated native v5 decision. Public model features are projected separately.
public struct Publication: Equatable, Sendable {
    public static let schema = "autospire-observation-v5"
    public static let actionIRSchema = "autospire-action-ir-v2"

    public let frame: JSONValue
    public let extensions: JSONValue
    public let revision: String
    public let phase: String
    public let legalActions: [JSONValue]
    public let cardRefScope: String?
    public let inventoryValuesSource: String?
    public let powerValuesSource: String?
    public private(set) var collectionIssues: [String]

    public var isTerminal: Bool { phase == "game_over" }
    public var isRecovered: Bool { frame["recovered_from"] != nil }

    public init(frame: JSONValue) throws {
        guard frame["type"]?.stringValue == "decision",
              let publication = frame["autospire"],
              publication["schema"]?.stringValue == Self.schema,
              publication["action_ir_schema"]?.stringValue == Self.actionIRSchema else {
            throw PublicationError.invalid("Expected a v5 decision with action IR v2")
        }
        guard let phase = frame["decision"]?.nonemptyWireString,
              let revision = publication["revision"]?.nonemptyWireString,
              let legalActions = publication["legal_actions"]?.arrayValue else {
            throw PublicationError.invalid("Malformed CLI decision state, revision or legal_actions")
        }
        guard publication["disclosures"] == nil, publication["execution_progress"] == nil else {
            throw PublicationError.invalid("Execution disclosures and progress must be outside the decision publication")
        }

        let issues = publication["collection_issues"]
        let boulderIssue = "rolling_boulder_multi_target_batch_v1"
        guard frame["collection_issues"] == nil,
              issues == nil || issues == .array([.string(boulderIssue)]) else {
            throw PublicationError.invalid("Invalid CLI collection issues")
        }
        let cardScope = publication["card_ref_scope"]
        guard frame["card_ref_scope"] == nil,
              cardScope == nil || cardScope == .string("combat_decision_v1") &&
                  publication["enemies"]?.arrayValue != nil else {
            throw PublicationError.invalid("Invalid CLI combat card reference scope")
        }
        let inventorySource = publication["inventory_values_source"]
        guard frame["inventory_values_source"] == nil,
              inventorySource == nil || inventorySource == .string("native_inventory_tooltip_v1") &&
                  publication["relics"]?.arrayValue != nil && publication["potions"]?.arrayValue != nil else {
            throw PublicationError.invalid("Invalid CLI held inventory values source")
        }
        let powerSource = publication["power_values_source"]
        guard frame["power_values_source"] == nil,
              powerSource == nil || powerSource == .string("native_power_tooltip_v2") &&
                  publication["effects"]?.arrayValue != nil else {
            throw PublicationError.invalid("Invalid CLI power values source")
        }

        self.frame = frame
        self.extensions = publication
        self.revision = revision
        self.phase = phase
        self.legalActions = legalActions
        let recovered = frame["recovered_from"] != nil
        cardRefScope = recovered ? nil : cardScope?.stringValue
        inventoryValuesSource = recovered ? nil : inventorySource?.stringValue
        powerValuesSource = recovered ? nil : powerSource?.stringValue
        collectionIssues = issues != nil && !recovered ? [boulderIssue] : []
    }

    public func isDirectSuccessor(_ after: Publication) -> Bool {
        revision != after.revision && !after.isRecovered &&
            extensions["character"] == after.extensions["character"] &&
            frame["context"]?["ascension"] == after.frame["context"]?["ascension"]
    }

    public var forcedCommand: JSONValue? {
        guard legalActions.count == 1, let row = legalActions.first,
              row.hasWireFields("command", "parameters"),
              let parameters = row["parameters"]?.arrayValue,
              let command = row["command"], command.hasWireFields("cmd", "action", "args"),
              command["cmd"]?.stringValue == "action",
              let action = command["action"]?.stringValue, let args = command["args"] else { return nil }

        switch (phase, action) {
        case ("map_select", "select_map_node"):
            guard args.hasWireFields("col", "row"), args["col"]?.wireIndex != nil,
                  args["row"]?.wireIndex != nil, onlyReference(parameters, role: "map_node") != nil else {
                return nil
            }
        case ("reward_screen", "leave_rewards"):
            guard args.hasWireFields(), parameters.isEmpty,
                  extensions["rewards"]?.arrayValue?.isEmpty == true else { return nil }
        case ("event_choice", "choose_option"):
            guard args.hasWireFields("option_index"), let index = args["option_index"]?.wireIndex,
                  let enabled = extensions["choices"]?.arrayValue?.filter({ $0["enabled"]?.boolValue == true }),
                  enabled.count == 1, let option = enabled.first,
                  option["kind"]?.stringValue == "PROCEED", option["action"]?.stringValue == action,
                  option["argument"]?.stringValue == "option_index", option["index"]?.wireIndex == index,
                  let reference = onlyReference(parameters, role: "choice"),
                  reference == option["ref"]?.stringValue else { return nil }
        default: return nil
        }
        return command
    }

    fileprivate mutating func carryCollectionIssues(from previous: Publication) {
        if collectionIssues.isEmpty {
            collectionIssues = previous.collectionIssues
        }
    }

    fileprivate func hasSamePublicState(as other: Publication) -> Bool {
        func comparable(_ publication: Publication) -> JSONValue {
            guard var frame = publication.frame.objectValue,
                  var extensions = publication.extensions.objectValue else { return publication.frame }
            for key in ["run_start", "disclosures", "execution_progress"] {
                frame.removeValue(forKey: key)
            }
            extensions.removeValue(forKey: "revision")
            frame["autospire"] = .object(extensions)
            return .object(frame)
        }

        return comparable(self) == comparable(other)
    }
}

func onlyReference(_ parameters: [JSONValue], role: String) -> String? {
    guard parameters.count == 1, let parameter = parameters.first,
          parameter.hasWireFields("role", "ref"), parameter["role"]?.stringValue == role else { return nil }
    return parameter["ref"]?.nonemptyWireString
}

public enum AdvanceStop: String, Equatable, Sendable {
    case pending, terminal, noProgress = "no_progress", empty, external, budget, interrupted
}

public struct AdvanceTransition: Equatable, Sendable {
    public let before: Publication
    public let after: Publication
    public let command: JSONValue
    public let completed: Bool
    public let evidence: ExecutionEvidence
}

public struct AdvanceReceipt: Equatable, Sendable {
    public let transitions: [AdvanceTransition]
    public let final: Publication
    public let stop: AdvanceStop
    public let failure: JSONValue?

    public init(start: Publication, frame: JSONValue, request: JSONValue? = nil) throws {
        guard frame["type"]?.stringValue == "advance_result", frame["version"]?.intValue == 2,
              frame["start_revision"]?.stringValue == start.revision, let steps = frame["steps"]?.arrayValue,
              steps.count <= 32, let stopName = frame["stop"]?.stringValue, let stop = AdvanceStop(rawValue: stopName)
        else {
            throw PublicationError.invalid("Invalid CLI advance receipt")
        }
        let failure = frame["failure"]
        if stop == .interrupted {
            guard frame.hasWireFields("type", "version", "start_revision", "steps", "stop", "failure"),
                  failure?["type"]?.stringValue == "error",
                  let kind = failure?["error_kind"]?.stringValue, kind == "fault" || kind == "unconfirmed",
                  failure?["message"]?.nonemptyWireString != nil else {
                throw PublicationError.invalid("Invalid interrupted CLI advance receipt")
            }
        } else if !frame.hasWireFields("type", "version", "start_revision", "steps", "stop") {
            throw PublicationError.invalid("Invalid CLI advance receipt fields")
        }
        if let request {
            guard request["cmd"]?.stringValue == "advance", request["revision"]?.stringValue == start.revision,
                  let budget = request["max_steps"]?.intValue, (1...32).contains(budget), steps.count <= budget,
                  stop != .budget || steps.count == budget else {
                throw PublicationError.invalid("CLI advance receipt does not match the submitted request")
            }
        }

        var previous = start
        var seen = Set([start.revision])
        var transitions = [AdvanceTransition]()
        var unchanged = false
        for step in steps {
            guard transitions.last?.completed != false else {
                throw PublicationError.invalid("CLI advance continued past a pending operation")
            }
            guard !unchanged else {
                throw PublicationError.invalid("CLI advance continued past an unchanged publication")
            }
            guard let fields = step.objectValue, let completed = step["completed"]?.boolValue,
                  let command = step["command"], let afterFrame = step["after"],
                  Set(fields.keys).isSubset(of: ["command", "completed", "after", "disclosures", "execution_progress"]),
                  previous.forcedCommand == command else {
                throw PublicationError.invalid("Invalid or disconnected CLI advance step")
            }
            var after = try Publication(frame: afterFrame)
            guard afterFrame["disclosures"] == nil, afterFrame["execution_progress"] == nil else {
                throw PublicationError.invalid("CLI advance disclosures and progress belong to the step")
            }
            guard !seen.contains(after.revision), previous.isDirectSuccessor(after) else {
                throw PublicationError.invalid("CLI advance step has no unique direct successor in this run")
            }
            unchanged = completed && !after.isTerminal && previous.phase == after.phase &&
                previous.hasSamePublicState(as: after)
            after.carryCollectionIssues(from: previous)
            let evidence = try ExecutionEvidence(before: previous, command: command, after: after, owner: step)
            transitions.append(.init(before: previous, after: after, command: command,
                                     completed: completed, evidence: evidence))
            seen.insert(after.revision)
            previous = after
        }
        guard Self.isValid(stop, final: previous, last: transitions.last, unchanged: unchanged) else {
            throw PublicationError.invalid("Invalid CLI advance stop for this decision")
        }
        self.transitions = transitions
        final = previous
        self.stop = stop
        self.failure = failure
    }

    private static func isValid(
        _ stop: AdvanceStop, final: Publication, last: AdvanceTransition?, unchanged: Bool
    ) -> Bool {
        if stop == .interrupted { return last?.completed == true && !final.isTerminal && !unchanged }
        if last?.completed == false { return stop == .pending }
        if final.isTerminal { return stop == .terminal }
        if unchanged { return stop == .noProgress }
        switch stop {
        case .pending: return true
        case .empty: return final.legalActions.isEmpty
        case .external: return !final.legalActions.isEmpty && final.forcedCommand == nil
        case .budget: return last != nil && final.forcedCommand != nil
        default: return false
        }
    }
}
