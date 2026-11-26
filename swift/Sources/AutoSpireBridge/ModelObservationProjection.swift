import AutoSpireCore

/// Structured decision and receipt data exposed to policies and stored in training archives.
public enum ModelObservationProjection {
    public static let schema = "scene-action-model-v1"

    public static func observation(_ source: JSONValue) -> JSONValue {
        observationReplacement(source) ?? source
    }

    static func isProjectedObservation(_ source: JSONValue) -> Bool {
        observationReplacement(source) == nil
    }

    static func structured(_ source: JSONValue) -> JSONValue? {
        switch edit(source) {
        case nil: return source
        case .remove: return nil
        case .replace(let projected): return projected
        }
    }

    static func disclosures(_ source: [JSONValue]) -> [JSONValue] {
        source.compactMap { disclosure in
            switch disclosure["kind"]?.stringValue {
            case "dialogue" where disclosure["source"]?.stringValue == nil:
                return nil
            case "notice" where disclosure["event_page"] == nil:
                return nil
            default:
                return structured(disclosure)
            }
        }
    }

    private enum Edit {
        case remove
        case replace(JSONValue)
    }

    // These fields are display-only in the public observation schema. Structured CardFacts and
    // CardDescription use "description" and are preserved, including their typed parameters.
    private static let displayFields: Set<String> = [
        "content", "description_key", "display_text", "face", "instruction", "title",
    ]

    private static func observationReplacement(_ source: JSONValue) -> JSONValue? {
        guard let original = source.objectValue else { return nil }
        let updated: [String: JSONValue]?
        switch edit(source) {
        case nil: updated = nil
        case .remove: return nil
        case .replace(let replacement): updated = replacement.objectValue
        }
        let fields = updated ?? original
        guard let wrapper = fields["inspections"]?.objectValue,
              let inspections = wrapper["value"]?.arrayValue else {
            return updated.map(JSONValue.object)
        }
        func includes(_ inspection: JSONValue) -> Bool {
            switch inspection["kind"]?.stringValue {
            case "detail": inspection["shop_relic"] != nil
            case "tooltip": inspection["tips"]?.arrayValue?.isEmpty == false
            case "help", "notice", "confirmation", "availability": false
            default: true
            }
        }
        guard inspections.isEmpty || wrapper.count != 2 || wrapper["state"] != .string("known")
                || inspections.contains(where: { !includes($0) }) else {
            return updated.map(JSONValue.object)
        }
        let rows = inspections.filter(includes)
        var result = fields
        result["inspections"] = rows.isEmpty ? ObservationFields.absent : ObservationFields.known(.array(rows))
        return .object(result)
    }

    // Reuse unchanged subtrees and rebuild only the paths with presentation data.
    private static func edit(_ source: JSONValue) -> Edit? {
        switch source {
        case let .array(rows):
            var projected: [JSONValue]?
            for (index, row) in rows.enumerated() {
                if let change = edit(row) {
                    if projected == nil {
                        projected = Array(rows[..<index])
                        projected?.reserveCapacity(rows.count)
                    }
                    if case .replace(let replacement) = change { projected?.append(replacement) }
                } else {
                    projected?.append(row)
                }
            }
            return projected.map { .replace(.array($0)) }
        case let .object(fields):
            if fields["kind"] == .string("text") || fields["value_kind"] == .string("audit_text") {
                return .remove
            }
            var projected = fields
            var changed = false
            for (key, value) in fields {
                let change: Edit?
                // The before side of a deck-enchantment confirmation contains only a face.
                if displayFields.contains(key) || (key == "before" && value.hasWireFields("face")) {
                    change = .remove
                } else {
                    change = edit(value)
                }
                switch change {
                case nil: continue
                case .remove: projected.removeValue(forKey: key)
                case .replace(let replacement): projected[key] = replacement
                }
                changed = true
            }
            if fields["state"] == .string("known"), fields["value"]?.arrayValue?.isEmpty == false,
               projected["value"]?.arrayValue?.isEmpty == true {
                return .replace(ObservationFields.absent)
            }
            if projected["tips"]?["state"] == .string("known"),
               projected["tips"]?["value"]?.arrayValue?.isEmpty == true {
                projected["tips"] = ObservationFields.absent
                changed = true
            }
            return changed ? .replace(.object(projected)) : nil
        default:
            return nil
        }
    }
}
