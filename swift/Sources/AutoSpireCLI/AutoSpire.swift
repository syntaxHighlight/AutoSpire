import AutoSpireBridge
import AutoSpireCore
import Foundation

@main
struct AutoSpire {
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            switch arguments.first {
            case "inspect-frame" where arguments.count == 2:
                let input = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
                let frame = try JSONDecoder().decode(JSONValue.self, from: input)
                let publication = try Publication(frame: frame)
                let binding = try BoundActions.bind(publication)
                let observation = try ObservationProjector.project(publication, binding: binding)
                print(try canonicalJSON(.object([
                    "revision": .string(publication.revision),
                    "observation": observation,
                    "actions": binding.space?.json ?? .object(["kind": .string("terminal")]),
                ])))
            case "collect" where arguments.count >= 7:
                guard let lanes = Int(arguments[4]), let budget = Int(arguments[5]) else {
                    throw CLIError.invalid("Lanes and submission budget must be integers")
                }
                let environment = ProcessInfo.processInfo.environment
                let options = OnlineCollectionOptions(
                    fork: URL(fileURLWithPath: arguments[1], isDirectory: true),
                    dotnet: URL(fileURLWithPath: arguments[2]),
                    output: URL(fileURLWithPath: arguments[3], isDirectory: true),
                    seeds: Array(arguments.dropFirst(6)), lanes: lanes, decisionBudget: budget,
                    character: environment["AUTOSPIRE_CHARACTER"] ?? "Ironclad",
                    ascension: try optionalInt("AUTOSPIRE_ASCENSION", in: environment),
                    actPool: environment["AUTOSPIRE_ACT_POOL"] ?? "legacy_default",
                    batchSize: try optionalInt("AUTOSPIRE_MAX_BATCH", in: environment) ?? lanes,
                    batchWaitMilliseconds: try optionalInt("AUTOSPIRE_BATCH_WAIT_MS", in: environment) ?? 0)
                let manifest = try await OnlineCollector.collect(options)
                print(try canonicalJSON(manifest))
                if manifest["failed_episodes"]?.intValue ?? 0 > 0 { exit(1) }
            default:
                FileHandle.standardError.write(Data("""
                    Usage:
                      autospire inspect-frame <current-v5.json>
                      autospire collect <fork> <dotnet> <output> <lanes> <budget> <seed> [other seeds...]

                    """.utf8))
                exit(2)
            }
        } catch {
            FileHandle.standardError.write(Data("autospire: \(error)\n".utf8))
            exit(1)
        }
    }

    private static func optionalInt(_ name: String, in environment: [String: String]) throws -> Int? {
        guard let value = environment[name] else { return nil }
        guard let number = Int(value) else { throw CLIError.invalid("\(name) must be an integer") }
        return number
    }

    enum CLIError: Error {
        case invalid(String)
    }
}
