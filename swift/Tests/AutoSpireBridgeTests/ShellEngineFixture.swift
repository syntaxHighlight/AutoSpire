@testable import AutoSpireBridge
import AutoSpireCore
import Foundation

func shellTransport(_ script: String, timeout: Duration = .seconds(3)) throws -> EngineTransport {
    let prelude = #"""
        read_command() {
            received=$(/bin/dd bs=1 count="$2" 2>/dev/null | /usr/bin/base64)
            test "$received" = "$1" || exit 1
        }
        emit_frame() { printf '%s' "$1" | /usr/bin/base64 -D; }
        """#
    return try EngineTransport(executable: URL(fileURLWithPath: "/bin/sh"),
        arguments: ["-c", prelude + "\n" + script], timeout: timeout)
}

func readCommand(_ name: String = "probe") throws -> String {
    let frame = try EngineProtobuf.frame(EngineProtobuf.encodePayload(["cmd": .string(name)]))
    return "read_command '\(frame.base64EncodedString())' \(frame.count)"
}

func emitFrame(_ type: String, fields: [String: JSONValue] = [:]) throws -> String {
    var reply = fields
    reply["type"] = .string(type)
    return try emitBytes(EngineProtobuf.frame(EngineProtobuf.encodePayload(reply)))
}

func emitBytes(_ data: Data) -> String {
    "emit_frame '\(data.base64EncodedString())'"
}
