import AutoSpireCore
import Darwin
import Foundation

public enum EngineTransportError: Error, Equatable, LocalizedError, Sendable {
    case invalidTimeout
    case invalidCommand
    case closed
    case timedOut
    case invalidFrameLength
    case incompleteReply
    case invalidReply
    case unsolicitedReply
    case notReady
    case invalidTiming
    case missingTiming(Int)
    case io(operation: String, code: Int32)

    public var errorDescription: String? {
        switch self {
        case .invalidTimeout: "Engine timeout must be positive"
        case .invalidCommand: "Engine command requires a nonempty cmd field and finite numbers"
        case .closed: "Engine command channel is closed"
        case .timedOut: "Engine command channel timed out"
        case .invalidFrameLength: "Engine Protobuf frame length is malformed or exceeds 64 MiB"
        case .incompleteReply: "Engine closed before sending a complete reply"
        case .invalidReply: "Engine reply must be a Protobuf Struct with a nonempty type field"
        case .unsolicitedReply: "Engine sent data outside the active reply"
        case .notReady: "Expected the engine ready publication"
        case .invalidTiming: "Invalid native engine timing record"
        case let .missingTiming(sequence): "Missing native engine timing for command \(sequence)"
        case let .io(operation, code): "Engine pipe \(operation) failed (errno \(code))"
        }
    }
}

/// One exclusive, deadline-bound length-delimited Protobuf channel for an engine process.
/// Mutable process and framing state is confined to the private serial queue.
public final class EngineTransport: @unchecked Sendable {
    private let process: Process
    private let input: FileHandle
    private let output: FileHandle
    private let diagnostics: FileHandle
    private let timeout: Duration
    private let clock = ContinuousClock()
    private let queue = DispatchQueue(label: "AutoSpire.EngineTransport")
    private let exited: DispatchSemaphore
    private let launchTime: ContinuousClock.Instant
    private var replyChunk = [UInt8](repeating: 0, count: 65_536)
    private var readyFrame: JSONValue?
    private var readyElapsed: Duration?
    private var closed = false
    private var writtenCommands = 0
    private var diagnosticsOpen = true
    private var diagnosticBuffer = Data()
    private var nativeTimings: [Int: JSONValue] = [:]
    private var lastTimingSequence = 0
    private var timingFailure: EngineTransportError?
    private var recentDiagnostics: [String] = []

    public init(
        executable: URL,
        arguments: [String] = [],
        currentDirectory: URL? = nil,
        environment: [String: String]? = nil,
        timeout: Duration = .seconds(30)
    ) throws {
        guard timeout > .zero else { throw EngineTransportError.invalidTimeout }
        let stdin = Pipe()
        let stdout = Pipe()
        let stderr = Pipe()
        let input = stdin.fileHandleForWriting
        let output = stdout.fileHandleForReading
        let diagnostics = stderr.fileHandleForReading
        try Self.makeNonblocking(input.fileDescriptor)
        try Self.makeNonblocking(output.fileDescriptor)
        try Self.makeNonblocking(diagnostics.fileDescriptor)
        guard fcntl(input.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw EngineTransportError.io(operation: "configure SIGPIPE", code: errno)
        }

        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory
        process.environment = environment
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr
        let exited = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in exited.signal() }
        let launchTime = ContinuousClock.now
        try process.run()
        // The parent owns one end of each pipe so EOF is observable.
        try? stdin.fileHandleForReading.close()
        try? stdout.fileHandleForWriting.close()
        try? stderr.fileHandleForWriting.close()

        self.process = process
        self.input = input
        self.output = output
        self.diagnostics = diagnostics
        self.timeout = timeout
        self.exited = exited
        self.launchTime = launchTime
    }

    public func ready() async throws -> JSONValue {
        try await perform { try self.readReady() }
    }

    var launchToReady: Duration? {
        get async {
            await withCheckedContinuation { continuation in
                queue.async { continuation.resume(returning: self.readyElapsed) }
            }
        }
    }

    public func send(_ command: JSONValue) async throws -> JSONValue {
        let frame = try Self.encode(command)
        return try await perform {
            _ = try self.readReady()
            return try Self.decodeReply(self.exchange(frame))
        }
    }

    /// The response payload without its length prefix. The caller validates the raw payload.
    public func sendRaw(_ command: JSONValue) async throws -> Data {
        let frame = try Self.encode(command)
        return try await perform {
            _ = try self.readReady()
            return try self.exchange(frame)
        }
    }

    /// Decode the raw payload returned by `sendRaw`.
    public static func decodeReply(_ payload: Data) throws -> JSONValue {
        guard let reply = try? EngineProtobuf.decodePayload(payload),
            let type = reply["type"]?.stringValue, !type.isEmpty
        else { throw EngineTransportError.invalidReply }
        return reply
    }

    /// The wire byte count for a payload with its canonical varint length prefix.
    public static func framedByteCount(payloadByteCount: Int) -> Int {
        EngineProtobuf.framedByteCount(payloadByteCount: payloadByteCount)
    }

    /// The number of fully written commands on this process channel.
    public var sequence: Int {
        get async {
            await withCheckedContinuation { continuation in
                queue.async { continuation.resume(returning: self.writtenCommands) }
            }
        }
    }

    public var isRunning: Bool {
        get async {
            await withCheckedContinuation { continuation in
                queue.async { continuation.resume(returning: !self.closed && self.process.isRunning) }
            }
        }
    }

    /// Consume the recorded timing for a fully written command. Missing timings do not alter the stdout session.
    public func nativeTiming(for sequence: Int, timeout: Duration? = nil) async throws -> JSONValue {
        let timingTimeout = timeout ?? self.timeout
        guard timingTimeout > .zero else { throw EngineTransportError.invalidTimeout }
        return try await perform(sealOnFailure: false) {
            guard sequence > 0, sequence <= self.writtenCommands else {
                throw EngineTransportError.missingTiming(sequence)
            }
            let deadline = self.clock.now + timingTimeout
            while true {
                if let timingFailure = self.timingFailure { throw timingFailure }
                if let record = self.nativeTimings.removeValue(forKey: sequence) { return record }
                guard self.diagnosticsOpen, sequence > self.lastTimingSequence else {
                    throw EngineTransportError.missingTiming(sequence)
                }
                do {
                    try self.waitFor(Int16(POLLIN), fd: self.diagnostics.fileDescriptor, deadline: deadline)
                } catch EngineTransportError.timedOut {
                    throw EngineTransportError.missingTiming(sequence)
                }
                self.drainDiagnostics()
            }
        }
    }

    /// Drain optional diagnostics already in the pipe without waiting for stderr on the command path.
    func takeAvailableNativeTimings() async -> [Int: JSONValue] {
        await withCheckedContinuation { continuation in
            queue.async {
                if !self.closed {
                    for _ in 0..<4 {
                        guard self.diagnosticsOpen else { break }
                        var ready = pollfd(fd: self.diagnostics.fileDescriptor, events: Int16(POLLIN), revents: 0)
                        guard poll(&ready, 1, 0) > 0 else { break }
                        self.drainDiagnostics()
                    }
                }
                let records = self.nativeTimings
                self.nativeTimings.removeAll()
                continuation.resume(returning: records)
            }
        }
    }

    public var diagnosticTail: [String] {
        get async {
            await withCheckedContinuation { continuation in
                queue.async { continuation.resume(returning: self.recentDiagnostics) }
            }
        }
    }

    private static func encode(_ command: JSONValue) throws -> Data {
        guard let fields = command.objectValue, let name = fields["cmd"]?.stringValue, !name.isEmpty else {
            throw EngineTransportError.invalidCommand
        }
        return try EngineProtobuf.frame(EngineProtobuf.encodePayload(fields))
    }

    @discardableResult public func close() async -> JSONValue {
        await withCheckedContinuation { continuation in
            queue.async {
                if !self.closed, self.readyFrame != nil, self.process.isRunning {
                    if let quit = try? Self.encode(.object(["cmd": .string("quit")])),
                       let reply = try? Self.decodeReply(self.exchange(quit)), reply["type"]?.stringValue == "quit_result" {
                        try? self.input.close()
                        self.waitForCooperativeExit()
                    }
                }
                self.retireUncooperatively()
                continuation.resume(returning: self.exitResult())
            }
        }
    }

    /// Terminate an unhealthy worker without sending another command on its channel.
    @discardableResult func retire() async -> JSONValue {
        await withCheckedContinuation { continuation in
            queue.async {
                self.retireUncooperatively()
                continuation.resume(returning: self.exitResult())
            }
        }
    }

    deinit {
        seal()
    }

    private static func makeNonblocking(_ fd: Int32) throws {
        let flags = fcntl(fd, F_GETFL)
        guard flags != -1, fcntl(fd, F_SETFL, flags | O_NONBLOCK) != -1 else {
            throw EngineTransportError.io(operation: "configure nonblocking mode", code: errno)
        }
    }

    private func perform<T: Sendable>(
        sealOnFailure: Bool = true, _ work: @escaping @Sendable () throws -> T
    ) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                guard !self.closed else {
                    continuation.resume(throwing: EngineTransportError.closed)
                    return
                }
                do {
                    continuation.resume(returning: try work())
                } catch {
                    // A lost reply can still correspond to an executed native command.
                    if sealOnFailure { self.seal() }
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func seal() {
        guard !closed else { return }
        closed = true
        try? input.close()
        try? output.close()
        try? diagnostics.close()
        if process.isRunning { process.terminate() }
    }

    private func waitForCooperativeExit() {
        guard process.isRunning else { return }
        let deadline = clock.now + timeout
        do {
            while process.isRunning, diagnosticsOpen {
                try waitFor(Int16(POLLIN), fd: diagnostics.fileDescriptor, deadline: deadline)
                drainDiagnostics()
            }
        } catch {
            // This deadline also covers a producer that keeps stderr open.
        }
        let remaining = clock.now.duration(to: deadline)
        if process.isRunning, remaining > .zero {
            _ = exited.wait(timeout: .now() + .milliseconds(Int(Self.pollMilliseconds(remaining))))
        }
    }

    private func retireUncooperatively() {
        seal()
        guard process.isRunning, exited.wait(timeout: .now() + .milliseconds(200)) == .timedOut,
              process.isRunning else { return }
        _ = kill(process.processIdentifier, SIGKILL)
        _ = exited.wait(timeout: .now() + .milliseconds(200))
    }

    private func exitResult() -> JSONValue {
        guard !process.isRunning else { return .object(["code": .null, "signal": .null]) }
        let status = process.terminationStatus
        if process.terminationReason == .exit {
            return .object(["code": .number(Double(status)), "signal": .null])
        }
        let signal: String
        switch status {
        case SIGABRT: signal = "SIGABRT"
        case SIGINT: signal = "SIGINT"
        case SIGKILL: signal = "SIGKILL"
        case SIGPIPE: signal = "SIGPIPE"
        case SIGSEGV: signal = "SIGSEGV"
        case SIGTERM: signal = "SIGTERM"
        default: signal = "signal \(status)"
        }
        return .object(["code": .null, "signal": .string(signal)])
    }

    private func readReady() throws -> JSONValue {
        if let readyFrame { return readyFrame }
        let frame = try Self.decodeReply(readReply(deadline: clock.now + timeout))
        guard frame["type"]?.stringValue == "ready" else { throw EngineTransportError.notReady }
        readyElapsed = launchTime.duration(to: clock.now)
        readyFrame = frame
        return frame
    }

    private func exchange(_ bytes: Data) throws -> Data {
        // A buffered extra frame could be mistaken for a later command's reply.
        var unsolicited = pollfd(fd: output.fileDescriptor, events: Int16(POLLIN), revents: 0)
        let status = poll(&unsolicited, 1, 0)
        if status == -1, errno != EINTR { throw EngineTransportError.io(operation: "poll", code: errno) }
        if status > 0, unsolicited.revents & Int16(POLLIN) != 0 { throw EngineTransportError.unsolicitedReply }
        let deadline = clock.now + timeout
        try write(bytes, deadline: deadline)
        writtenCommands += 1
        return try readReply(deadline: deadline)
    }

    private func waitFor(_ events: Int16, fd: Int32, deadline: ContinuousClock.Instant) throws {
        var descriptors = [pollfd(fd: fd, events: events, revents: 0),
            pollfd(fd: -1, events: Int16(POLLIN), revents: 0)]
        let diagnosticFD = diagnostics.fileDescriptor
        while true {
            let remaining = clock.now.duration(to: deadline)
            guard remaining > .zero else { throw EngineTransportError.timedOut }
            descriptors[1].fd = diagnosticsOpen && fd != diagnosticFD ? diagnosticFD : -1
            let status = poll(&descriptors, nfds_t(descriptors.count), Self.pollMilliseconds(remaining))
            if status > 0 {
                if descriptors[1].revents != 0 { drainDiagnostics() }
                if descriptors[0].revents != 0 { return }
            }
            if status == -1, errno != EINTR { throw EngineTransportError.io(operation: "poll", code: errno) }
        }
    }

    private func drainDiagnostics() {
        var chunk = [UInt8](repeating: 0, count: 16_384)
        let count = chunk.withUnsafeMutableBytes { Darwin.read(diagnostics.fileDescriptor, $0.baseAddress, $0.count) }
        if count == 0 {
            diagnosticsOpen = false
            if !diagnosticBuffer.isEmpty { recordDiagnostic(diagnosticBuffer) }
            diagnosticBuffer = Data()
            return
        }
        if count < 0 {
            if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { return }
            diagnosticsOpen = false
            timingFailure = .io(operation: "read stderr", code: errno)
            return
        }
        diagnosticBuffer.append(contentsOf: chunk.prefix(count))
        var start = diagnosticBuffer.startIndex
        while let newline = diagnosticBuffer[start...].firstIndex(of: 0x0a) {
            recordDiagnostic(diagnosticBuffer[start..<newline])
            start = newline + 1
        }
        diagnosticBuffer.removeSubrange(..<start)
    }

    private func recordDiagnostic(_ line: Data) {
        let prefix = "[AUTOSPIRE_TIMING] ".utf8
        guard line.starts(with: prefix) else {
            recentDiagnostics.append(String(decoding: line, as: UTF8.self))
            if recentDiagnostics.count > 12 { recentDiagnostics.removeFirst() }
            return
        }
        guard let record = try? JSONDecoder().decode(JSONValue.self, from: line.dropFirst(prefix.count)),
            let sequence = record["sequence"]?.intValue, sequence > lastTimingSequence, sequence <= writtenCommands
        else {
            timingFailure = .invalidTiming
            return
        }
        if nativeTimings.count == 128, let oldest = nativeTimings.keys.min() {
            nativeTimings.removeValue(forKey: oldest)
        }
        nativeTimings[sequence] = record
        lastTimingSequence = sequence
    }

    private static func pollMilliseconds(_ duration: Duration) -> Int32 {
        let (seconds, attoseconds) = duration.components
        if seconds >= Int64(Int32.max) / 1_000 { return Int32.max }
        return Int32(seconds * 1_000 + (attoseconds + 999_999_999_999_999) / 1_000_000_000_000_000)
    }

    private func write(_ bytes: Data, deadline: ContinuousClock.Instant) throws {
        let fd = input.fileDescriptor
        try bytes.withUnsafeBytes { buffer in
            guard let address = buffer.baseAddress else { return }
            var offset = 0
            while offset < buffer.count {
                try waitFor(Int16(POLLOUT), fd: fd, deadline: deadline)
                let count = Darwin.write(fd, address.advanced(by: offset), buffer.count - offset)
                if count > 0 {
                    offset += count
                } else if count == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                    throw EngineTransportError.io(operation: "write", code: count == 0 ? EPIPE : errno)
                }
            }
        }
    }

    private func readReply(deadline: ContinuousClock.Instant) throws -> Data {
        let fd = output.fileDescriptor
        var decoder = EngineProtobuf.LengthDecoder()
        var payloadLength: Int?
        var reply = Data()
        while true {
            try waitFor(Int16(POLLIN), fd: fd, deadline: deadline)
            let count = replyChunk.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress, $0.count) }
            if count == 0 { throw EngineTransportError.incompleteReply }
            if count < 0 {
                if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { continue }
                throw EngineTransportError.io(operation: "read", code: errno)
            }
            try replyChunk.withUnsafeBufferPointer { bytes in
                var offset = 0
                while payloadLength == nil, offset < count {
                    payloadLength = try decoder.append(bytes[offset])
                    offset += 1
                }
                guard let payloadLength else { return }
                let bytesRead = count - offset
                guard bytesRead <= payloadLength - reply.count else { throw EngineTransportError.unsolicitedReply }
                reply.append(bytes.baseAddress!.advanced(by: offset), count: bytesRead)
            }
            if reply.count == payloadLength { return reply }
        }
    }
}
