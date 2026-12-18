import Foundation

struct CLIResult {
    let status: Int32
    let stdout: String
    let stderr: String

    var ok: Bool { status == 0 }

    /// The CLI's own error line ("Error: ...") without click's prefix, else the whole of stderr.
    var message: String {
        let text = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        let lines = text.split(separator: "\n")
        if let error = lines.last(where: { $0.hasPrefix("Error: ") }) {
            return String(error.dropFirst("Error: ".count))
        }
        return text.isEmpty ? "otari exited with \(status)" : text
    }
}

/// Collects a pipe's bytes as they arrive, so reading never waits for an end of file that a
/// grandchild still holding the pipe would keep from coming.
private final class PipeReader: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()
    private let ended = DispatchSemaphore(value: 0)
    private let handle: FileHandle

    init(_ pipe: Pipe) {
        handle = pipe.fileHandleForReading
        handle.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard let self else { return }
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                self.ended.signal()
                return
            }
            self.lock.lock()
            self.data.append(chunk)
            self.lock.unlock()
        }
    }

    /// What the process wrote, once its pipe ended or a second after it exited, whichever is first.
    func finish() -> String {
        _ = ended.wait(timeout: .now() + 1)
        handle.readabilityHandler = nil
        lock.lock()
        defer { lock.unlock() }
        return String(decoding: data, as: UTF8.self)
    }
}

/// Runs the `otari` command bundled in the app. Arguments go to the process as an argument list,
/// never through a shell, so nothing typed in the app is interpreted as shell syntax.
enum CLI {
    static var executable: URL {
        if let override = ProcessInfo.processInfo.environment["OTARI_RUNNER_APP_CLI"] {
            return URL(fileURLWithPath: override)
        }
        return Bundle.main.resourceURL!.appendingPathComponent("otari/otari")
    }

    static func run(_ arguments: [String], input: String? = nil, environment: [String: String]) async -> CLIResult {
        await withCheckedContinuation { continuation in
            let process = Process()
            process.executableURL = executable
            process.arguments = arguments
            process.environment = environment
            let out = Pipe()
            let err = Pipe()
            let stdin = Pipe()
            process.standardOutput = out
            process.standardError = err
            process.standardInput = stdin
            let stdout = PipeReader(out)
            let stderr = PipeReader(err)
            // A termination handler rather than waitUntilExit, which may never return off the
            // thread that launched the process.
            process.terminationHandler = { finished in
                try? out.fileHandleForWriting.close()
                try? err.fileHandleForWriting.close()
                continuation.resume(returning: CLIResult(
                    status: finished.terminationStatus,
                    stdout: stdout.finish(),
                    stderr: stderr.finish()
                ))
            }
            do {
                try process.run()
            } catch {
                process.terminationHandler = nil
                continuation.resume(returning: CLIResult(status: -1, stdout: "", stderr: error.localizedDescription))
                return
            }
            if let input {
                stdin.fileHandleForWriting.write(Data((input + "\n").utf8))
            }
            try? stdin.fileHandleForWriting.close()
        }
    }
}

/// The PATH of the user's login shell. An app started from the Finder gets only the system's, which
/// does not reach agents installed with npm or Homebrew.
enum LoginShell {
    static let fallback = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    static func path() async -> String {
        let shell = ProcessInfo.processInfo.environment["SHELL"] ?? "/bin/zsh"
        for flags in ["-ilc", "-lc"] {
            if let found = await read(shell, [flags, "printf '__OTARI_PATH__%s\\n' \"$PATH\""]) {
                return found
            }
        }
        return fallback
    }

    private static func read(_ shell: String, _ arguments: [String]) async -> String? {
        await withCheckedContinuation { continuation in
            let process = Process()
            process.executableURL = URL(fileURLWithPath: shell)
            process.arguments = arguments
            process.standardInput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            let out = Pipe()
            process.standardOutput = out
            let reader = PipeReader(out)
            let finish = Once(continuation)
            process.terminationHandler = { _ in
                try? out.fileHandleForWriting.close()
                let text = reader.finish()
                guard let marker = text.range(of: "__OTARI_PATH__", options: .backwards) else { return finish(nil) }
                let line = text[marker.upperBound...].split(separator: "\n").first.map(String.init) ?? ""
                finish(line.isEmpty ? nil : line)
            }
            guard (try? process.run()) != nil else { return finish(nil) }
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) {
                if process.isRunning { process.terminate() }
                finish(nil)
            }
        }
    }
}

/// Resumes a continuation the first time it is called, from whichever thread gets there first.
private final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<String?, Never>?

    init(_ continuation: CheckedContinuation<String?, Never>) {
        self.continuation = continuation
    }

    func callAsFunction(_ value: String?) {
        lock.lock()
        let pending = continuation
        continuation = nil
        lock.unlock()
        pending?.resume(returning: value)
    }
}
