import CryptoKit
import Foundation

/// The encrypted way to one computer.
///
/// The computer made its certificate itself, so no authority vouches for it. The QR code did: it
/// holds the certificate's fingerprint, and a connection to anything that shows another one is ended
/// before a byte of ours goes out. That is why it doesn't matter who owns the network in between.
actor SecureLine: Line {
    private let token: String
    private let session: URLSession
    private var computer: Computer
    private var base: URL?
    private var search: Task<URL, any Error>?

    init(_ computer: Computer, token: String) {
        self.computer = computer
        self.token = token
        session = Self.session(for: computer.fingerprint)
    }

    deinit { session.invalidateAndCancel() }

    private nonisolated static func session(for fingerprint: String) -> URLSession {
        let setup = URLSessionConfiguration.ephemeral
        setup.waitsForConnectivity = false
        setup.urlCache = nil
        setup.httpCookieStorage = nil
        setup.httpMaximumConnectionsPerHost = 8
        return URLSession(configuration: setup, delegate: Pinned(fingerprint), delegateQueue: nil)
    }

    // MARK: - Pairing

    /// Trades the code from the QR code for a key of this phone's own.
    nonisolated static func pair(_ link: PairingLink, as name: String) async throws -> (Computer, token: String) {
        let session = session(for: link.fingerprint)
        defer { session.finishTasksAndInvalidate() }
        var computer = Computer(
            fingerprint: link.fingerprint, name: link.name, port: link.port,
            addresses: link.addresses, deviceID: "")
        let body: JSON = ["code": .string(link.code), "name": .string(name)]
        var problem = LineError.away
        // The very first connection makes iOS ask whether the app may use the network, and fails
        // while that question is on the screen. So it is tried for as long as reading it takes.
        for round in 0..<12 {
            for base in computer.urls() {
                do {
                    let answer = try await send(session, base, "/api/pair", body, token: nil, patience: 6)
                    computer.deviceID = answer["device_id"].text
                    if !answer["name"].text.isEmpty { computer.name = answer["name"].text }
                    return (computer, answer["token"].text)
                } catch let error as LineError {
                    if case .refused = error { throw error }
                    if error == .unpaired { throw LineError.refused("That code doesn’t work any more. Show a new one on your computer.", code: "", status: 403) }
                    problem = error
                }
            }
            if problem != .notAllowed, round >= 2 { break }
            try await Task.sleep(for: .seconds(1.5))
        }
        throw problem
    }

    // MARK: - Asking

    func ask(_ path: String, _ body: JSON?) async throws -> JSON {
        do {
            return try await Self.send(session, try await reach(), path, body, token: token)
        } catch LineError.away {
            base = nil
            // The address may have changed, and a question can be asked twice. Something that is
            // to be done can't: it may have arrived.
            guard body == nil else { throw LineError.away }
            return try await Self.send(session, try await reach(), path, nil, token: token)
        }
    }

    func picture(_ path: String) async throws -> Data {
        let (data, response) = try await Self.transfer(
            session, Self.request(try await reach(), query("/api/upload", ["path": path]), nil, token: token))
        guard response.statusCode == 200 else { throw LineError.refused("", code: "", status: response.statusCode) }
        return data
    }

    func events(_ path: String, _ body: JSON?) -> AsyncThrowingStream<JSON, any Error> {
        AsyncThrowingStream { stream in
            let work = Task {
                do {
                    try await self.follow(path, body) { stream.yield($0) }
                    stream.finish()
                } catch {
                    stream.finish(throwing: error)
                }
            }
            stream.onTermination = { _ in work.cancel() }
        }
    }

    private func follow(_ path: String, _ body: JSON?, _ tell: @Sendable (JSON) -> Void) async throws {
        var request = Self.request(try await reach(), path, body, token: token)
        // A model can think for minutes without a word. Then this ends, and whoever reads it comes
        // back for the rest: that way a connection that died without a sign is noticed as well.
        request.timeoutInterval = 60
        do {
            let (bytes, response) = try await session.bytes(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200 else {
                var data = Data()
                for try await byte in bytes.prefix(20_000) { data.append(byte) }
                throw Self.refusal(data, status)
            }
            for try await line in bytes.lines where line.hasPrefix("data:") {
                if let event = JSON.parse(String(line.dropFirst(5))) { tell(event) }
            }
        } catch let error as URLError {
            if error.code != .timedOut { base = nil }
            throw Self.meaning(error)
        }
    }

    // MARK: - Finding the computer

    private func reach() async throws -> URL {
        if let base { return base }
        if let search { return try await search.value }
        let task = Task { try await self.find() }
        search = task
        defer { search = nil }
        let found = try await task.value
        base = found
        return found
    }

    /// Every address at once, and the one that answers first. At home that is the Wi-Fi address,
    /// elsewhere the one from Tailscale; a computer that got a new address is found by its name on
    /// the network meanwhile.
    private func find() async throws -> URL {
        let (session, token, computer) = (session, token, computer)
        @Sendable func look(_ url: URL) async -> Result<URL, LineError> {
            do {
                _ = try await Self.send(session, url, "/api/presence", nil, token: token, patience: 8)
                return .success(url)
            } catch { return .failure(error as? LineError ?? .away) }
        }
        return try await withThrowingTaskGroup(of: Result<URL, LineError>.self) { group in
            for url in computer.urls() { group.addTask { await look(url) } }
            group.addTask {
                for place in await Finder.find(computer.networkID) {
                    for url in Computer(fingerprint: computer.fingerprint, name: "", port: place.port,
                                        addresses: [place.address], deviceID: "").urls() {
                        if case .success(let url) = await look(url) { return .success(url) }
                    }
                }
                return .failure(.away)
            }
            var problem = LineError.away
            for try await result in group {
                switch result {
                case .success(let url):
                    group.cancelAll()
                    return url
                case .failure(let error): if error != .away { problem = error }
                }
                if problem == .unpaired { break }
            }
            group.cancelAll()
            throw problem
        }
    }

    // MARK: - HTTP

    private nonisolated static func request(_ base: URL, _ path: String, _ body: JSON?, token: String?) -> URLRequest {
        var request = URLRequest(url: URL(string: path, relativeTo: base) ?? base)
        request.timeoutInterval = 30
        if let token { request.setValue(token, forHTTPHeaderField: "X-Cagentic-Token") }
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = body.data
            if let size = request.httpBody?.count, size > 1_000_000 { request.timeoutInterval = 180 }
        }
        return request
    }

    private nonisolated static func send(
        _ session: URLSession, _ base: URL, _ path: String, _ body: JSON?, token: String?,
        patience: TimeInterval? = nil
    ) async throws -> JSON {
        var request = request(base, path, body, token: token)
        if let patience { request.timeoutInterval = patience }
        let (data, response) = try await transfer(session, request)
        guard response.statusCode == 200 else { throw refusal(data, response.statusCode) }
        let answer = JSON.parse(data) ?? .null
        // Some routes say no with a 200.
        if !answer["error"].text.isEmpty, answer["ok"].flag != true {
            throw LineError.refused(answer["error"].text, code: answer["code"].text, status: 200)
        }
        return answer
    }

    private nonisolated static func transfer(
        _ session: URLSession, _ request: URLRequest
    ) async throws -> (Data, HTTPURLResponse) {
        do {
            let (data, response) = try await session.data(for: request)
            guard let response = response as? HTTPURLResponse else { throw LineError.away }
            return (data, response)
        } catch let error as URLError { throw meaning(error) }
    }

    private nonisolated static func refusal(_ data: Data, _ status: Int) -> LineError {
        if status == 401 || status == 403 { return .unpaired }
        let answer = JSON.parse(data) ?? .null
        return .refused(answer["error"].text, code: answer["code"].text, status: status)
    }

    private nonisolated static func meaning(_ error: URLError) -> any Error {
        // "Cancelled" is also what a refused certificate comes back as, and nobody took that back.
        if error.code == .cancelled { return Task.isCancelled ? CancellationError() : LineError.away }
        // What iOS answers while the question about the local network is open, or after a "no".
        if error.code == .notConnectedToInternet || "\(error.userInfo)".contains("Local network prohibited") {
            return LineError.notAllowed
        }
        return LineError.away
    }
}

/// Accepts one certificate and no other.
private nonisolated final class Pinned: NSObject, URLSessionDelegate {
    private let fingerprint: String
    init(_ fingerprint: String) { self.fingerprint = fingerprint }

    func urlSession(
        _ session: URLSession, didReceive challenge: URLAuthenticationChallenge
    ) async -> (URLSession.AuthChallengeDisposition, URLCredential?) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              let shown = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first
        else { return (.cancelAuthenticationChallenge, nil) }
        let digest = SHA256.hash(data: SecCertificateCopyData(shown) as Data)
        guard digest.map({ String(format: "%02x", $0) }).joined() == fingerprint else {
            return (.cancelAuthenticationChallenge, nil)
        }
        return (.useCredential, URLCredential(trust: trust))
    }
}
