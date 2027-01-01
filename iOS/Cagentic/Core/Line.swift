import Foundation

/// The way to a Cagentic: a paired computer, or the demo inside this app. Everything above it asks
/// the same questions and can't tell the two apart.
nonisolated protocol Line: Sendable {
    func ask(_ path: String, _ body: JSON?) async throws -> JSON
    func events(_ path: String, _ body: JSON?) async -> AsyncThrowingStream<JSON, any Error>
    func picture(_ path: String) async throws -> Data
}

nonisolated extension Line {
    func ask(_ path: String) async throws -> JSON { try await ask(path, nil) }
}

nonisolated enum LineError: Error, Equatable {
    /// No way to the computer at the moment.
    case away
    /// The iPhone doesn't let this app use the local network.
    case notAllowed
    /// This phone was removed there.
    case unpaired
    /// It was reached and said no, in its own words.
    case refused(String, code: String, status: Int)

    var words: String {
        switch self {
        case .away: "Your computer can’t be reached."
        case .notAllowed: "Cagentic isn’t allowed to use your network."
        case .unpaired: "This iPhone is no longer paired with the computer."
        case .refused(let text, _, _): text.isEmpty ? "That didn’t work. Try again." : text
        }
    }

    static func words(_ error: any Error) -> String {
        (error as? LineError)?.words ?? "That didn’t work. Try again."
    }
}

nonisolated func query(_ path: String, _ items: [String: String]) -> String {
    var parts = URLComponents()
    parts.queryItems = items.sorted { $0.key < $1.key }.map { URLQueryItem(name: $0.key, value: $0.value) }
    // "+" means a space on the other side, and URLComponents leaves it as it is.
    return path + "?" + (parts.percentEncodedQuery ?? "").replacingOccurrences(of: "+", with: "%2B")
}
