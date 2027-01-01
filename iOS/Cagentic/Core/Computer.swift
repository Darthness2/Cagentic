import Foundation

/// A computer with Cagentic that this phone is paired with.
///
/// `fingerprint` is the SHA-256 of its certificate, from the QR code. It is what the computer is
/// known by, and the only thing that is trusted: its name and addresses can change.
nonisolated struct Computer: Codable, Identifiable, Equatable, Sendable {
    var fingerprint: String
    var name: String
    var port: Int
    /// At home first, then from anywhere (Tailscale).
    var addresses: [String]
    var deviceID: String

    var id: String { fingerprint }

    /// What it calls itself on the network, see `phone_app.py`.
    var networkID: String { String(fingerprint.prefix(16)) }

    func urls(found: [(address: String, port: Int)] = []) -> [URL] {
        var seen = Set<String>()
        return (found + addresses.map { ($0, port) }).compactMap { address, port in
            let host = address.contains(":") && !address.hasPrefix("[") ? "[\(address)]" : address
            guard seen.insert("\(host):\(port)").inserted else { return nil }
            return URL(string: "https://\(host):\(port)")
        }
    }
}

/// What the QR code in Settings > Devices says: `cagentic://pair?v=1&n=…&c=…&k=…&p=…&a=…&a=…`.
nonisolated struct PairingLink: Equatable, Sendable {
    var name: String
    var code: String
    var fingerprint: String
    var port: Int
    var addresses: [String]

    enum Problem: Error, Equatable { case notOurs, newer, incomplete }

    init(_ text: String) throws {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parts = URLComponents(string: text), parts.scheme?.lowercased() == "cagentic",
              parts.host == "pair"
        else { throw Problem.notOurs }
        let items = parts.queryItems ?? []
        func one(_ key: String) -> String { items.first { $0.name == key }?.value ?? "" }
        guard one("v") == "1" else { throw Problem.newer }
        name = one("n").isEmpty ? "Computer" : one("n")
        code = one("c")
        fingerprint = one("k").lowercased()
        port = Int(one("p")) ?? 0
        addresses = items.filter { $0.name == "a" }.compactMap(\.value).filter(Self.isPrivate)
        guard code.count == 6, code.allSatisfy(\.isNumber), fingerprint.count == 64,
              fingerprint.allSatisfy(\.isHexDigit), (1...65535).contains(port), !addresses.isEmpty
        else { throw Problem.incomplete }
    }

    /// Only addresses in a home network or in Tailscale's range. A link that somebody else made
    /// must not send this phone to a server on the internet.
    static func isPrivate(_ address: String) -> Bool {
        let parts = address.split(separator: ".", omittingEmptySubsequences: false).map { Int($0) }
        guard parts.count == 4, parts.allSatisfy({ $0.map { (0...255).contains($0) } ?? false })
        else { return false }
        switch (parts[0]!, parts[1]!) {
        case (10, _), (127, _), (192, 168), (169, 254), (172, 16...31), (100, 64...127): return true
        default: return false
        }
    }
}
