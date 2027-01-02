#if os(iOS)  // `Core` and the other tests also build on Linux, where there is no SecureLine
import Foundation
import Testing
@testable import Cagentic

private nonisolated let link = try? PairingLink(ProcessInfo.processInfo.environment["CAGENTIC_LINK"] ?? "")

/// Against the real gateway that `iOS/tests/gateway.py` started, at each of its addresses.
@Suite(.enabled(if: link != nil))
struct SecureLineTests {
    private func computer(_ address: String, _ fingerprint: String) -> Computer {
        Computer(fingerprint: fingerprint, name: "Mac", port: link!.port, addresses: [address], deviceID: "")
    }

    @Test(arguments: link?.addresses ?? [])
    func aStrangerIsAnsweredAndTurnedAway(address: String) async {
        // To be told "not paired" the connection has to work: iOS let it through, and the
        // certificate was the one from the code.
        let line = SecureLine(computer(address, link!.fingerprint), token: "wrong")
        await #expect(throws: LineError.unpaired) { try await line.ask("/api/bootstrap") }
    }

    @Test(arguments: link?.addresses ?? [])
    func anotherCertificateIsRefused(address: String) async {
        let line = SecureLine(computer(address, String(repeating: "0", count: 64)), token: "wrong")
        await #expect(throws: LineError.away) { try await line.ask("/api/bootstrap") }
    }
}
#endif
