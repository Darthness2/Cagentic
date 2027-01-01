import Foundation
import Testing
@testable import Cagentic

struct PairingTests {
    private let key = String(repeating: "ab", count: 32)
    private func link(_ rest: String) -> String { "cagentic://pair?\(rest)" }

    @Test func theLinkInTheQRCode() throws {
        let read = try PairingLink(link("v=1&n=Work%20PC&c=123456&k=\(key)&p=8743&a=192.168.1.5&a=100.110.10.26"))
        #expect(read.name == "Work PC")
        #expect(read.addresses == ["192.168.1.5", "100.110.10.26"])
        #expect(read.port == 8743)
    }

    @Test func onlyPrivateAddressesAreTaken() throws {
        #expect(throws: PairingLink.Problem.incomplete) {
            try PairingLink(link("v=1&c=123456&k=\(key)&p=8743&a=8.8.8.8&a=evil.example"))
        }
        for good in ["10.0.0.1", "172.20.1.1", "192.168.0.2", "100.64.0.1", "127.0.0.1"] {
            #expect(PairingLink.isPrivate(good))
        }
        for bad in ["172.32.0.1", "100.128.0.1", "1.2.3", "192.168.0.256", "192.168.0.1.nip.io"] {
            #expect(!PairingLink.isPrivate(bad))
        }
    }

    @Test func otherCodesAreRefused() {
        #expect(throws: PairingLink.Problem.notOurs) { try PairingLink("https://example.com") }
        #expect(throws: PairingLink.Problem.newer) { try PairingLink(link("v=2")) }
        #expect(throws: PairingLink.Problem.incomplete) {
            try PairingLink(link("v=1&c=12345&k=\(key)&p=8743&a=10.0.0.1"))
        }
    }

    @Test func aFoundAddressIsTriedFirstAndOnce() {
        let computer = Computer(fingerprint: key, name: "PC", port: 8743, addresses: ["10.0.0.1"], deviceID: "d")
        let urls = computer.urls(found: [("10.0.0.7", 8744), ("10.0.0.1", 8743)]).map(\.absoluteString)
        #expect(urls == ["https://10.0.0.7:8744", "https://10.0.0.1:8743"])
        #expect(computer.networkID.count == 16)
    }
}
