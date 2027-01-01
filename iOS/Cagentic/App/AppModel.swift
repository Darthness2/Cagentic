import Foundation
import Observation
import SwiftUI

/// Which computers this phone is paired with, and the one it looks at.
@Observable
final class AppModel {
    private(set) var computers: [Computer]
    private(set) var home: Home?
    private(set) var current: Computer?
    /// A link that was opened from outside. It is asked about before anything happens.
    var offered: PairingLink?
    var problem: String?

    /// Companies the person has agreed to send messages to.
    private(set) var agreed: Set<String>

    @ObservationIgnored private let store: UserDefaults

    init(store: UserDefaults = .standard) {
        self.store = store
        #if DEBUG
        if ProcessInfo.processInfo.arguments.contains("-fresh") {
            store.removePersistentDomain(forName: Bundle.main.bundleIdentifier ?? "")
            Keychain.deleteAll()
        }
        #endif
        if !store.bool(forKey: "started") {
            Keychain.deleteAll()
            store.set(true, forKey: "started")
        }
        computers = store.data(forKey: "computers").flatMap { try? JSONDecoder().decode([Computer].self, from: $0) } ?? []
        agreed = Set(store.stringArray(forKey: "agreed") ?? [])
        if store.bool(forKey: "demo") {
            startDemo()
        } else if let last = computers.first(where: { $0.id == store.string(forKey: "current") }) ?? computers.first {
            open(last)
        }
        #if DEBUG
        if let link = ProcessInfo.processInfo.environment["CAGENTIC_LINK"], computers.isEmpty {
            offered = try? PairingLink(link)
        }
        #endif
    }

    var name: String { home?.isDemo == true ? "Demo" : current?.name ?? "Cagentic" }

    func open(_ computer: Computer) {
        guard let token = Keychain.token(for: computer.id) else {
            forget(computer)
            return
        }
        current = computer
        let home = Home(line: SecureLine(computer, token: token))
        home.agreed = agreed
        self.home = home
        store.set(computer.id, forKey: "current")
        store.set(false, forKey: "demo")
    }

    func startDemo() {
        current = nil
        home = Home(line: DemoLine(), isDemo: true)
        store.set(true, forKey: "demo")
    }

    func endDemo() {
        store.set(false, forKey: "demo")
        home = nil
        if let first = computers.first { open(first) }
    }

    func pair(_ link: PairingLink) async throws {
        let (computer, token) = try await SecureLine.pair(link, as: UIDevice.current.name)
        try Keychain.save(token, for: computer.id)
        computers.removeAll { $0.id == computer.id }
        computers.append(computer)
        save()
        open(computer)
    }

    /// Takes the computer off this phone, and this phone off the computer if it can be reached.
    func remove(_ computer: Computer) {
        if let token = Keychain.token(for: computer.id), !computer.deviceID.isEmpty {
            let line = SecureLine(computer, token: token)
            Task { _ = try? await line.ask("/api/devices/remove", ["id": .string(computer.deviceID)]) }
        }
        forget(computer)
    }

    private func forget(_ computer: Computer) {
        Keychain.delete(computer.id)
        computers.removeAll { $0.id == computer.id }
        save()
        if current?.id == computer.id {
            current = nil
            home = nil
            if let next = computers.first { open(next) }
        }
    }

    private func save() {
        store.set(try? JSONEncoder().encode(computers), forKey: "computers")
    }

    func opened(_ url: URL) {
        do { offered = try PairingLink(url.absoluteString) } catch { problem = Self.words(error) }
    }

    func agree(to company: String) {
        agreed.insert(company)
        home?.agreed = agreed
        store.set(agreed.sorted(), forKey: "agreed")
    }

    static func words(_ error: any Error) -> String {
        switch error as? PairingLink.Problem {
        case .notOurs: "This isn’t a code from Cagentic. On your computer, open Settings > Devices and choose Show QR code."
        case .newer: "This code is from a newer Cagentic. Update this app first."
        case .incomplete: "This code is damaged. Show a new one on your computer."
        case nil: LineError.words(error)
        }
    }
}
