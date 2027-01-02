import Foundation
import Network

/// Looks for a paired computer on this network by the name it gives itself there (`discovery.py`).
///
/// The name is public and proves nothing. Whoever answers still has to show the right certificate.
nonisolated enum Finder {
    struct Place: Sendable { var address: String; var port: Int }

    static func find(_ networkID: String, patience: Duration = .seconds(4)) async -> [Place] {
        for endpoint in await browse(networkID, patience) {
            if let place = await resolve(endpoint) { return [place] }
        }
        return []
    }

    private static func browse(_ networkID: String, _ patience: Duration) async -> [NWEndpoint] {
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: "_cagentic._tcp", domain: nil), using: .tcp)
        let found = AsyncStream<[NWEndpoint]> { stream in
            browser.browseResultsChangedHandler = { results, _ in
                let ours = results.filter { result in
                    guard case .bonjour(let record) = result.metadata else { return false }
                    return record["id"] == networkID
                }
                if !ours.isEmpty {
                    stream.yield(ours.map(\.endpoint))
                    stream.finish()
                }
            }
            browser.stateUpdateHandler = { state in
                if case .failed = state { stream.finish() }
            }
            browser.start(queue: .global(qos: .userInitiated))
            let limit = Task {
                try? await Task.sleep(for: patience)
                stream.finish()
            }
            stream.onTermination = { _ in limit.cancel() }
        }
        defer { browser.cancel() }
        for await endpoints in found { return endpoints }
        return []
    }

    /// A name on the network has no address until something connects to it.
    private static func resolve(_ endpoint: NWEndpoint) async -> Place? {
        let parameters = NWParameters.tcp
        if let ip = parameters.defaultProtocolStack.internetProtocol as? NWProtocolIP.Options {
            ip.version = .v4  // the computer listens there
        }
        let connection = NWConnection(to: endpoint, using: parameters)
        let places = AsyncStream<Place?> { stream in
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if case .hostPort(.ipv4(let address), let port) = connection.currentPath?.remoteEndpoint {
                        let text = "\(address)".split(separator: "%").first.map(String.init) ?? ""
                        stream.yield(Place(address: text, port: Int(port.rawValue)))
                    }
                    stream.finish()
                case .failed, .cancelled: stream.finish()
                default: break
                }
            }
            connection.start(queue: .global(qos: .userInitiated))
            let limit = Task {
                try? await Task.sleep(for: .seconds(4))
                stream.finish()
            }
            stream.onTermination = { _ in limit.cancel() }
        }
        defer { connection.cancel() }
        for await place in places { return place }
        return nil
    }
}
