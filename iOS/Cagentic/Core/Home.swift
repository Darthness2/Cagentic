import Foundation
import Observation

/// One Cagentic as this app knows it: its chats, its models, and whether it can be reached.
@Observable
final class Home {
    enum Status: Equatable { case connecting, ready, trouble(LineError) }

    let line: any Line
    let isDemo: Bool
    private(set) var status = Status.connecting
    private(set) var chats: [ChatRow] = []
    private(set) var hasLoaded = false
    private(set) var projects: [String: String] = [:]
    private(set) var models = ModelList()
    private(set) var memory = Memory()
    private(set) var version = ""
    /// Companies the person has agreed to send messages to (`AppModel` keeps them).
    var agreed: Set<String> = []
    /// What a new chat starts with.
    var defaultModel = ""
    var effort = "medium"
    @ObservationIgnored private var open: [String: ChatModel] = [:]

    init(line: any Line, isDemo: Bool = false) {
        self.line = line
        self.isDemo = isDemo
    }

    // MARK: - Chats

    func chat(_ id: String) -> ChatModel {
        if let known = open[id] { return known }
        let chat = ChatModel(id: id, home: self, isNew: false)
        open[id] = chat
        return chat
    }

    func newChat() -> ChatModel {
        // One that nothing was said in yet is as new as another.
        if let empty = open.values.first(where: { $0.isNew && $0.transcript.turns.isEmpty }) { return empty }
        let id = (0..<12).map { _ in String("0123456789abcdef".randomElement()!) }.joined()
        let chat = ChatModel(id: id, home: self, isNew: true)
        open[id] = chat
        return chat
    }

    func refresh() async {
        await take { try await self.line.ask("/api/bootstrap") }
    }

    /// Reads a chat, and the list with it: the computer sends both.
    func load(_ id: String) async throws -> JSON {
        do {
            let answer = try await line.ask(query("/api/bootstrap", ["chat": id]))
            read(answer)
            guard answer["current"]["id"].text == id else {
                throw LineError.refused("This chat was deleted.", code: "gone", status: 404)
            }
            return answer["current"]
        } catch {
            noticed(error)
            throw error
        }
    }

    private func take(_ ask: () async throws -> JSON) async {
        do { read(try await ask()) } catch { noticed(error) }
    }

    private func read(_ answer: JSON) {
        chats = answer["chats"].list.map(ChatRow.init).sorted { $0.updated > $1.updated }
        projects = Dictionary(answer["projects"].list.map { ($0["id"].text, $0["name"].text) }) { $1 }
        version = answer["version"].text
        defaultModel = answer["settings"]["default_model"].text
        effort = answer["effort"].text
        hasLoaded = true
        status = .ready
    }

    func noticed(_ error: any Error) {
        guard let error = error as? LineError else { return }
        if case .refused = error { return }  // it was there to say no
        status = .trouble(error)
    }

    func reached() { if status != .ready { status = .ready } }

    /// Who is being answered and who waits for the person, asked every few seconds.
    func lookAtMarks() async {
        do {
            let marks = try await line.ask("/api/chats/marks")["marks"].fields
            let known = Dictionary(uniqueKeysWithValues: chats.map { ($0.id, $0.mark) })
            let changed = known.contains { id, mark in (marks[id]?.text ?? "") != mark.rawValue }
                || marks.keys.contains { known[$0] == nil }
            if changed || status != .ready { await refresh() }
        } catch { noticed(error) }
    }

    func title(of id: String, is title: String) {
        if let index = chats.firstIndex(where: { $0.id == id }) { chats[index].title = title }
    }

    func rename(_ id: String, to title: String) async throws {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        _ = try await line.ask("/api/chats/rename", ["id": .string(id), "title": .string(title)])
        self.title(of: id, is: title)
        open[id]?.transcript.title = title
    }

    func delete(_ id: String) async throws {
        _ = try await line.ask("/api/chats/delete", ["id": .string(id)])
        chats.removeAll { $0.id == id }
        open[id]?.leave()
        open[id] = nil
    }

    struct Hit: Identifiable, Equatable { var id: String; var title: String; var snippet: String }

    func search(_ words: String) async throws -> [Hit] {
        try await line.ask("/api/chats/search", ["query": .string(words)])["results"].list.map {
            Hit(id: $0["id"].text, title: ChatRow.shown($0["title"].text), snippet: $0["snippet"].text)
        }
    }

    // MARK: - Models

    func loadModels() async {
        do {
            models = ModelList(try await line.ask("/api/models/catalog"))
            if !models.effort.isEmpty { effort = models.effort }
            await lookAtMemory()
        } catch { noticed(error) }
    }

    func lookAtMemory() async {
        if let answer = try? await line.ask("/api/models/loaded") { memory = Memory(answer) }
    }

    func setEffort(_ level: String) async throws {
        let before = effort
        effort = level
        do { _ = try await line.ask("/api/effort", ["effort": .string(level)]) } catch {
            effort = before
            throw error
        }
    }

    func bringIn(_ spec: String, _ wanted: Bool) async throws {
        _ = try await line.ask(wanted ? "/api/models/load" : "/api/models/unload", ["model": .string(spec)])
        await lookAtMemory()
    }

    /// The app is in front again. What was being read has most likely been cut off.
    func comeBack() {
        for chat in open.values { chat.comeBack() }
    }
}
