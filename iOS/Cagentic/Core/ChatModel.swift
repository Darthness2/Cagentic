import Foundation
import Observation

/// Deep research is a message that begins with "/research", as on the computer's own page.
enum Research {
    /// What is asked in it, nil where a message is none.
    static func question(in text: String) -> String? {
        guard let start = text.firstMatch(of: /^\s*\/research(\s+|$)/.ignoresCase()) else { return nil }
        return String(text[start.range.upperBound...])
    }

    static func toggled(_ text: String) -> String { question(in: text) ?? "/research " + text }
}

/// One chat on the screen, and the way to its reply.
@Observable
final class ChatModel: Identifiable {
    nonisolated let id: String
    @ObservationIgnored unowned let home: Home
    var transcript = Transcript()
    /// What answers here. A chat that began on this phone goes by the default until one is chosen,
    /// which may be known only after the chat is on the screen.
    var model: String {
        get { chosen.isEmpty && beganHere ? home.defaultModel : chosen }
        set { chosen = newValue }
    }
    private var chosen = ""
    @ObservationIgnored private let beganHere: Bool
    var draft = ""
    var files: [Attachment] = []
    private(set) var isNew: Bool
    private(set) var isLoading = false
    private(set) var hasLoaded: Bool
    /// Why the chat can't be shown.
    private(set) var loadProblem: LineError?
    /// Something to tell in an alert.
    var problem: String?
    private(set) var isGone = false
    @ObservationIgnored private var reading: Task<Void, Never>?
    @ObservationIgnored private let patience: Double

    /// *patience* is the first pause before a lost connection is tried again, in seconds.
    init(id: String, home: Home, isNew: Bool, patience: Double = 1) {
        self.id = id
        self.home = home
        self.isNew = isNew
        self.patience = patience
        hasLoaded = isNew
        beganHere = isNew
    }

    var canSend: Bool {
        !transcript.isAnswering
            && (!draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !files.isEmpty)
    }

    // MARK: - Opening

    func load() async {
        guard !isNew, !isLoading, reading == nil else { return }
        isLoading = true
        defer { isLoading = false }
        do {
            let current = try await home.load(id)
            guard reading == nil else { return }
            show(current)
            loadProblem = nil
            hasLoaded = true
        } catch let error as LineError {
            if case .refused(_, "gone", _) = error { isGone = true }
            loadProblem = error
        } catch {}
    }

    private func show(_ current: JSON) {
        transcript = Transcript(saved: current)
        model = current["model"].text
        let reply = current["reply"]["id"].text
        if !reply.isEmpty {
            transcript.join(reply: reply)
            follow(rejoin(), nil)
        }
    }

    func comeBack() {
        if reading == nil { Task { await load() } }
    }

    func leave() {
        reading?.cancel()
        reading = nil
    }

    // MARK: - Sending

    /// A company that would get this message, and that the person hasn't agreed to yet.
    struct Asking { var company: String; var goOn: () -> Void }
    var asking: Asking?

    /// Every way a message goes out passes here: typed, edited, answered again or a button in a card.
    private func once(agreed work: @escaping () -> Void) {
        if let company = Model.company(model), !home.agreed.contains(company) {
            asking = Asking(company: company, goOn: work)
        } else {
            work()
        }
    }

    func send() {
        guard canSend else { return }
        once { [self] in
            put(draft.trimmingCharacters(in: .whitespacesAndNewlines), files)
            draft = ""
            files = []
        }
    }

    /// A message that isn't typed: a button in a card, an idea in a new chat.
    func say(_ text: String) { once { [self] in put(text, []) } }

    private func put(_ text: String, _ files: [Attachment]) {
        guard !transcript.isAnswering else { return }
        let reply = UUID().uuidString.lowercased()
        let message = ([text] + [files.map(\.mention).joined(separator: " ")]).filter { !$0.isEmpty }
            .joined(separator: "\n\n")
        transcript.begin(reply: reply, question: text, attachments: files)
        follow("/api/chat", [
            "message": .string(message), "reply": .string(reply), "chat": .string(id),
            "empty": .bool(isNew),
        ]) { [weak self] in
            // It was not taken, so it goes back to where it was written.
            guard let self else { return }
            transcript.takeBack()
            if draft.isEmpty { draft = text }
            self.files = files + self.files
        }
    }

    func edit(_ turn: Turn, to text: String) { once { [self] in replace(turn, text) } }

    private func replace(_ turn: Turn, _ text: String) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty || !turn.attachments.isEmpty else { return }
        let before = transcript
        let reply = UUID().uuidString.lowercased()
        let message = ([text] + [turn.attachments.map(\.mention).joined(separator: " ")])
            .filter { !$0.isEmpty }.joined(separator: "\n\n")
        transcript.beginAgain(at: turn.id, reply: reply, question: text)
        follow("/api/chat/edit", [
            "id": .string(turn.id), "message": .string(message), "reply": .string(reply), "chat": .string(id),
        ]) { [weak self] in self?.transcript = before }
    }

    func regenerate(_ turn: Turn) { edit(turn, to: turn.question) }

    func stop() {
        let reply = transcript.replyID
        guard !reply.isEmpty else { return }
        Task {
            do { _ = try await home.line.ask("/api/abort", ["chat": .string(id), "reply": .string(reply)]) }
            catch { problem = LineError.words(error) }
        }
    }

    // MARK: - Reading a reply

    private func rejoin() -> String {
        query("/api/chat/events", [
            "chat": id, "reply": transcript.replyID, "after": String(transcript.lastEvent),
        ])
    }

    private func follow(_ path: String, _ body: JSON?, refused: @escaping () -> Void = {}) {
        reading?.cancel()
        reading = Task { [weak self] in
            await self?.read(path, body, refused: refused)
            guard !Task.isCancelled else { return }
            self?.reading = nil
            await self?.home.refresh()
        }
    }

    private func read(_ path: String, _ body: JSON?, refused: () -> Void) async {
        var (path, body) = (path, body)
        var misses = 0
        while !Task.isCancelled {
            do {
                for try await event in await home.line.events(path, body) {
                    if misses > 0 || home.status != .ready { home.reached() }
                    misses = 0
                    isNew = false
                    let named = transcript.title
                    let over = transcript.read(event)
                    if transcript.title != named { home.title(of: id, is: transcript.title) }
                    if over { return }
                }
                if Task.isCancelled { return }
                misses += 1
            } catch let error as LineError {
                if case .refused(let text, let code, _) = error {
                    if body == nil || code == "sent" {
                        // The reply is over, and its events are gone with it. The chat has it.
                        await readSaved()
                    } else {
                        refused()
                        problem = text.isEmpty ? error.words : text
                    }
                    return
                }
                if error == .unpaired {
                    home.noticed(error)
                    if transcript.lastEvent == 0, body != nil { refused() } else { transcript.lose(error.words) }
                    return
                }
                misses += 1
                if misses > 2 { home.noticed(error) }
                // Nothing of it has come: most likely the message never went out.
                if transcript.lastEvent == 0, body != nil, misses > 3 {
                    refused()
                    problem = error.words
                    return
                }
            } catch {
                if Task.isCancelled { return }
                misses += 1
            }
            if misses > 40 {
                transcript.lose("The connection to your computer was lost. The reply goes on there.")
                return
            }
            // The same message under the same name is answered once, however often it is sent. An
            // edit isn't, so that one is only asked for.
            if transcript.lastEvent > 0 || path.hasPrefix("/api/chat/edit") { (path, body) = (rejoin(), nil) }
            if misses > 1 {
                transcript.wait = .reconnecting
                try? await Task.sleep(for: .seconds(min(Double(misses) * patience, 5)))
            }
        }
    }

    private func readSaved() async {
        do {
            let current = try await home.load(id)
            transcript = Transcript(saved: current)
            model = current["model"].text
        } catch {
            transcript.lose("The reply couldn’t be read to its end. Open the chat again to see it.")
        }
    }

    // MARK: - Answers the model waits for

    func decide(_ approval: Approval, _ answer: String) {
        transcript.approval = nil
        var body: JSON = ["id": .string(approval.id), "answer": .string(answer)]
        if answer == "rule" { body = ["id": .string(approval.id), "answer": "rule", "rule": .string(approval.rule)] }
        Task {
            do { _ = try await home.line.ask("/api/permission", body) } catch {
                // Back on the screen, unless it has been answered elsewhere.
                if case .refused? = error as? LineError {} else if transcript.isAnswering { transcript.approval = approval }
                problem = LineError.words(error)
            }
        }
    }

    func answer(_ question: Question, _ text: String) {
        transcript.answerQuestion(question.id, text)
        Task {
            do {
                _ = try await home.line.ask("/api/answer", ["id": .string(question.id), "answer": .string(text)])
            } catch { problem = LineError.words(error) }
        }
    }

    // MARK: - The rest

    func show(version: Int, of turn: Turn) async {
        do {
            let current = try await home.line.ask("/api/chat/version", [
                "id": .string(turn.id), "version": .number(Double(version)), "chat": .string(id),
            ])
            if reading == nil { transcript = Transcript(saved: current) }
        } catch { problem = LineError.words(error) }
    }

    func undo(_ step: Step) async {
        do {
            let answer = try await home.line.ask("/api/files/undo", ["edit": .string(step.edit), "chat": .string(id)])
            transcript.markUndone(edit: step.edit, outcome: answer["gone"].isOn ? "Deleted again" : "Undone")
        } catch { problem = LineError.words(error) }
    }

    func choose(_ spec: String) async {
        let before = model
        model = spec
        do {
            let answer = try await home.line.ask("/api/model", [
                "model": .string(spec), "chat": .string(id), "empty": .bool(isNew),
            ])
            model = answer["model"].text.isEmpty ? spec : answer["model"].text
            home.defaultModel = model
        } catch {
            model = before
            problem = LineError.words(error)
        }
    }

    func upload(_ name: String, _ data: Data) async throws -> Attachment {
        let answer = try await home.line.ask("/api/upload", [
            "name": .string(name), "data": .string(data.base64EncodedString()), "chat": .string(id),
            "empty": .bool(isNew),
        ])
        return Attachment(path: answer["path"].text, name: name, size: answer["size"].int, kind: answer["kind"].text)
    }
}
