import Foundation

/// A chat as the list shows it.
nonisolated struct ChatRow: Identifiable, Equatable, Sendable {
    enum Mark: String, Sendable { case none = "", answering, waiting, new, helping }

    var id: String
    var title: String
    var updated: Date
    var projectID: String
    var mark: Mark

    init(_ json: JSON) {
        id = json["id"].text
        title = Self.shown(json["title"].text)
        updated = Date(timeIntervalSince1970: json["updated_at"].double ?? 0)
        projectID = json["project_id"].text
        mark = Mark(rawValue: json["mark"].text) ?? .none
    }

    static func shown(_ title: String) -> String {
        title.isEmpty || title == "untitled" ? "New chat" : title
    }
}

nonisolated struct Attachment: Identifiable, Equatable, Sendable {
    var path: String
    var name: String
    var size: Int
    var kind: String
    var id: String { path }
    var isPicture: Bool { kind == "image" }

    init(path: String, name: String, size: Int, kind: String) {
        (self.path, self.name, self.size, self.kind) = (path, name, size, kind)
    }

    init(_ json: JSON) {
        path = json["path"].text
        name = json["name"].text
        size = json["size"].int
        kind = json["kind"].text
    }

    /// How a message names the file, so the computer reads it with the message.
    var mention: String {
        let plain = path.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "~./\\-_".contains($0)) }
        return plain ? "@" + path : "@\"\(path)\""
    }
}

/// "2 of 3" with its two arrows, under a question or a reply.
nonisolated struct Versions: Equatable, Sendable {
    var number: Int
    var total: Int
    var back: Int?
    var on: Int?

    init?(_ json: JSON) {
        guard json["of"].int > 1 else { return nil }
        number = json["n"].int
        total = json["of"].int
        back = json["back"].double.map { Int($0) }
        on = json["on"].double.map { Int($0) }
    }
}

nonisolated struct Ending: Equatable, Sendable {
    enum How: String, Sendable { case stopped, failed, cut }
    var how: How
    var text: String
    var code: String

    init(how: How, text: String, code: String = "") {
        (self.how, self.text, self.code) = (how, text, code)
    }

    init?(_ json: JSON) {
        guard !json["text"].text.isEmpty else { return nil }
        how = How(rawValue: json["how"].text) ?? .cut
        text = json["text"].text
        code = json["code"].text
    }
}

/// One thing the model did: read a file, ran a command.
nonisolated struct Step: Identifiable, Equatable, Sendable {
    enum State: Sendable { case running, done, failed, stopped }

    var id: String
    var name: String
    var title: String
    var about: String
    var outcome: String
    var state: State
    var detail: String
    /// What to send to take a file change back.
    var edit: String
    var progress = ""

    init(call json: JSON) {
        id = json["id"].text
        name = json["name"].text
        title = [json["doing"].text, json["label"].text, name].first { !$0.isEmpty } ?? ""
        about = json["summary"].text
        outcome = ""
        state = .running
        detail = ""
        edit = ""
    }

    init(saved json: JSON, id: String) {
        self.init(call: json)
        self.id = id
        finish(json)
    }

    mutating func finish(_ json: JSON) {
        let ok = json["ok"].flag
        let went = json["went"].text
        state = ok == nil || went == "unrun" ? .stopped : ok == true && (went.isEmpty || went == "ok") ? .done : .failed
        let names = [ok == nil ? json["ask"].text : json["step"].text, json["label"].text, name]
        title = names.first { !$0.isEmpty } ?? title
        outcome = ok == nil ? "Stopped" : json["outcome"].text
        detail = Self.readable(json["body"])
        edit = json["edit"].text
        progress = ""
    }

    /// The command and what it printed, the change, or what was read.
    private static func readable(_ body: JSON) -> String {
        ["command", "diff", "text", "note"].map { body[$0].text }.filter { !$0.isEmpty }
            .joined(separator: "\n\n")
    }
}

/// What the model asks before it acts.
nonisolated struct Approval: Identifiable, Equatable, Sendable {
    var id: String
    var title: String
    var file: String
    var folder: String
    var summary: String
    var diff: String
    var request: String
    var plan: String
    var warnings: [String]
    var facts: [String]
    var rule: String
    var ruleLabel: String
    var anyLabel: String
    var onlyOnce: Bool

    init(_ json: JSON) {
        id = json["id"].text
        let label = json["label"].text
        title = json["title"].text.isEmpty ? (label.isEmpty ? "Allow this?" : label + "?") : json["title"].text
        file = json["file"].text
        folder = json["folder"].text
        summary = json["summary"].text
        diff = json["diff"].text
        request = json["request"].text
        plan = json["plan"].text
        facts = []
        warnings = []
        let confined = json["sandbox"].text
        if !confined.isEmpty { json["unconfined"].isOn ? warnings.append(confined) : facts.append(confined) }
        if json["network"].isOn { warnings.append("It asks for the internet.") }
        if !json["note"].text.isEmpty { warnings.append(json["note"].text) }
        rule = json["rule"].text
        ruleLabel = json["rule_label"].text
        anyLabel = json["any_label"].text
        onlyOnce = json["once"].isOn
    }

    /// "+" and "-" lines without the header that says the file's name again.
    var change: [String] {
        diff.components(separatedBy: "\n").filter { line in
            !line.hasPrefix("--- ") && !line.hasPrefix("+++ ") && !line.hasPrefix("@@")
        }
        .dropFirst(diff.hasPrefix("  ") ? 1 : 0).map { $0 }
    }
}

nonisolated struct Question: Identifiable, Equatable, Sendable {
    static let skipped = "The user skipped this question. Go on without an answer."
    var id: String
    var text: String
    var options: [String]
    var answer: String?

    var answerShown: String { answer == Self.skipped ? "Skipped" : answer ?? "" }
}

/// A piece of a reply, in the order it came.
nonisolated struct Part: Identifiable, Equatable, Sendable {
    enum Content: Equatable, Sendable {
        case thinking(String, milliseconds: Int)
        case text(String)
        case step(Step)
        case card(Card)
        case question(Question)
        case plan(String, approved: Bool?)
        case note(String)
    }

    var id: String
    var content: Content
}

nonisolated struct Stats: Equatable, Sendable {
    var model: String
    var seconds: Double
    var tokensPerSecond: Double?

    init?(_ json: JSON) {
        guard !json["model"].text.isEmpty else { return nil }
        model = json["model"].text
        seconds = json["seconds"].double ?? 0
        let wrote = json["output"].double ?? 0
        let writing = (json["write_ms"].double ?? 0) / 1000
        tokensPerSecond = wrote >= 20 && writing >= 0.2 ? wrote / writing : nil
    }
}

/// A question of the person's and everything that came of it.
nonisolated struct Turn: Identifiable, Equatable, Sendable {
    var id: String
    /// Empty when the computer spoke first, about something that ended in the background.
    var question: String
    var attachments: [Attachment]
    var parts: [Part]
    var ending: Ending?
    var stats: Stats?
    var questionVersions: Versions?
    var answerVersions: Versions?
    var summaryAbove = false

    init(id: String, question: String, attachments: [Attachment] = []) {
        self.id = id
        self.question = question
        self.attachments = attachments
        parts = []
    }

    /// What Copy takes: the words of the reply, without reasoning and steps.
    var answer: String {
        parts.compactMap { part in
            if case .text(let text) = part.content { return text }
            return nil
        }
        .joined(separator: "\n\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    mutating func setVersions(_ json: JSON) {
        questionVersions = Versions(json["question"])
        answerVersions = Versions(json["answer"])
    }
}

/// The text of a message without the files it names; those are shown as files.
nonisolated func withoutMentions(_ text: String, of files: [Attachment]) -> String {
    files.reduce(text) { $0.replacingOccurrences(of: $1.mention, with: "") }
        .trimmingCharacters(in: .whitespacesAndNewlines)
}
