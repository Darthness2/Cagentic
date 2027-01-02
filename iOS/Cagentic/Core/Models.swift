import Foundation

/// A model that can answer, as the computer lists it.
nonisolated struct Model: Identifiable, Equatable, Sendable {
    var spec: String
    var name: String
    var facts: String
    var unsupported: String
    var missing: Bool
    var isLocal: Bool
    var sees: Bool?
    var id: String { spec }
    var canAnswer: Bool { unsupported.isEmpty && !missing }

    init(_ json: JSON, group: String) {
        spec = json["spec"].text
        name = json["name"].text.isEmpty ? spec : json["name"].text
        unsupported = json["unsupported"].text
        missing = json["missing"].isOn
        isLocal = group == "local" && !json["remote"].isOn
        sees = json["sees"].flag
        var said: [String] = []
        if missing {
            said = ["Not installed"]
        } else {
            let size = json["size"].double ?? 0
            if isLocal, size > 0 { said.append(Self.size(size)) }
            if !unsupported.isEmpty {
                said.append("Can’t run")
            } else if let fit = ["good": "Runs well", "slow": "Runs slowly", "no": "Too big for this computer"][json["fit"].text] {
                let engine = spec.hasPrefix("magnitude:") && json["fit"].text != "no" ? " with Magnitude" : ""
                said.append(fit + engine)
            }
            if sees == true { said.append("Sees pictures") }
        }
        facts = said.joined(separator: " · ")
    }

    static func size(_ bytes: Double) -> String {
        bytes >= 1e9 ? String(format: "%.1f GB", bytes / 1e9) : String(format: "%.0f MB", max(1, bytes / 1e6))
    }

    /// Whose servers a message goes to, nil while it stays on the person's own computers.
    static func company(_ spec: String) -> String? {
        switch spec.split(separator: ":").first {
        case "openai": "OpenAI"
        case "anthropic": "Anthropic"
        default: spec.hasSuffix("-cloud") || spec.hasSuffix(":cloud") ? "Ollama" : nil
        }
    }
}

nonisolated struct ModelGroup: Identifiable, Equatable, Sendable {
    var id: String
    var label: String
    var models: [Model]
}

nonisolated struct ModelList: Equatable, Sendable {
    var groups: [ModelGroup] = []
    var problem = ""
    var effort = ""

    init() {}
    init(_ json: JSON) {
        groups = json["groups"].list.map { group in
            let id = group["id"].text
            return ModelGroup(id: id, label: group["label"].text, models: group["models"].list.map { Model($0, group: id) })
        }
        problem = json["local_problem"].text
        effort = json["effort"].text
    }

    func name(of spec: String) -> String {
        for group in groups { if let model = group.models.first(where: { $0.spec == spec }) { return model.name } }
        return Self.plainName(spec)
    }

    /// Until the list has come: the name without where it is from.
    static func plainName(_ spec: String) -> String {
        var name = spec
        for prefix in ["ollama:", "magnitude:", "openai:", "anthropic:"] where name.hasPrefix(prefix) {
            name.removeFirst(prefix.count)
        }
        return name.split(separator: "/").last.map(String.init) ?? name
    }
}

/// Which models are in memory: `/api/models/loaded`.
nonisolated struct Memory: Equatable, Sendable {
    private var states: [String: String] = [:]

    init() {}
    init(_ json: JSON) {
        for row in json["models"].list {
            for name in [row["name"].text] + row["also"].list.map(\.text) { states[name] = row["state"].text }
        }
    }

    func state(of spec: String) -> String {
        let bare = spec.hasPrefix("ollama:") ? String(spec.dropFirst(7)) : spec
        return states[bare] ?? states[bare + ":latest"] ?? ""
    }

    var isChanging: Bool { states.values.contains { $0 == "loading" || $0 == "unloading" } }
}
