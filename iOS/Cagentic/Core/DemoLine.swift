import Foundation

/// A Cagentic without a computer: it answers the same questions, from a script.
///
/// Whoever looks at the app before they have set up a computer sees every screen working, and it
/// never passes for a real model: the chat says that the replies were written beforehand.
actor DemoLine: Line {
    nonisolated static let model = "demo"
    nonisolated static let ideas = [
        "Plan a weekend in Lisbon",
        "Compare my last four weeks of running",
        "Tidy up my Downloads folder",
    ]

    private nonisolated struct Stored {
        var id: String
        var title: String
        var updated: Date
        var messages: [JSON]
    }

    private var chats: [Stored]
    private var answers: [String: CheckedContinuation<String, Never>] = [:]
    private var early: [String: String] = [:]
    private var stopped: Set<String> = []
    private var effort = "medium"
    private let pace: Double

    /// *pace* is how long a pause is, 0 in tests.
    init(pace: Double = 1) {
        self.pace = pace
        let now = Date()
        chats = [
            Stored(id: "000000000001", title: "Dinner for six on Saturday", updated: now - 5400, messages: [
                ["role": "user", "id": "d1", "content": "I’m cooking for six on Saturday, two of them vegetarian. What would you make?"],
                ["role": "assistant", "content": "**Mushroom risotto** as the main, with everything else around it. It works for everyone, and you can do most of it before they arrive.\n\n1. **Starter:** roasted tomatoes on toast\n2. **Main:** mushroom risotto, parmesan on the side\n3. **Dessert:** lemon tart, made on Friday\n\nShall I write the shopping list?"],
                ["role": "user", "id": "d2", "content": "Yes please, and save it in my notes."],
                ["role": "assistant", "content": "", "tool_details": [[
                    "name": "write_file", "ok": true, "went": "ok", "step": "Wrote", "summary": "shopping.md",
                    "outcome": "14 lines added", "body": ["text": "# Saturday\n- 600 g mushrooms\n- 500 g risotto rice\n- 1 kg tomatoes\n- 2 onions\n- 200 g parmesan\n- 6 lemons\n- 6 eggs"]]]],
                ["role": "assistant", "content": "It’s in **shopping.md**. You’re fine on rice if you still have the bag from last week."],
            ]),
            Stored(id: "000000000002", title: "Why the sky turns red", updated: now - 90_000, messages: [
                ["role": "user", "id": "d3", "content": "Why is the sky red in the evening?"],
                ["role": "assistant", "thinking": ["Keep it short. Path length through the air is the point."], "thinking_ms": 2400,
                 "content": "Because the light has further to go. At noon it falls almost straight through the air. In the evening it comes in flat, through up to **40 times** as much of it, and on the way the blue is scattered out to the sides. What is left for you is red."],
            ]),
        ]
    }

    // MARK: - Questions

    func picture(_ path: String) async throws -> Data { throw LineError.refused("", code: "", status: 404) }

    func ask(_ path: String, _ body: JSON?) async throws -> JSON {
        let parts = URLComponents(string: path)
        func asked(_ key: String) -> String { parts?.queryItems?.first { $0.name == key }?.value ?? "" }
        let body = body ?? .null
        let id = body["id"].text
        switch parts?.path ?? path {
        case "/api/bootstrap":
            return [
                "version": "demo", "user_name": "", "model": .string(Self.model), "chats": rows(),
                "current": saved(asked("chat")), "projects": [],
                "settings": ["default_model": .string(Self.model), "yolo": false], "effort": .string(effort),
            ]
        case "/api/models/catalog":
            return [
                "effort": .string(effort),
                "groups": [["id": "local", "label": "In this demo", "models": [
                    ["spec": .string(Self.model), "name": "Demo model", "fit": "good"],
                ]]],
            ]
        case "/api/models/loaded":
            return ["models": [["name": .string(Self.model), "state": "loaded"]]]
        case "/api/chats/marks": return ["marks": [:]]
        case "/api/chats/search":
            let words = body["query"].text.lowercased()
            let hits = chats.filter { chat in
                chat.title.lowercased().contains(words)
                    || chat.messages.contains { $0["content"].text.lowercased().contains(words) }
            }
            return ["results": .array(hits.map { ["id": .string($0.id), "title": .string($0.title), "snippet": ""] })]
        case "/api/chats/rename":
            change(id) { $0.title = body["title"].text }
        case "/api/chats/delete":
            chats.removeAll { $0.id == id }
        case "/api/effort":
            effort = body["effort"].text
        case "/api/abort":
            stopped.insert(body["reply"].text)
            for (_, waiting) in answers { waiting.resume(returning: "") }
            answers = [:]
        case "/api/permission", "/api/answer":
            if let waiting = answers.removeValue(forKey: id) { waiting.resume(returning: body["answer"].text) }
            else { early[id] = body["answer"].text }
        case "/api/upload", "/api/models/load", "/api/models/unload", "/api/chat/version", "/api/files/undo":
            throw LineError.refused("The demo can’t do this. Connect your computer to try it.", code: "", status: 400)
        default: break
        }
        return ["ok": true]
    }

    private func rows() -> JSON {
        .array(chats.sorted { $0.updated > $1.updated }.map {
            ["id": .string($0.id), "title": .string($0.title), "updated_at": .number($0.updated.timeIntervalSince1970)]
        })
    }

    private func saved(_ id: String) -> JSON {
        let chat = chats.first { $0.id == id }
        return [
            "id": .string(id), "title": .string(chat?.title ?? "untitled"), "model": .string(Self.model),
            "messages": .array(chat?.messages ?? []), "chat_config": ["mode": "restricted"],
        ]
    }

    private func change(_ id: String, _ edit: (inout Stored) -> Void) {
        if let index = chats.firstIndex(where: { $0.id == id }) { edit(&chats[index]) }
    }

    // MARK: - Replies

    func events(_ path: String, _ body: JSON?) -> AsyncThrowingStream<JSON, any Error> {
        AsyncThrowingStream { stream in
            let work = Task {
                await self.reply(path, body ?? .null) { stream.yield($0) }
                stream.finish()
            }
            stream.onTermination = { _ in work.cancel() }
        }
    }

    private func reply(_ path: String, _ body: JSON, _ tell: @escaping @Sendable (JSON) -> Void) async {
        let (id, name, text) = (body["chat"].text, body["reply"].text, body["message"].text)
        if !chats.contains(where: { $0.id == id }) {
            chats.append(Stored(id: id, title: String(text.prefix(40)), updated: Date(), messages: []))
        }
        if path == "/api/chat/edit" {
            change(id) { chat in
                if let at = chat.messages.firstIndex(where: { $0["id"] == body["id"] }) {
                    chat.messages.removeSubrange(at...)
                }
            }
        }
        let question = "q\(chats.first { $0.id == id }?.messages.count ?? 0)-\(name.prefix(6))"
        change(id) {
            $0.updated = Date()
            $0.messages.append(["role": "user", "id": .string(question), "content": .string(text)])
        }
        let turn = DemoTurn(tell: tell)
        turn.say("user", ["id": .string(question), "text": .string(text)])
        turn.say("chat_titled", ["id": .string(id), "title": .string(String(text.prefix(40)))])
        turn.say("context", [:])
        let script = Self.script(for: text)
        var reply: [JSON] = []
        for piece in script {
            await pause(0.5)
            if stopped.contains(name) || Task.isCancelled { break }
            switch piece {
            case .thought(let words):
                for word in words.split(separator: " ", omittingEmptySubsequences: false) {
                    turn.say("thinking", ["text": .string(word + " "), "delta": true])
                    await pause(0.04)
                }
                reply.append(["role": "assistant", "thinking": [.string(words)], "thinking_ms": 1800])
            case .step(let call, let result, let ask):
                let step = "s\(reply.count)"
                turn.say("tool_call", .object(call.fields.merging(["id": .string(step)]) { $1 }))
                await pause(0.9)
                if let ask {
                    let prompt = "\(name)-\(step)"
                    turn.say("permission", .object(ask.fields.merging(["id": .string(prompt)]) { $1 }))
                    let answer = await answer(to: prompt)
                    turn.say("answered", ["id": .string(prompt), "answer": .string(answer)])
                    if answer == "no" || answer.isEmpty {
                        let denied: JSON = ["id": .string(step), "name": call["name"], "ok": false, "went": "bad",
                                            "step": .string("Didn’t move the files"), "outcome": "You said no"]
                        turn.say("tool_result", denied)
                        reply.append(["role": "assistant", "content": "", "tool_details": [denied]])
                        let words = "Then everything stays where it is."
                        turn.say("delta", ["text": .string(words)])
                        turn.say("assistant", ["text": .string(words)])
                        reply.append(["role": "assistant", "content": .string(words)])
                        finish(id, reply, turn, stopped: false)
                        return
                    }
                    await pause(0.8)
                }
                let done = JSON.object(result.fields.merging(["id": .string(step), "name": call["name"]]) { $1 })
                turn.say("tool_result", done)
                reply.append(["role": "assistant", "content": "", "tool_details": [done]])
            case .words(let words):
                var sofar = ""
                for word in words.split(separator: " ", omittingEmptySubsequences: false) {
                    if stopped.contains(name) || Task.isCancelled { break }
                    let next = (sofar.isEmpty ? "" : " ") + word
                    sofar += next
                    turn.say("delta", ["text": .string(next)])
                    await pause(0.03)
                }
                turn.say("assistant", ["text": .string(sofar)])
                reply.append(["role": "assistant", "content": .string(sofar)])
            }
        }
        finish(id, reply, turn, stopped: stopped.contains(name))
    }

    private func finish(_ id: String, _ reply: [JSON], _ turn: DemoTurn, stopped: Bool) {
        var reply = reply
        let ending: JSON = stopped ? ["how": "stopped", "text": "You stopped this reply."] : .null
        if stopped, let last = reply.popLast() {
            reply.append(.object(last.fields.merging(["ending": ending]) { $1 }))
        }
        change(id) { $0.messages += reply }
        turn.say("end", ending.isNull ? [:] : ["ending": ending])
    }

    private func pause(_ seconds: Double) async {
        if pace > 0 { try? await Task.sleep(for: .seconds(seconds * pace)) }
    }

    private func answer(to prompt: String) async -> String {
        if let known = early.removeValue(forKey: prompt) { return known }
        return await withCheckedContinuation { answers[prompt] = $0 }
    }

    private nonisolated enum Piece {
        case thought(String)
        case step(call: JSON, result: JSON, ask: JSON?)
        case words(String)
    }

    private nonisolated static func script(for text: String) -> [Piece] {
        let text = text.lowercased()
        if text.contains("running") {
            return [
                .thought("Their runs are in a spreadsheet. I read it, add up each week and show the trend."),
                .step(
                    call: ["name": "read_file", "doing": "Reading a file", "summary": "runs.csv"],
                    result: ["ok": true, "went": "ok", "step": "Read", "summary": "runs.csv", "outcome": "31 lines",
                             "body": ["text": "date,km,minutes\n2026-12-01,5.2,29\n2026-12-03,6.1,34\n2026-12-06,8.0,46\n…"]], ask: nil),
                .words("You ran more every week, and the last one was your longest so far.\n\n```hud\n{\"panel\":\"bar\",\"title\":\"Distance per week\",\"unit\":\"km\",\"labels\":[\"Week 1\",\"Week 2\",\"Week 3\",\"Week 4\"],\"values\":[19,23,26,31]}\n```\n\nYour pace held steady at about **5:40 per km**. That’s a good sign. I’d keep next week at 31 km, so your legs can catch up."),
            ]
        }
        if text.contains("downloads") || text.contains("tidy") {
            return [
                .step(
                    call: ["name": "list_dir", "doing": "Looking in a folder", "summary": "Downloads"],
                    result: ["ok": true, "went": "ok", "step": "Looked in", "summary": "Downloads", "outcome": "48 items",
                             "body": ["text": "invoice-december.pdf\nIMG_2201.jpg\nIMG_2202.jpg\nsetup.exe\n…"]], ask: nil),
                .step(
                    call: ["name": "run_bash", "doing": "Running a command", "summary": "Sort 48 files"],
                    result: ["ok": true, "went": "ok", "step": "Ran a command", "summary": "Sort 48 files", "outcome": "",
                             "body": ["command": "mkdir -p Pictures Papers\nmv *.jpg Pictures\nmv *.pdf Papers", "text": "35 files moved"]],
                    ask: ["title": "Run this command?", "request": "mkdir -p Pictures Papers\nmv *.jpg Pictures\nmv *.pdf Papers",
                          "sandbox": "It can only change files in Downloads.", "once": true]),
                .words("Done. **21 pictures** are in Pictures and **14 papers** in Papers. The other 13 are installers. I left those alone, because some may still be needed."),
            ]
        }
        if text.contains("lisbon") || text.contains("weekend") {
            return [
                .thought("Two days. Keep the walking short, one thing per half day, and food near each."),
                .words("Two days are enough if you stay close to the river.\n\n| | Morning | Afternoon |\n|---|---|---|\n| **Saturday** | Alfama, early and on foot | Tram 28 to Estrela |\n| **Sunday** | Belém: tower and monastery | LX Factory |\n\n**Book ahead:** only the monastery in Belém. The queue is an hour by eleven.\n\n**Eat:** grilled sardines in Alfama on Saturday, and the custard tarts in Belém while they’re warm."),
            ]
        }
        return [
            .words("This is the demo, so my replies were written beforehand and I can’t answer that one.\n\nWith your own computer connected, a model there answers you. It can also read your files, search the web and run commands, and it asks you first.\n\nIn the meantime, try one of these:\n\n- " + ideas.joined(separator: "\n- ")),
        ]
    }
}

private nonisolated final class DemoTurn: Sendable {
    private let count = Counter()
    private let tell: @Sendable (JSON) -> Void
    init(tell: @escaping @Sendable (JSON) -> Void) { self.tell = tell }

    func say(_ kind: String, _ data: JSON) {
        tell(["kind": .string(kind), "data": data, "n": .number(Double(count.next()))])
    }

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var value = 0
        func next() -> Int { lock.withLock { value += 1; return value } }
    }
}
