import Foundation

/// A chat on the screen: what is saved, and the reply that is being written.
///
/// A reply belongs to the computer. This only reads its events, in order, and reading them again
/// from the first gives the same, so a connection that broke is picked up where it was left.
nonisolated struct Transcript: Equatable, Sendable {
    enum Wait: Equatable, Sendable {
        case none
        case sending
        case thinking
        case loading(model: String, waitsFor: String)
        case writing(String)
        case reconnecting
    }

    var turns: [Turn] = []
    var wait: Wait = .none
    /// Set while a reply is being written.
    var replyID = ""
    var lastEvent = 0
    var approval: Approval?
    var title = ""
    private var stepPaused = false
    private var textOpen = false
    private var counter = 0

    var isAnswering: Bool { !replyID.isEmpty }
    var question: Question? {
        for part in turns.last?.parts.reversed() ?? [] {
            if case .question(let question) = part.content, question.answer == nil { return question }
        }
        return nil
    }

    init() {}

    /// A chat as it is saved (`current` of the gateway).
    init(saved json: JSON) {
        title = ChatRow.shown(json["title"].text)
        for message in json["messages"].list {
            if message["role"].text == "user" {
                let files = message["attachments"].list.map(Attachment.init)
                var turn = Turn(
                    id: message["id"].text.isEmpty ? next("turn") : message["id"].text,
                    question: withoutMentions(message["content"].text, of: files), attachments: files)
                turn.setVersions(message["versions"])
                turn.summaryAbove = message["summary_above"].isOn
                turns.append(turn)
                if !message["note"].text.isEmpty { add(.note(message["note"].text)) }
            } else {
                if turns.isEmpty { turns.append(Turn(id: next("turn"), question: "")) }
                readSaved(message)
            }
        }
        textOpen = false
    }

    private mutating func readSaved(_ message: JSON) {
        let thoughts = message["thinking"].list.map(\.text).joined(separator: "\n\n")
        if !thoughts.isEmpty { add(.thinking(thoughts, milliseconds: message["thinking_ms"].int)) }
        addText(message["content"].text)
        let plan = message["plan"].list.map(\.text)
        if !plan.isEmpty {
            add(.text(plan.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")))
        }
        for detail in message["tool_details"].list {
            if !detail["widget"].isNull {
                addCard(type: detail["widget"]["type"], title: detail["widget"]["title"], data: detail["widget"]["data"])
            } else if !detail["question"].isNull {
                let asked = detail["question"]
                add(.question(Question(
                    id: next("question"), text: asked["question"].text, options: [],
                    answer: asked["answer"].text.isEmpty ? "Not answered" : asked["answer"].text)))
            } else if !detail["plan"].isNull {
                add(.plan(detail["plan"]["text"].text, approved: detail["plan"]["approved"].isOn))
            } else {
                add(.step(Step(saved: detail, id: next("step"))))
            }
        }
        for note in message["notes"].list where !note["text"].text.isEmpty { add(.note(note["text"].text)) }
        if let ending = Ending(message["ending"]) { turns[turns.count - 1].ending = ending }
        if let stats = Stats(message["stats"]) { turns[turns.count - 1].stats = stats }
    }

    // MARK: - A reply being written

    /// The person's message goes up at once, before the computer has it.
    mutating func begin(reply: String, question: String, attachments: [Attachment]) {
        turns.append(Turn(id: next("turn"), question: question, attachments: attachments))
        expect(reply)
    }

    /// An edit or a regenerate: what came after that question makes room.
    mutating func beginAgain(at id: String, reply: String, question: String) {
        guard let index = turns.firstIndex(where: { $0.id == id }) else { return }
        var turn = Turn(id: id, question: question, attachments: turns[index].attachments)
        turn.summaryAbove = turns[index].summaryAbove
        turns.replaceSubrange(index..., with: [turn])
        expect(reply)
    }

    /// Somebody else began this reply, or this phone did and was away.
    mutating func join(reply: String) {
        if let last = turns.indices.last { turns[last].parts = []; turns[last].ending = nil }
        expect(reply)
    }

    private mutating func expect(_ reply: String) {
        replyID = reply
        lastEvent = 0
        approval = nil
        wait = .sending
        textOpen = false
        stepPaused = false
    }

    /// It was never begun: the message goes back to where it was typed.
    mutating func takeBack() {
        replyID = ""
        wait = .none
        if !turns.isEmpty { turns.removeLast() }
    }

    /// The computer no longer answers and nobody knows how the reply went on.
    mutating func lose(_ text: String) {
        replyID = ""
        wait = .none
        approval = nil
        if !turns.isEmpty { turns[turns.count - 1].ending = Ending(how: .failed, text: text, code: "lost") }
    }

    /// Takes one event. `true` when it was the last one.
    @discardableResult
    mutating func read(_ event: JSON) -> Bool {
        let number = event["n"].int
        if number > 0 {
            guard number > lastEvent else { return false }  // seen before the connection broke
            lastEvent = number
        }
        guard !turns.isEmpty else { return event["kind"].text == "end" }
        let last = turns.count - 1
        let data = event["data"]
        let kind = event["kind"].text
        switch kind {
        case "user":
            if !data["id"].text.isEmpty { turns[last].id = data["id"].text }
        case "chat_titled":
            title = ChatRow.shown(data["title"].text)
        case "versions":
            if let index = turns.firstIndex(where: { $0.id == data["id"].text }) {
                turns[index].setVersions(data["versions"])
            }
        case "model":
            let state = data["state"].text
            let name = [data["title"].text, data["name"].text, data["model"].text].first { !$0.isEmpty } ?? ""
            wait = state == "ready" ? .thinking : .loading(model: name, waitsFor: data["waits_for"].text)
        case "context":
            textOpen = false
            wait = .thinking
        case "thinking":
            dropPausedText()
            addThought(data["text"].text, more: data["delta"].isOn)
            wait = .thinking
        case "delta":
            dropPausedText()
            addDelta(data["text"].text)
        case "assistant", "narration":
            dropPausedText()
            settleText(data["text"].text)
        case "plan":
            let steps = data["steps"].list.map(\.text)
            add(.text(steps.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")))
        case "writing":
            let doing = data["doing"].text, about = data["summary"].text
            wait = .writing(about.isEmpty ? doing : "\(doing) \(about)")
        case "tool_call":
            // Text still open here was the call itself, as a model without tools writes it.
            if textOpen { dropOpenText() }
            add(.step(Step(call: data)))
            wait = .none
        case "tool_progress":
            change(step: data["id"].text) { $0.progress = data["text"].text }
        case "tool_result":
            finishStep(data)
            wait = .thinking
        case "tool_denied":
            change(step: data["id"].text) { $0.state = .failed; $0.outcome = "Not allowed" }
        case "permission":
            if data["answer"].isNull {
                approval = Approval(data)
                wait = .none
            } else if !data["plan"].text.isEmpty {
                add(.plan(data["plan"].text, approved: data["answer"].text == "yes"))
            }
        case "question":
            removeRunningStep(named: "ask_user_question")
            add(.question(Question(
                id: data["id"].text, text: data["question"].text,
                options: data["options"].list.map(\.text).filter { !$0.isEmpty },
                answer: data["answer"].isNull ? nil : data["answer"].text)))
            wait = .none
        case "answered":
            let id = data["id"].text
            if approval?.id == id {
                if let plan = approval?.plan, !plan.isEmpty {
                    add(.plan(plan, approved: data["answer"].text == "yes"))
                }
                approval = nil
            }
            answerQuestion(id, data["answer"].text)
            wait = .thinking
        case "widget":
            addCard(type: data["type"], title: data["title"], data: data["data"])
        case "info", "warn":
            if data["restart"].isOn { stepPaused = true }
            if data["topic"].text != "attached", data["wait"].isNull, !data["text"].text.isEmpty {
                add(.note(data["text"].text))
            }
        case "compact":
            if let turn = data["turn"].double.map({ Int($0) }), turns.indices.contains(turn) {
                turns[turn].summaryAbove = true
            }
        case "error":
            turns[last].ending = Ending(
                how: .failed,
                text: data["text"].text.isEmpty ? "Something went wrong. Try again." : data["text"].text,
                code: data["code"].text)
        case "done":
            textOpen = false
            if let stats = Stats(data["stats"]) { turns[last].stats = stats }
            if data["thinking_ms"].int > 0 { settleThoughts(data["thinking_ms"].int) }
            if let ending = Ending(data["ending"]) { turns[last].ending = ending }
        case "end":
            finish(data)
            return true
        default:
            break  // a newer Cagentic says more than this app knows
        }
        return false
    }

    private mutating func finish(_ data: JSON) {
        let last = turns.count - 1
        replyID = ""
        wait = .none
        approval = nil
        textOpen = false
        if let ending = Ending(data["ending"]) { turns[last].ending = ending }
        for index in turns[last].parts.indices {
            if case .step(var step) = turns[last].parts[index].content, step.state == .running {
                step.state = .stopped
                step.outcome = "Stopped"
                turns[last].parts[index].content = .step(step)
            }
            if case .question(var question) = turns[last].parts[index].content, question.answer == nil {
                question.answer = "Not answered"
                turns[last].parts[index].content = .question(question)
            }
        }
    }

    // MARK: - Pieces

    private mutating func next(_ kind: String) -> String {
        counter += 1
        return "\(kind)-\(counter)"
    }

    private mutating func add(_ content: Part.Content) {
        textOpen = false
        turns[turns.count - 1].parts.append(Part(id: next("part"), content: content))
    }

    private mutating func addText(_ text: String) {
        if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { add(.text(text)) }
    }

    private mutating func addThought(_ text: String, more: Bool) {
        let last = turns.count - 1
        if let index = turns[last].parts.indices.last,
           case .thinking(let sofar, let took) = turns[last].parts[index].content
        {
            turns[last].parts[index].content = .thinking(more ? sofar + text : text, milliseconds: took)
        } else if !text.isEmpty {
            add(.thinking(text, milliseconds: 0))
        }
    }

    private mutating func settleThoughts(_ milliseconds: Int) {
        let last = turns.count - 1
        for index in turns[last].parts.indices.reversed() {
            if case .thinking(let text, _) = turns[last].parts[index].content {
                turns[last].parts[index].content = .thinking(text, milliseconds: milliseconds)
                return
            }
        }
    }

    private mutating func addDelta(_ text: String) {
        guard !text.isEmpty else { return }
        let last = turns.count - 1
        if textOpen, let index = turns[last].parts.indices.last,
           case .text(let sofar) = turns[last].parts[index].content
        {
            turns[last].parts[index].content = .text(sofar + text)
        } else {
            add(.text(text))
            textOpen = true
        }
        wait = .none
    }

    /// The whole text of a step, cleaned: it takes the place of what was streamed.
    private mutating func settleText(_ text: String) {
        let last = turns.count - 1
        if textOpen, let index = turns[last].parts.indices.last {
            if text.isEmpty { dropOpenText() } else { turns[last].parts[index].content = .text(text) }
        } else {
            addText(text)
        }
        textOpen = false
        wait = .none
    }

    private mutating func dropOpenText() {
        let last = turns.count - 1
        if let part = turns[last].parts.last, case .text = part.content { turns[last].parts.removeLast() }
        textOpen = false
    }

    /// This step is asked again. What it wrote stays until the new answer arrives: when that
    /// fails too, half an answer is better than none.
    private mutating func dropPausedText() {
        guard stepPaused else { return }
        stepPaused = false
        let last = turns.count - 1
        if let index = turns[last].parts.lastIndex(where: { part in
            switch part.content {
            case .text: true
            default: false
            }
        }), !turns[last].parts[index...].contains(where: { part in
            if case .step = part.content { return true }
            return false
        }) {
            turns[last].parts.remove(at: index)
        }
        textOpen = false
    }

    private mutating func change(step id: String, _ edit: (inout Step) -> Void) {
        let last = turns.count - 1
        for index in turns[last].parts.indices.reversed() {
            if case .step(var step) = turns[last].parts[index].content, step.id == id {
                edit(&step)
                turns[last].parts[index].content = .step(step)
                return
            }
        }
    }

    private mutating func finishStep(_ data: JSON) {
        let name = data["name"].text
        if name == "show_widget", data["ok"].isOn || name == "ask_user_question" {
            removeRunningStep(named: name)  // the card below says it
            return
        }
        change(step: data["id"].text) { $0.finish(data) }
    }

    private mutating func removeRunningStep(named name: String) {
        let last = turns.count - 1
        if let index = turns[last].parts.lastIndex(where: { part in
            if case .step(let step) = part.content { return step.name == name && step.state == .running }
            return false
        }) {
            turns[last].parts.remove(at: index)
        }
    }

    mutating func answerQuestion(_ id: String, _ answer: String) {
        guard let last = turns.indices.last else { return }
        for index in turns[last].parts.indices {
            if case .question(var question) = turns[last].parts[index].content, question.id == id {
                question.answer = answer.isEmpty ? "Not answered" : answer
                turns[last].parts[index].content = .question(question)
            }
        }
    }

    mutating func markUndone(edit: String, outcome: String) {
        for turn in turns.indices {
            for index in turns[turn].parts.indices {
                if case .step(var step) = turns[turn].parts[index].content, step.edit == edit {
                    step.edit = ""
                    step.outcome = outcome
                    turns[turn].parts[index].content = .step(step)
                }
            }
        }
    }

    private mutating func addCard(type: JSON, title: JSON, data: JSON) {
        var fields = data.fields
        fields["panel"] = type
        if !title.text.isEmpty { fields["title"] = title }
        if data.fields.isEmpty { fields["data"] = data }
        if let card = Card(.object(fields)) { add(.card(card)) }
    }
}
