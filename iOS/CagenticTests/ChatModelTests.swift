import Foundation
import Testing
@testable import Cagentic

/// A computer whose connection does what the test says.
private actor ScriptedLine: Line {
    enum Run: Sendable { case events([JSON], then: LineError?) }
    private var runs: [Run]
    private(set) var asked: [String] = []
    private let saved: JSON

    init(_ runs: [Run], saved: JSON = .null) { (self.runs, self.saved) = (runs, saved) }

    func ask(_ path: String, _ body: JSON?) async throws -> JSON {
        asked.append(path)
        return ["current": saved, "chats": []]
    }

    func picture(_ path: String) async throws -> Data { Data() }

    func events(_ path: String, _ body: JSON?) -> AsyncThrowingStream<JSON, any Error> {
        asked.append(path)
        let run = runs.isEmpty ? Run.events([], then: .away) : runs.removeFirst()
        return AsyncThrowingStream { stream in
            guard case .events(let events, let problem) = run else { return }
            for event in events { stream.yield(event) }
            stream.finish(throwing: problem)
        }
    }
}

private func event(_ number: Int, _ kind: String, _ data: JSON = [:]) -> JSON {
    ["n": .number(Double(number)), "kind": .string(kind), "data": data]
}

@MainActor
struct ChatModelTests {
    private func until(_ done: () -> Bool) async {
        for _ in 0..<400 where !done() { try? await Task.sleep(for: .milliseconds(5)) }
        #expect(done())
    }

    private func chat(on line: ScriptedLine, new: Bool = true) -> (Home, ChatModel) {
        let home = Home(line: line)
        return (home, ChatModel(id: "abc", home: home, isNew: new, patience: 0.001))
    }

    @Test func aBrokenConnectionIsPickedUpWhereItWasLeft() async {
        let line = ScriptedLine([
            .events([event(1, "user", ["id": "u"]), event(2, "delta", ["text": "One "])], then: .away),
            .events([], then: .away),
            .events([event(2, "delta", ["text": "One "]), event(3, "delta", ["text": "two."]), event(4, "end")], then: nil),
        ])
        let (home, chat) = chat(on: line)
        chat.draft = "count"
        chat.send()
        #expect(chat.draft.isEmpty)
        await until { !chat.transcript.isAnswering }
        #expect(chat.transcript.turns[0].answer == "One two.")
        #expect(await line.asked[1].contains("after=2"))
        _ = home
    }

    @Test func aRefusedMessageGoesBackToWhereItWasWritten() async {
        let line = ScriptedLine([.events([], then: .refused("Busy", code: "busy", status: 409))])
        let (home, chat) = chat(on: line)
        chat.draft = "hello"
        chat.send()
        await until { !chat.transcript.isAnswering }
        #expect(chat.draft == "hello")
        #expect(chat.transcript.turns.isEmpty)
        #expect(chat.problem == "Busy")
        _ = home
    }

    @Test func aMessageThatNeverWentOutGoesBackAsWell() async {
        let (home, chat) = chat(on: ScriptedLine([]))
        chat.draft = "hello"
        chat.send()
        await until { !chat.transcript.isAnswering }
        #expect(chat.draft == "hello")
        #expect(chat.transcript.turns.isEmpty)
        _ = home
    }

    @Test func aReplyThatEndedMeanwhileIsReadFromTheChat() async {
        let line = ScriptedLine([
            .events([event(1, "user", ["id": "u"]), event(2, "delta", ["text": "Ha"])], then: .away),
            .events([], then: .refused("gone", code: "", status: 404)),
        ], saved: ["id": "abc", "messages": [
            ["role": "user", "content": "q", "id": "u"], ["role": "assistant", "content": "Half and half"],
        ]])
        let (home, chat) = chat(on: line)
        chat.say("q")
        await until { !chat.transcript.isAnswering }
        #expect(chat.transcript.turns[0].answer == "Half and half")
        _ = home
    }

    @Test func aFailedEditLeavesTheChatAsItWas() async {
        let line = ScriptedLine([.events([], then: .refused("No", code: "", status: 409))], saved: [
            "id": "abc", "messages": [["role": "user", "content": "q", "id": "u"], ["role": "assistant", "content": "a"]],
        ])
        let (home, chat) = chat(on: line, new: false)
        await chat.load()
        #expect(chat.transcript.turns.count == 1)
        chat.edit(chat.transcript.turns[0], to: "other")
        await until { chat.problem != nil }
        #expect(chat.transcript.turns[0].question == "q")
        #expect(chat.transcript.turns[0].answer == "a")
        _ = home
    }

    @Test func theDemoWorksFromTheListToTheReply() async {
        let home = Home(line: DemoLine(pace: 0), isDemo: true)
        await home.refresh()
        #expect(home.chats.count == 2)
        let chat = home.newChat()
        #expect(home.newChat() === chat)
        chat.say("Tidy up my Downloads folder")
        await until { chat.transcript.approval != nil }
        chat.decide(chat.transcript.approval!, "yes")
        await until { !chat.transcript.isAnswering && home.chats.count == 3 }
        #expect(chat.transcript.turns[0].answer.hasPrefix("Done."))
        #expect(!chat.isNew)
    }

    @Test func aNewChatStaysTheSameOnceSomethingWasSaid() async {
        let home = Home(line: DemoLine(pace: 0))
        let chat = home.newChat()
        #expect(chat.model.isEmpty)
        await home.refresh()
        #expect(chat.model == DemoLine.model)
        chat.say(DemoLine.ideas[0])
        #expect(home.chat(chat.id) === chat)
        #expect(home.newChat() !== chat)
        await until { !chat.transcript.isAnswering }
        #expect(chat.model == DemoLine.model)
    }

    @Test func nothingGoesToACompanyUnasked() async {
        let line = ScriptedLine([])
        let (home, chat) = chat(on: line)
        chat.model = "anthropic:claude"
        chat.draft = "secret"
        chat.send()
        chat.asking = nil  // Cancel
        chat.say("a button in a card")
        #expect(chat.asking?.company == "Anthropic")
        #expect(chat.draft == "secret")
        #expect(chat.transcript.turns.isEmpty)
        #expect(await line.asked.isEmpty)
        home.agreed = ["Anthropic"]
        chat.asking?.goOn()
        #expect(chat.transcript.turns.count == 1)
        chat.leave()
    }

    @Test func deepResearchIsAWordInFrontOfTheMessage() {
        #expect(Research.toggled("volcanoes") == "/research volcanoes")
        #expect(Research.toggled("/research volcanoes") == "volcanoes")
        #expect(Research.toggled("") == "/research ")
        #expect(Research.question(in: "/researchers of the year") == nil)
        #expect(Research.question(in: "volcanoes") == nil)
    }
}
