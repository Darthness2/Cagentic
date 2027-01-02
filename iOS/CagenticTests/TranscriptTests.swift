import Foundation
import Testing
@testable import Cagentic

/// The events here were written down from a real gateway (0.8.1.1) with a scripted model.
struct TranscriptTests {
    private func events(_ lines: String) -> [JSON] {
        lines.split(separator: "\n").compactMap { JSON.parse(String($0)) }
    }

    private let writing = """
        {"kind":"user","data":{"text":"write the file","id":"u1"},"n":1}
        {"kind":"chat_titled","data":{"id":"c1","title":"Writing a file"},"n":2}
        {"kind":"context","data":{"used":8192,"limit":32768},"n":3}
        {"kind":"thinking","data":{"text":"Let me ","delta":true},"n":4}
        {"kind":"thinking","data":{"text":"write it.","delta":true},"n":5}
        {"kind":"tool_call","data":{"id":"t1","name":"write_file","summary":"hello.txt","label":"Wrote file","doing":"Writing a file"},"n":6}
        {"kind":"permission","data":{"id":"p1","tool":"write_file","title":"Save this file?","file":"hello.txt","folder":"work","diff":"  hello.txt  +1 -0\\n--- a/hello.txt\\n+++ b/hello.txt\\n@@ -0,0 +1 @@\\n+hi","any_label":"writing any file"},"n":7}
        {"kind":"answered","data":{"id":"p1","answer":"yes"},"n":8}
        {"kind":"tool_result","data":{"id":"t1","name":"write_file","ok":true,"went":"ok","step":"Wrote","outcome":"1 line added","body":{"wrote":true,"text":"hi"},"edit":"e1"},"n":9}
        {"kind":"context","data":{"used":8192},"n":10}
        {"kind":"delta","data":{"text":"Wrote "},"n":11}
        {"kind":"delta","data":{"text":"hello.txt."},"n":12}
        {"kind":"assistant","data":{"text":"Wrote hello.txt."},"n":13}
        {"kind":"done","data":{"text":"Wrote hello.txt.","thinking_ms":1200,"stats":{"model":"m","seconds":2,"output":40,"write_ms":1000}},"n":14}
        {"kind":"end","data":{},"n":15}
        """

    @Test func aReplyIsReadInOrder() throws {
        var chat = Transcript()
        chat.begin(reply: "r1", question: "write the file", attachments: [])
        let all = events(writing)
        for event in all.prefix(7) { chat.read(event) }
        let asked = try #require(chat.approval)
        #expect(asked.title == "Save this file?")
        #expect(asked.change == ["+hi"])
        for event in all.dropFirst(7) { chat.read(event) }
        #expect(chat.approval == nil)
        #expect(!chat.isAnswering)
        #expect(chat.title == "Writing a file")
        let turn = try #require(chat.turns.last)
        #expect(turn.id == "u1")
        #expect(turn.parts.count == 3)
        #expect(turn.parts[0].content == .thinking("Let me write it.", milliseconds: 1200))
        guard case .step(let step) = turn.parts[1].content else { Issue.record("no step"); return }
        #expect(step.title == "Wrote")
        #expect(step.outcome == "1 line added")
        #expect(step.state == .done)
        #expect(step.edit == "e1")
        #expect(turn.answer == "Wrote hello.txt.")
        #expect(turn.stats?.tokensPerSecond == 40)
    }

    @Test func eventsReadTwiceChangeNothing() {
        var once = Transcript(), twice = Transcript()
        once.begin(reply: "r1", question: "q", attachments: [])
        twice.begin(reply: "r1", question: "q", attachments: [])
        let all = events(writing)
        for event in all { once.read(event) }
        for event in all.prefix(12) { twice.read(event) }
        for event in all.dropFirst(5) { twice.read(event) }
        #expect(once == twice)
    }

    @Test func aReplyThatIsJoinedLaterStartsFromTheQuestion() {
        var chat = Transcript(saved: [
            "title": "untitled",
            "messages": [["role": "user", "content": "hi", "id": "u1"], ["role": "assistant", "content": "Half"]],
        ])
        #expect(chat.title == "New chat")
        chat.join(reply: "r1")
        chat.read(["kind": "delta", "data": ["text": "Whole"], "n": 1])
        #expect(chat.turns.count == 1)
        #expect(chat.turns[0].answer == "Whole")
    }

    @Test func anEditMakesRoomForWhatComes() {
        var chat = Transcript(saved: ["messages": [
            ["role": "user", "content": "one", "id": "a"], ["role": "assistant", "content": "1"],
            ["role": "user", "content": "two", "id": "b"], ["role": "assistant", "content": "2"],
        ]])
        chat.beginAgain(at: "a", reply: "r", question: "uno")
        #expect(chat.turns.map(\.question) == ["uno"])
        #expect(chat.turns[0].parts.isEmpty)
        chat.read(["kind": "user", "data": ["id": "c"], "n": 1])
        chat.read(["kind": "versions", "data": ["id": "c", "versions": ["question": ["n": 2, "of": 2, "back": 0, "on": nil], "reply": ["n": 1, "of": 3, "back": nil, "on": 1]]], "n": 2])
        #expect(chat.turns[0].answerVersions?.total == 3)
        #expect(chat.turns[0].questionVersions?.number == 2)
        #expect(chat.turns[0].questionVersions?.back == 0)
        #expect(chat.turns[0].questionVersions?.on == nil)
    }

    @Test func aStepThatNeverEndedSaysStopped() throws {
        var chat = Transcript()
        chat.begin(reply: "r", question: "q", attachments: [])
        chat.read(["kind": "tool_call", "data": ["id": "t", "name": "run_bash", "doing": "Running a command"], "n": 1])
        chat.read(["kind": "end", "data": ["ending": ["how": "stopped", "text": "You stopped this reply."]], "n": 2])
        guard case .step(let step) = try #require(chat.turns[0].parts.first).content else { return }
        #expect(step.state == .stopped)
        #expect(chat.turns[0].ending?.how == .stopped)
    }

    @Test func aQuestionWaitsForItsAnswer() {
        var chat = Transcript()
        chat.begin(reply: "r", question: "q", attachments: [])
        chat.read(["kind": "tool_call", "data": ["id": "t", "name": "ask_user_question"], "n": 1])
        chat.read(["kind": "question", "data": ["id": "x", "question": "Tea?", "options": ["Yes", "No"]], "n": 2])
        #expect(chat.question?.options == ["Yes", "No"])
        #expect(chat.turns[0].parts.count == 1)
        chat.read(["kind": "answered", "data": ["id": "x", "answer": "Yes"], "n": 3])
        #expect(chat.question == nil)
    }

    @Test func aStepAskedAgainLosesItsHalfAnswerWhenTheNewOneComes() {
        var chat = Transcript()
        chat.begin(reply: "r", question: "q", attachments: [])
        chat.read(["kind": "delta", "data": ["text": "Half an"], "n": 1])
        chat.read(["kind": "warn", "data": ["text": "Trying again", "restart": true], "n": 2])
        #expect(chat.turns[0].answer == "Half an")
        chat.read(["kind": "delta", "data": ["text": "A whole answer"], "n": 3])
        #expect(chat.turns[0].answer == "A whole answer")
    }

    @Test func filesAreTakenOutOfTheText() {
        let chat = Transcript(saved: ["messages": [[
            "role": "user", "content": "What is this?\n\n@.cagentic/uploads/c1/a.png", "id": "u",
            "attachments": [["path": ".cagentic/uploads/c1/a.png", "name": "a.png", "size": 5, "kind": "image"]],
        ]]])
        #expect(chat.turns[0].question == "What is this?")
        #expect(chat.turns[0].attachments.first?.isPicture == true)
        let odd = Attachment(path: "a b/ö.txt", name: "ö.txt", size: 1, kind: "text")
        #expect(odd.mention == "@\"a b/ö.txt\"")
    }

    @Test func whatANewerCagenticSaysIsPassedOver() {
        var chat = Transcript()
        chat.begin(reply: "r", question: "q", attachments: [])
        let before = chat.turns
        chat.read(["kind": "hologram", "data": [1, 2], "n": 1])
        #expect(chat.turns == before)
    }
}
