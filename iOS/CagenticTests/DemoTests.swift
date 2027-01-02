import Foundation
import Testing
@testable import Cagentic

struct DemoTests {
    private func send(_ text: String, to demo: DemoLine, answer: String = "yes") async throws -> Transcript {
        var chat = Transcript()
        chat.begin(reply: "reply1", question: text, attachments: [])
        let events = await demo.events("/api/chat", ["chat": "abc", "reply": "reply1", "message": .string(text)])
        for try await event in events {
            chat.read(event)
            if let asked = chat.approval {
                _ = try await demo.ask("/api/permission", ["id": .string(asked.id), "answer": .string(answer)])
            }
        }
        return chat
    }

    @Test(arguments: DemoLine.ideas)
    func everyIdeaHasAReplyAndIsSavedAsItWasShown(idea: String) async throws {
        let demo = DemoLine(pace: 0)
        let live = try await send(idea, to: demo)
        #expect(!live.isAnswering)
        #expect(!live.turns[0].answer.isEmpty)
        #expect(!live.turns[0].answer.contains("This is the demo"))
        let saved = Transcript(saved: try await demo.ask("/api/bootstrap?chat=abc")["current"])
        #expect(saved.turns[0].answer == live.turns[0].answer)
        #expect(saved.turns[0].parts.count == live.turns[0].parts.count)
    }

    @Test func aNoIsANo() async throws {
        let chat = try await send("Tidy up my Downloads folder", to: DemoLine(pace: 0), answer: "no")
        #expect(chat.turns[0].answer == "Then everything stays where it is.")
    }

    @Test func itNeverPassesForARealModel() async throws {
        let chat = try await send("What is the capital of France?", to: DemoLine(pace: 0))
        #expect(chat.turns[0].answer.hasPrefix("This is the demo"))
    }

    @Test func chatsCanBeRenamedFoundAndDeleted() async throws {
        let demo = DemoLine(pace: 0)
        _ = try await demo.ask("/api/chats/rename", ["id": "000000000001", "title": "Saturday"])
        let found = try await demo.ask("/api/chats/search", ["query": "risotto"])
        #expect(found["results"][0]["title"].text == "Saturday")
        _ = try await demo.ask("/api/chats/delete", ["id": "000000000001"])
        #expect(try await demo.ask("/api/bootstrap")["chats"].list.count == 1)
    }
}
