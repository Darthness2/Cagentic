import Foundation
import Testing
@testable import Cagentic

struct CardTests {
    @Test func aCardStandsWhereItWasWritten() {
        let text = "Before\n```hud\n{\"panel\":\"metric\",\"title\":\"Score\",\"value\":\"42\",\"unit\":\"%\"}\n```\nAfter"
        let parts = Segment.split(text)
        #expect(parts.count == 3)
        #expect(parts.first == .text("Before"))
        guard case .card(let card) = parts[1] else { Issue.record("no card"); return }
        #expect(card.text == "Score\n42 %")
    }

    @Test func aHalfWrittenCardIsNotShownAsCode() {
        #expect(Segment.split("Look:\n```hud\n{\"panel\":") == [.text("Look:"), .drawing])
    }

    @Test func aCardThatCantBeReadStaysAsText() {
        #expect(Segment.split("```hud\nnot json\n```") == [.text("```json\nnot json\n```")])
    }

    @Test(arguments: [
        #"{"panel":"bar","labels":["Jan","Feb"],"values":[42,87]}"#,
        #"{"type":"column","data":[{"label":"Jan","value":"42%"},{"label":"Feb","value":"87%"}]}"#,
        #"{"panel":"chart","chart_type":"bar","data":{"labels":["Jan","Feb"],"datasets":[{"data":[42,87]}]}}"#,
    ])
    func chartsInTheWaysModelsWriteThem(source: String) throws {
        let json = try #require(JSON.parse(source))
        let card = try #require(Card(json))
        guard case .chart(.bar, let points, let labels, _) = card.content else { Issue.record("no chart"); return }
        #expect(points.map(\.value) == [42, 87])
        #expect(labels == ["Jan", "Feb"])
    }

    @Test func tablesOfListsAndOfRecords() throws {
        let lists = try #require(Card(["panel": "table", "columns": ["A", "B"], "rows": [["1", 2], ["3"]]]))
        #expect(lists.content == .table(columns: ["A", "B"], rows: [["1", "2"], ["3", ""]]))
        let records = try #require(Card(["panel": "table", "columns": ["a"], "rows": [["a": true]]]))
        #expect(records.content == .table(columns: ["a"], rows: [["✓"]]))
    }

    @Test func aKindWithoutADrawingStillSaysWhatItHolds() throws {
        let card = try #require(Card(["panel": "weather", "data": ["location": "Paris", "current": ["temp": 21]]]))
        #expect(card.content == .values([.init(label: "Temp", value: "21"), .init(label: "Location", value: "Paris")]))
    }

    @Test func onlyWebAddressesAreLinks() {
        #expect(Card(["panel": "image", "url": "javascript:alert(1)"]) == nil)
        #expect(Card(["panel": "web", "results": [["title": "x", "url": "file:///etc/passwd"]]]) == nil)
    }

    @Test func modelsSayWhatTheyAre() {
        let list = ModelList(["groups": [["id": "local", "label": "On this computer", "models": [
            ["spec": "qwen4:35b", "name": "Qwen4 35B", "size": 22_000_000_000, "fit": "good", "sees": true]]]]])
        #expect(list.groups[0].models[0].facts == "22.0 GB · Runs well · Sees pictures")
        #expect(list.name(of: "magnitude:hf:org/Some-Model") == "Some-Model")
        #expect(Model.company("anthropic:claude-opus-5-6") == "Anthropic")
        #expect(Model.company("qwen4:35b") == nil)
    }

    @Test func memoryGoesByEveryNameOfAModel() {
        let memory = Memory(["models": [["name": "gemma4:latest", "also": ["gemma4:12b"], "state": "loaded"]]])
        #expect(memory.state(of: "gemma4") == "loaded")
        #expect(memory.state(of: "ollama:gemma4:12b") == "loaded")
        #expect(!memory.isChanging)
    }
}
