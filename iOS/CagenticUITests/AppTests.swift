import XCTest

/// The app the way a finger uses it. The demo needs nothing; the others talk to a real gateway that
/// `iOS/tests/gateway.py` started, over the encrypted way a phone takes.
final class AppTests: XCTestCase {
    @MainActor private lazy var app: XCUIApplication = {
        let app = XCUIApplication()
        app.launchArguments = ["-fresh"]
        return app
    }()

    override func setUp() { continueAfterFailure = false }

    @MainActor private func see(_ element: XCUIElement, _ seconds: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        if element.waitForExistence(timeout: seconds) { return }
        // What was on the screen instead: a run on a Mac is long, so it has to say it the first time.
        shot("failed-line-\(line)")
        print(app.debugDescription)
        XCTFail("\(element) never came", file: file, line: line)
    }

    @MainActor private func text(containing words: String) -> XCUIElement {
        app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", words)).firstMatch
    }

    /// Written to a folder on the Mac; the workflow passes it on.
    @MainActor private func shot(_ name: String) {
        guard let folder = ProcessInfo.processInfo.environment["CAGENTIC_SHOTS"], folder.hasPrefix("/") else { return }
        Thread.sleep(forTimeInterval: 0.8)
        let picture = XCUIScreen.main.screenshot().pngRepresentation
        try? picture.write(to: URL(fileURLWithPath: folder).appendingPathComponent(name + ".png"))
    }

    @MainActor private func send(_ words: String) {
        let field = app.textFields["message"].exists ? app.textFields["message"] : app.textViews["message"]
        see(field)
        field.tap()
        // While a slow Mac is still moving the chat in, the first tap can go past the field.
        if !app.keyboards.firstMatch.waitForExistence(timeout: 10) { field.tap() }
        field.typeText(words)
        app.buttons["Send"].tap()
    }

    @MainActor func testTheDemo() {
        app.launch()
        see(app.buttons["Try the demo"])
        shot("1-welcome")
        app.buttons["Try the demo"].tap()
        let idea = app.buttons["Tidy up my Downloads folder"]
        see(idea)
        shot("2-store-new-chat")
        idea.tap()
        see(app.buttons["allow"])
        shot("3-store-approval")
        Thread.sleep(forTimeInterval: 1)
        app.buttons["allow"].tap()
        see(text(containing: "21 pictures"), 30)
        see(app.buttons["Answer again"], 30)
        shot("4-store-reply")
        app.navigationBars.buttons.firstMatch.tap()
        see(app.buttons["New chat"])
        shot("5-store-chats")
        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Dinner for six")).firstMatch.tap()
        see(text(containing: "the bag from last week"))
        shot("9-store-saved-chat")
        app.navigationBars.buttons.firstMatch.tap()
        see(app.buttons["New chat"])
        app.buttons["New chat"].tap()
        see(app.buttons["Compare my last four weeks of running"])
        app.buttons["Compare my last four weeks of running"].tap()
        see(text(containing: "5:40 per km"), 30)
        see(app.buttons["Answer again"], 30)
        shot("6-store-chart")
        app.buttons["model"].tap()
        see(app.staticTexts["Demo model"])
        shot("7-models")
        app.buttons["Close"].firstMatch.tap()
        app.navigationBars.buttons.firstMatch.tap()
        see(app.buttons["Settings"])
        app.buttons["Settings"].tap()
        see(app.buttons["Leave the demo"])
        shot("8-settings")
        app.buttons["Leave the demo"].tap()
        see(app.buttons["Connect your computer"])
    }

    /// Dark, and with the letters of somebody who needs them large.
    @MainActor func testDarkAndLarge() {
        app.launchArguments += ["-look", "dark", "-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityL"]
        app.launch()
        see(app.buttons["Try the demo"])
        shot("21-large-welcome")
        app.buttons["Try the demo"].tap()
        let idea = app.buttons["Tidy up my Downloads folder"]
        see(idea)
        shot("22-large-new-chat")
        idea.tap()
        see(app.buttons["allow"])
        shot("23-large-approval")
        Thread.sleep(forTimeInterval: 1)
        app.buttons["allow"].tap()
        see(app.buttons["Answer again"], 30)
        shot("24-large-reply")
    }

    @MainActor func testARealComputer() throws {
        let link = ProcessInfo.processInfo.environment["CAGENTIC_LINK"] ?? ""
        try XCTSkipUnless(link.hasPrefix("cagentic://"), "no gateway was started")
        app.launchEnvironment["CAGENTIC_LINK"] = link
        app.launch()
        see(app.alerts.buttons["Connect"])
        app.alerts.buttons["Connect"].tap()
        // iOS may ask about the local network; the simulator mostly doesn't.
        let system = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if system.alerts.buttons["Allow"].waitForExistence(timeout: 3) { system.alerts.buttons["Allow"].tap() }
        see(app.buttons["model"], 40)

        send("hi there")
        see(text(containing: "Hello from the fake model."), 30)
        see(app.buttons["Answer again"], 30)
        shot("11-real-reply")

        send("please write the file")
        see(app.buttons["allow"], 30)
        shot("12-real-approval")
        Thread.sleep(forTimeInterval: 1)
        app.buttons["allow"].tap()
        see(text(containing: "Wrote hello.txt."), 30)

        app.buttons["Answer again"].firstMatch.tap()
        see(app.buttons["allow"], 30)
        Thread.sleep(forTimeInterval: 1)
        app.buttons["Don’t allow"].tap()
        see(text(containing: "2 of 2"), 30)
        shot("13-versions")
        app.buttons["Earlier version"].tap()
        see(text(containing: "Wrote hello.txt."))

        // Put away and opened again, it is still paired and has the chat.
        app.terminate()
        app.launchArguments = []
        app.launchEnvironment = [:]
        app.launch()
        see(app.buttons["model"], 30)
        app.navigationBars.buttons.firstMatch.tap()
        let row = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Greeting the fake model")).firstMatch
        see(row, 30)
        sleep(1)  // the bar is still turning from the chat's buttons into the list's
        shot("14-real-chats")
        row.tap()
        see(text(containing: "Hello from the fake model."), 30)
    }
}
