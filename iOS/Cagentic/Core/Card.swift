import Foundation

/// A card in a reply: a chart, a table, a few numbers, buttons.
///
/// A model is told one shape per kind and writes another now and then (rows as records, "75%"
/// where 75 belongs), so the common ones are read as well. What can't be read is no card, and its
/// text is shown as the code block it is: nothing a model wrote disappears.
nonisolated struct Card: Equatable, Sendable {
    nonisolated struct Value: Equatable, Sendable {
        var label: String
        var value: String
    }
    nonisolated struct Point: Identifiable, Equatable, Sendable {
        var id: Int
        var series: String
        var label: String
        var value: Double
    }
    nonisolated struct Link: Equatable, Sendable {
        var title: String
        var url: URL
        var snippet: String
    }
    nonisolated struct Choice: Equatable, Sendable {
        var label: String
        var says: String
    }
    nonisolated struct Field: Equatable, Sendable {
        var name: String
        var label: String
        var placeholder: String
    }
    enum Chart: Sendable { case bar, line, pie }
    enum Content: Equatable, Sendable {
        case values([Value])
        case metric(value: String, sub: String, trend: String)
        case list([String])
        case checklist([String])
        case table(columns: [String], rows: [[String]])
        case chart(Chart, [Point], labels: [String], series: [String])
        case progress([Point])
        case picture(URL, caption: String)
        case links([Link])
        case notice(level: String, text: String)
        case place(latitude: Double, longitude: Double, label: String)
        case choices([Choice])
        case form([Field], template: String, button: String)
    }

    var title: String
    var unit: String
    var content: Content

    private static let kinds = [
        "column": "bar", "columns": "bar", "bars": "bar", "barchart": "bar", "histogram": "bar",
        "area": "line", "lines": "line", "linechart": "line", "donut": "pie", "doughnut": "pie",
        "piechart": "pie", "kpi": "metric", "gauge": "metric", "number": "metric", "stat": "stats",
        "links": "web", "search": "web", "location": "map", "notice": "alert", "warning": "alert",
        "buttons": "actions", "options": "choices", "choice": "choices", "input": "form",
        "todo": "checklist", "todos": "checklist",
    ]

    init?(_ json: JSON) {
        var json = json
        if case .object(let inner) = json["data"] {  // the tool show_widget has it in a field of its own
            json = .object(inner.merging(json.fields) { _, outer in outer })
        }
        var kind = Self.word(json["panel"].isNull ? json["type"].text : json["panel"].text)
        if kind == "chart" || kind == "graph" {
            kind = Self.word(Self.first(json, "chart_type", "chartType", "kind", "type").text)
        }
        kind = Self.kinds[kind] ?? kind
        title = json["title"].text
        unit = Self.first(json, "unit", "units").text
        switch kind {
        case "stats":
            let items = Self.first(json, "items", "stats", "data").list.map {
                Value(label: Self.name($0), value: Self.shown(Self.first($0, "value", "val")))
            }
            guard !items.isEmpty else { return nil }
            content = .values(items)
        case "metric":
            let value = Self.shown(Self.first(json, "value", "data"))
            guard !value.isEmpty else { return nil }
            content = .metric(value: value, sub: json["sub"].text, trend: json["trend"].text)
        case "list", "checklist":
            let items = Self.first(json, "items", "list", "steps", "tasks", "data").list.map(Self.name)
                .filter { !$0.isEmpty }
            guard !items.isEmpty else { return nil }
            content = kind == "list" ? .list(items) : .checklist(items)
        case "table":
            guard let table = Self.table(json) else { return nil }
            content = table
        case "bar", "line", "pie":
            guard let chart = Self.chart(json, kind == "bar" ? .bar : kind == "line" ? .line : .pie)
            else { return nil }
            content = chart
        case "progress":
            let items = json["items"].list.enumerated().compactMap { index, item -> Point? in
                guard let value = Self.number(Self.first(item, "pct", "value", "percent")) else { return nil }
                return Point(id: index, series: "", label: Self.name(item), value: min(max(value, 0), 100))
            }
            guard !items.isEmpty else { return nil }
            content = .progress(items)
        case "image":
            guard let url = Self.web(Self.first(json, "url", "src", "image")) else { return nil }
            content = .picture(url, caption: json["caption"].text)
        case "web":
            let links = Self.first(json, "results", "items", "links").list.compactMap { item -> Link? in
                guard let url = Self.web(Self.first(item, "url", "link", "href")) else { return nil }
                let name = Self.name(item)
                return Link(title: name.isEmpty ? url.host() ?? "" : name, url: url, snippet: item["snippet"].text)
            }
            guard !links.isEmpty else { return nil }
            content = .links(links)
        case "alert":
            let text = Self.first(json, "text", "message", "body").text
            guard !text.isEmpty || !title.isEmpty else { return nil }
            content = .notice(level: json["level"].text, text: text)
        case "map":
            guard let latitude = Self.number(Self.first(json, "lat", "latitude")), abs(latitude) <= 90,
                  let longitude = Self.number(Self.first(json, "lon", "lng", "longitude")), abs(longitude) <= 180
            else { return nil }
            content = .place(latitude: latitude, longitude: longitude, label: json["label"].text)
        case "actions":
            let buttons = Self.first(json, "buttons", "actions", "items").list.map { item in
                let label = Self.name(item), says = Self.first(item, "prompt", "value").text
                return Choice(label: label, says: says.isEmpty ? label : says)
            }.filter { !$0.label.isEmpty }
            guard !buttons.isEmpty else { return nil }
            content = .choices(buttons)
        case "choices":
            let prompt = json["prompt"].text
            let options = Self.first(json, "options", "choices", "items").list.map(Self.name)
                .filter { !$0.isEmpty }
            guard !options.isEmpty else { return nil }
            content = .choices(options.map { Choice(label: $0, says: prompt + $0) })
        case "form":
            let fields = json["fields"].list.enumerated().map { index, item in
                let name = Self.first(item, "name", "id", "key").text
                let label = Self.first(item, "label", "name").text
                return Field(name: name.isEmpty ? String(index) : name, label: label, placeholder: item["placeholder"].text)
            }
            guard !fields.isEmpty else { return nil }
            let template = json["submit"].text
            content = .form(
                fields, template: template.contains("{") ? template : fields.map { "\($0.label): {\($0.name)}" }.joined(separator: "\n"),
                button: json["button"].text.isEmpty ? "Send" : json["button"].text)
        default:
            guard let plain = Self.anything(json) else { return nil }
            content = plain
        }
    }

    /// The card as text, for Copy and VoiceOver.
    var text: String {
        let inner: String = switch content {
        case .values(let items): items.map { "\($0.label): \($0.value)" }.joined(separator: "\n")
        case .metric(let value, let sub, _): [value + (unit.isEmpty ? "" : " " + unit), sub].filter { !$0.isEmpty }.joined(separator: "\n")
        case .list(let items), .checklist(let items): items.map { "- " + $0 }.joined(separator: "\n")
        case .table(let columns, let rows): ([columns] + rows).map { $0.joined(separator: "\t") }.joined(separator: "\n")
        case .chart(_, let points, _, _), .progress(let points):
            points.map { point in
                [point.series, point.label].filter { !$0.isEmpty }.joined(separator: ", ") + ": " + Self.shown(.number(point.value))
            }.joined(separator: "\n")
        case .picture(let url, let caption): [caption, url.absoluteString].filter { !$0.isEmpty }.joined(separator: "\n")
        case .links(let links): links.map { "\($0.title)\n\($0.url.absoluteString)" }.joined(separator: "\n")
        case .notice(_, let text): text
        case .place(let latitude, let longitude, let label): "\(label) \(latitude), \(longitude)"
        case .choices(let choices): choices.map { "- " + $0.label }.joined(separator: "\n")
        case .form(let fields, _, _): fields.map(\.label).joined(separator: "\n")
        }
        return [title, inner].filter { !$0.isEmpty }.joined(separator: "\n")
    }

    // MARK: - Reading

    private static func word(_ text: String) -> String {
        text.lowercased().filter { $0.isLetter }
    }

    private static func first(_ json: JSON, _ keys: String...) -> JSON {
        for key in keys where !json[key].isNull && json[key] != .string("") { return json[key] }
        return .null
    }

    private static func name(_ json: JSON) -> String {
        json.fields.isEmpty ? shown(json) : first(json, "label", "name", "title", "text").text
    }

    static func shown(_ json: JSON) -> String {
        switch json {
        case .number(let value):
            return value.formatted(
                .number.precision(.fractionLength(0...2)).grouping(abs(value) >= 10_000 ? .automatic : .never)
                    .locale(Locale(identifier: "en_US")))
        case .bool(let value): return value ? "✓" : "✗"
        default: return json.text
        }
    }

    static func number(_ json: JSON) -> Double? {
        if let value = json.double { return value.isFinite ? value : nil }
        let digits = json.text.filter { $0.isNumber || $0 == "." || $0 == "-" }
        return json.text.contains(where: \.isNumber) ? Double(digits) : nil
    }

    private static func web(_ json: JSON) -> URL? {
        guard let url = URL(string: json.text), url.scheme == "https" || url.scheme == "http" else { return nil }
        return url
    }

    /// The weather, a share price, the day's events: what it says, without a drawing of its own.
    private static func anything(_ json: JSON) -> Content? {
        let skipped: Set<String> = ["panel", "type", "title", "data", "chart"]
        for key in json.fields.keys.sorted() {
            let rows = json[key].list
            if let first = rows.first, !first.fields.isEmpty {
                let columns = first.fields.keys.sorted()
                let heads = columns.map { $0.replacingOccurrences(of: "_", with: " ").capitalized }
                return .table(columns: heads, rows: rows.map { row in columns.map { shown(row[$0]) } })
            }
        }
        var values: [Value] = []
        func read(_ fields: [String: JSON]) {
            for key in fields.keys.sorted() where !skipped.contains(key) {
                let value = fields[key] ?? .null
                if !value.fields.isEmpty { read(value.fields) } else if !shown(value).isEmpty {
                    values.append(Value(label: key.replacingOccurrences(of: "_", with: " ").capitalized, value: shown(value)))
                }
            }
        }
        read(json.fields)
        return values.isEmpty ? nil : .values(values)
    }

    private static func table(_ json: JSON) -> Content? {
        var columns = first(json, "columns", "headers").list.map(name)
        let source = first(json, "rows", "data", "items").list
        var rows: [[String]] = []
        for row in source {
            if case .object(let fields) = row {
                if columns.isEmpty { columns = fields.keys.sorted() }
                rows.append(columns.map { shown(fields[$0] ?? .null) })
            } else {
                rows.append(row.list.map(shown))
            }
        }
        let width = max(columns.count, rows.map(\.count).max() ?? 0)
        guard width > 0, !rows.isEmpty else { return nil }
        func filled(_ row: [String]) -> [String] { row + Array(repeating: "", count: width - row.count) }
        return .table(columns: columns.isEmpty ? [] : filled(columns), rows: rows.map(filled))
    }

    private static func chart(_ json: JSON, _ kind: Chart) -> Content? {
        var labels = first(json, "labels", "categories", "x").list.map(shown)
        var sets: [(name: String, values: [JSON])] = []
        let several = first(json, "datasets", "series").list
        if !several.isEmpty {
            sets = several.map { (name($0), first($0, "values", "data").list) }
        } else {
            let values = first(json, "values", "data", "items", "points", "slices").list
            if values.contains(where: { !$0.fields.isEmpty }) {
                labels = values.map { first($0, "label", "name", "x", "category", "date").text }
                sets = [("", values.map { first($0, "value", "y", "values") })]
            } else {
                sets = [("", values)]
            }
        }
        let width = sets.map(\.values.count).max() ?? 0
        if labels.count < width { labels += (labels.count..<width).map { String($0 + 1) } }
        // Two columns of the same name would be one: Swift Charts goes by the label.
        var seen: [String: Int] = [:]
        labels = labels.map { label in
            seen[label, default: 0] += 1
            return seen[label]! > 1 ? label + String(repeating: "\u{200B}", count: seen[label]! - 1) : label
        }
        var points: [Point] = []
        for (nth, set) in sets.enumerated() {
            let series = set.name.isEmpty && sets.count > 1 ? "\(nth + 1)" : set.name
            for (index, raw) in set.values.enumerated() {
                let value = raw.fields.isEmpty ? number(raw) : number(first(raw, "y", "value"))
                guard let value, kind != .pie || value > 0 else { continue }
                points.append(Point(id: points.count, series: series, label: labels[index], value: value))
            }
            if kind == .pie { break }
        }
        guard !points.isEmpty else { return nil }
        var names: [String] = []
        for point in points where !names.contains(point.series) { names.append(point.series) }
        return .chart(kind, points, labels: labels, series: names)
    }

}

/// A reply's text, cut where a card stands in it.
nonisolated enum Segment: Equatable, Sendable {
    case text(String)
    case card(Card)
    /// A card that is still being written.
    case drawing

    static func split(_ text: String) -> [Segment] {
        guard text.contains("```hud") else { return [.text(text)] }
        var found: [Segment] = []
        var plain: [String] = []
        var block: [String]?
        func flush() {
            let text = plain.joined(separator: "\n")
            if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { found.append(.text(text)) }
            plain = []
        }
        for line in text.components(separatedBy: "\n") {
            let bare = line.trimmingCharacters(in: .whitespaces)
            if let inside = block {
                if bare.hasPrefix("```") {
                    block = nil
                    let source = inside.joined(separator: "\n")
                    if let json = JSON.parse(source), let card = Card(json) {
                        flush()
                        found.append(.card(card))
                    } else {
                        plain += ["```json"] + inside + ["```"]
                    }
                } else {
                    block = inside + [line]
                }
            } else if bare.lowercased() == "```hud" {
                block = []
            } else {
                plain.append(line)
            }
        }
        flush()
        if block != nil { found.append(.drawing) }
        return found
    }
}
