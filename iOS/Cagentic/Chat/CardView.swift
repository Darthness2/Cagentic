import Charts
import MapKit
import SwiftUI

struct CardView: View {
    let card: Card
    /// A button in a card speaks for the person.
    var say: (String) -> Void
    @State private var ticked: Set<Int> = []
    @State private var typed: [String: String] = [:]
    @State private var said = false
    @Environment(\.openURL) private var openURL

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if !card.title.isEmpty || !heading.isEmpty {
                HStack(alignment: .firstTextBaseline) {
                    Text(card.title).font(.headline)
                    Spacer()
                    Text(heading).font(.subheadline).foregroundStyle(.secondary)
                }
            }
            content
        }
        .card()
        .contextMenu { Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = card.text } }
    }

    private var heading: String {
        if case .metric = card.content { return "" }
        return card.unit
    }

    @ViewBuilder private var content: some View {
        switch card.content {
        case .values(let items):
            ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                HStack(alignment: .firstTextBaseline) {
                    Text(item.label).foregroundStyle(.secondary)
                    Spacer()
                    Text(item.value).fontWeight(.medium).multilineTextAlignment(.trailing)
                }
            }
        case .metric(let value, let sub, let trend):
            VStack(alignment: .leading, spacing: 2) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(value).font(.largeTitle.weight(.semibold)).monospacedDigit()
                    Text(card.unit).font(.title3).foregroundStyle(.secondary)
                    if trend == "up" || trend == "down" {
                        Image(systemName: trend == "up" ? "arrow.up.right" : "arrow.down.right").foregroundStyle(.secondary)
                            .accessibilityLabel(trend == "up" ? "rising" : "falling")
                    }
                }
                if !sub.isEmpty { Text(sub).font(.subheadline).foregroundStyle(.secondary) }
            }
        case .list(let items):
            ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                HStack(alignment: .firstTextBaseline, spacing: 10) { Text("•").foregroundStyle(.secondary); Text(item) }
            }
        case .checklist(let items):
            ForEach(Array(items.enumerated()), id: \.offset) { index, item in
                Button { ticked.formSymmetricDifference([index]) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Image(systemName: ticked.contains(index) ? "checkmark.circle.fill" : "circle")
                        Text(item).strikethrough(ticked.contains(index)).multilineTextAlignment(.leading)
                        Spacer(minLength: 0)
                    }
                    .frame(minHeight: 32).contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(ticked.contains(index) ? .isSelected : [])
            }
        case .table(let columns, let rows): table(columns, rows)
        case .chart(let kind, let points, let labels, let series): chart(kind, points, labels, series)
        case .progress(let items):
            ForEach(items) { item in
                VStack(alignment: .leading, spacing: 4) {
                    HStack { Text(item.label); Spacer(); Text("\(Int(item.value)) %").monospacedDigit().foregroundStyle(.secondary) }
                    ProgressView(value: item.value, total: 100).tint(Look.ink)
                }
            }
        case .picture(let url, let caption):
            // Loading it tells that server who is looking, so it waits for a tap.
            Button { openURL(url) } label: {
                Label(caption.isEmpty ? url.host() ?? "Open the picture" : caption, systemImage: "photo").frame(minHeight: 44)
            }
        case .links(let links):
            ForEach(Array(links.enumerated()), id: \.offset) { _, link in
                Button { openURL(link.url) } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(link.title).fontWeight(.medium).multilineTextAlignment(.leading)
                        Text(link.url.host() ?? "").font(.footnote).foregroundStyle(.secondary)
                        if !link.snippet.isEmpty {
                            Text(link.snippet).font(.subheadline).foregroundStyle(.secondary).lineLimit(3).multilineTextAlignment(.leading)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(.isLink)
            }
        case .notice(let level, let text):
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                if level != "info" && !level.isEmpty {
                    Image(systemName: "exclamationmark.triangle").foregroundStyle(level == "warn" ? Look.careful : Look.bad)
                }
                Text(text)
            }
        case .place(let latitude, let longitude, let label):
            let place = CLLocationCoordinate2D(latitude: latitude, longitude: longitude)
            Map(initialPosition: .region(MKCoordinateRegion(center: place, latitudinalMeters: 3000, longitudinalMeters: 3000)), interactionModes: []) {
                Marker(label, coordinate: place)
            }
            .frame(height: 180).clipShape(.rect(cornerRadius: 12))
            Button("Open in Maps") {
                if let url = URL(string: query("https://maps.apple.com/", ["ll": "\(latitude),\(longitude)", "q": label])) { openURL(url) }
            }
            .frame(minHeight: 32)
        case .choices(let choices):
            ForEach(Array(choices.enumerated()), id: \.offset) { _, choice in
                Button(choice.label) { said = true; say(choice.says) }.buttonStyle(.side).disabled(said)
            }
        case .form(let fields, let template, let button):
            ForEach(fields, id: \.name) { field in
                TextField(field.placeholder.isEmpty ? field.label : field.placeholder, text: Binding(get: { typed[field.name] ?? "" }, set: { typed[field.name] = $0 }), prompt: Text(field.label))
                    .padding(12).background(Look.ink.opacity(0.06), in: .rect(cornerRadius: 12))
            }
            Button(button) {
                said = true
                say(fields.reduce(template) { $0.replacingOccurrences(of: "{\($1.name)}", with: typed[$1.name] ?? "") })
            }
            .buttonStyle(.main)
            .disabled(said || fields.contains { (typed[$0.name] ?? "").trimmingCharacters(in: .whitespaces).isEmpty })
        }
    }

    private func table(_ columns: [String], _ rows: [[String]]) -> some View {
        ScrollView(.horizontal) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: Look.Space.medium, verticalSpacing: 10) {
                if !columns.isEmpty {
                    GridRow { ForEach(Array(columns.enumerated()), id: \.offset) { Text($1).fontWeight(.semibold) } }
                    Divider()
                }
                ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                    GridRow { ForEach(Array(row.enumerated()), id: \.offset) { Text($1).monospacedDigit() } }
                }
            }
            .font(.subheadline)
        }
        .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
    }

    @ViewBuilder private func chart(_ kind: Card.Chart, _ points: [Card.Point], _ labels: [String], _ series: [String]) -> some View {
        let shades = series.indices.map { Look.greys[$0 % Look.greys.count] }
        switch kind {
        case .bar:
            Chart(points) { point in
                BarMark(x: .value("Name", point.label), y: .value("Value", point.value), width: .ratio(0.62))
                    .foregroundStyle(by: .value("Series", point.series))
                    .position(by: .value("Series", point.series))
                    .cornerRadius(4)
                    .annotation(position: .top) {
                        if series.count == 1, points.count <= 8 {
                            Text(Card.shown(.number(point.value))).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                        }
                    }
            }
            .chartForegroundStyleScale(domain: series, range: shades)
            .chartLegend(series.count > 1 ? .visible : .hidden)
            .chartXScale(domain: labels)
            .chartXAxis { AxisMarks { AxisValueLabel() } }
            .chartYAxis(series.count == 1 && points.count <= 8 ? .hidden : .automatic)
            .frame(height: 200)
        case .line:
            Chart(points) { point in
                LineMark(x: .value("Name", point.label), y: .value("Value", point.value))
                    .foregroundStyle(by: .value("Series", point.series))
                    .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
            }
            .chartForegroundStyleScale(domain: series, range: shades)
            .chartLegend(series.count > 1 ? .visible : .hidden)
            .chartXScale(domain: labels)
            .chartXAxis { AxisMarks(values: .automatic(desiredCount: 5)) }
            .frame(height: 200)
        case .pie:
            let total = points.reduce(0) { $0 + $1.value }
            Chart(points) { point in
                SectorMark(angle: .value("Value", point.value), innerRadius: .ratio(0.62), angularInset: 1.5)
                    .foregroundStyle(Look.greys[point.id % Look.greys.count])
            }
            .frame(height: 170)
            ForEach(points) { point in
                HStack(spacing: 10) {
                    Circle().fill(Look.greys[point.id % Look.greys.count]).frame(width: 10, height: 10)
                    Text(point.label)
                    Spacer()
                    Text("\(Card.shown(.number(point.value))) (\(Int((point.value / total * 100).rounded())) %)").monospacedDigit().foregroundStyle(.secondary)
                }
                .font(.subheadline)
            }
        }
    }
}
