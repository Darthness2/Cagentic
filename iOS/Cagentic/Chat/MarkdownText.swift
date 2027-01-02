import Foundation
import SwiftUI
import UIKit

/// A small, native Markdown renderer tuned for chat transcripts.
///
/// Foundation's `AttributedString` handles inline Markdown while this view owns
/// block-level layout so code, lists, and quotations remain useful SwiftUI
/// controls instead of becoming one undifferentiated text run.
struct MarkdownText: View {
    let source: String

    @State private var renderedDocument: RenderedMarkdownDocument?
    @State private var pendingSource = ""
    @State private var parsingTask: Task<Void, Never>?
    @State private var parserGeneration = UUID()

    init(_ source: String) {
        self.source = source
    }

    var body: some View {
        renderedContent
            .onChange(of: source, initial: true) { _, newSource in
                enqueueForRendering(newSource)
            }
            .onDisappear {
                parserGeneration = UUID()
                parsingTask?.cancel()
                parsingTask = nil
            }
            .transaction { transaction in
                transaction.animation = nil
            }
    }

    @ViewBuilder
    private var renderedContent: some View {
        if let renderedDocument,
           source.hasPrefix(renderedDocument.source)
        {
            let split = Self.streamingSplit(source: source, parsed: renderedDocument)
            VStack(alignment: .leading, spacing: 12) {
                ForEach(split.settled) { block in
                    MarkdownBlockView(block: block)
                }
                // A second ForEach rather than one merged list: these blocks are re-derived on
                // every repaint, and keeping them in their own identity space stops a settled
                // block's view being torn down each time the tail is re-parsed.
                ForEach(split.pending) { block in
                    MarkdownBlockView(block: block)
                }
            }
        } else {
            plainText
        }
    }

    /// The blocks that cannot change any more, and the ones still being written.
    ///
    /// Markdown is parsed off the main actor, so the view always holds a slightly stale document
    /// plus whatever has streamed in since. Rendering that remainder as loose text underneath is
    /// what made every new word appear below the message and then jump into place — and the block
    /// winking in and out changed the message's height several times a second, bouncing the whole
    /// pinned transcript.
    ///
    /// The remainder is re-parsed instead, starting from the *beginning of the last block* rather
    /// than from where the stale parse stopped. That is the part that matters: from the end of the
    /// parse, "| 3 | 4 |" is a paragraph and a line of code is prose, because the context that
    /// makes them a table row and a code line is behind them. From the start of the block, they
    /// render exactly as they will once the real parse catches up, so nothing moves when it does.
    fileprivate struct StreamingSplit {
        var settled: [MarkdownBlock] = []
        var pending: [MarkdownBlock] = []
    }

    fileprivate static func streamingSplit(
        source: String,
        parsed: RenderedMarkdownDocument
    ) -> StreamingSplit {
        let blocks = parsed.document.blocks
        // Nothing has arrived since the parse, so every block is final.
        guard source.count > parsed.source.count, let last = blocks.last else {
            return StreamingSplit(settled: blocks)
        }
        let lines = MarkdownDocument.lines(of: source)
        guard last.startLine < lines.count else {
            return StreamingSplit(settled: blocks)
        }
        // `source` begins with `parsed.source`, so a line index from one is valid in the other.
        let region = lines[last.startLine...].joined(separator: "\n")
        return StreamingSplit(
            settled: Array(blocks.dropLast()),
            pending: MarkdownDocument.parse(region).blocks
        )
    }

    private func enqueueForRendering(_ newSource: String) {
        pendingSource = newSource
        guard parsingTask == nil else { return }

        let generation = UUID()
        parserGeneration = generation
        parsingTask = Task {
            while !Task.isCancelled {
                let candidate = pendingSource
                guard !candidate.isEmpty else {
                    renderedDocument = nil
                    break
                }

                let document = await MarkdownDocument.parseOffMain(candidate)
                guard !Task.isCancelled else { break }
                renderedDocument = RenderedMarkdownDocument(
                    source: candidate,
                    document: document
                )
                guard pendingSource != candidate else { break }
            }

            guard parserGeneration == generation else { return }
            parsingTask = nil
        }
    }

    private var plainText: some View {
        Text(source)
            .font(.body)
            .foregroundStyle(Color.primary)
            .tint(Look.ink)
            .lineSpacing(4)
            .fixedSize(horizontal: false, vertical: true)
    }
}

private nonisolated struct RenderedMarkdownDocument: Equatable, Sendable {
    let source: String
    let document: MarkdownDocument
}

private struct MarkdownBlockView: View {
    let block: MarkdownBlock

    var body: some View {
        switch block.content {
        case let .paragraph(text):
            InlineMarkdownText(text, font: .body)
                .lineSpacing(4)

        case let .heading(level, text):
            InlineMarkdownText(text, font: headingFont(for: level))
                .padding(.top, level == 1 ? Look.Space.small : 0)
                .accessibilityAddTraits(.isHeader)

        case let .list(items):
            VStack(alignment: .leading, spacing: Look.Space.small) {
                ForEach(items) { item in
                    MarkdownListRow(item: item)
                }
            }

        case let .table(table):
            MarkdownTableView(table: table)

        case let .math(equation):
            MarkdownMathBlock(equation: equation)

        case let .quote(text):
            HStack(alignment: .top, spacing: 12) {
                Divider()
                    .overlay(Look.line)
                    .frame(width: 3)
                    .accessibilityHidden(true)

                InlineMarkdownText(text, font: .body.italic())
                    .foregroundStyle(Color.secondary)
                    .lineSpacing(4)
            }
            .padding(.vertical, 2)
            .frame(maxWidth: .infinity, alignment: .leading)

        case let .code(language, code):
            MarkdownCodeBlock(language: language, code: code)
        }
    }

    private func headingFont(for level: Int) -> Font {
        switch level {
        case 1:
            Font.title2.weight(.semibold)
        case 2:
            Font.title3.weight(.semibold)
        default:
            Font.headline
        }
    }
}

private struct InlineMarkdownText: View {
    private let font: Font
    private let renderedText: AttributedString

    init(_ inline: InlineMarkdown, font: Font) {
        self.font = font
        var attributed = inline.value
        Self.style(&attributed)
        renderedText = attributed
    }

    var body: some View {
        Text(renderedText)
            .font(font)
            .foregroundStyle(Color.primary)
            .tint(Look.ink)
            .fixedSize(horizontal: false, vertical: true)
            .transaction { transaction in
                transaction.animation = nil
            }
    }

    private static func style(_ attributed: inout AttributedString) {
        let codeRanges = attributed.runs.compactMap { run in
            run.inlinePresentationIntent?.contains(.code) == true ? run.range : nil
        }
        let linkRanges = attributed.runs.compactMap { run in
            run.link == nil ? nil : run.range
        }

        for range in codeRanges {
            attributed[range].font = .system(.callout, design: .monospaced)
            attributed[range].foregroundColor = Color.primary
            attributed[range].backgroundColor = Look.quiet
        }
        for range in linkRanges {
            attributed[range].foregroundColor = Look.ink
            attributed[range].underlineStyle = .single
        }
    }
}

private nonisolated struct InlineMarkdown: Equatable, Sendable {
    let source: String
    let value: AttributedString

    static func parse(_ source: String) -> InlineMarkdown {
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace
        )
        var value = AttributedString()
        for segment in mathSegments(in: source) {
            switch segment {
            case .markdown(let text):
                value += (try? AttributedString(markdown: text, options: options))
                    ?? AttributedString(text)
            case .math(let equation):
                var attributed = AttributedString(normalizedMath(equation))
                attributed.inlinePresentationIntent = .emphasized
                value += attributed
            }
        }
        return InlineMarkdown(source: source, value: value)
    }

    static func normalizedMath(_ source: String) -> String {
        let replacements = [
            "\\times": "×",
            "\\cdot": "·",
            "\\leq": "≤",
            "\\le": "≤",
            "\\geq": "≥",
            "\\ge": "≥",
            "\\neq": "≠",
            "\\infty": "∞",
            "\\sum": "∑",
            "\\prod": "∏",
            "\\sqrt": "√",
            "\\pi": "π",
            "\\theta": "θ",
            "\\Delta": "Δ",
            "\\rightarrow": "→",
            "\\leftarrow": "←",
        ]
        return replacements.reduce(source) { result, replacement in
            result.replacingOccurrences(of: replacement.key, with: replacement.value)
        }
    }

    private static func mathSegments(in source: String) -> [InlineSegment] {
        var result: [InlineSegment] = []
        var markdown = ""
        var index = source.startIndex
        var isInsideCode = false

        func flushMarkdown() {
            guard !markdown.isEmpty else { return }
            result.append(.markdown(markdown))
            markdown = ""
        }

        while index < source.endIndex {
            if source[index] == "`" {
                isInsideCode.toggle()
                markdown.append(source[index])
                index = source.index(after: index)
                continue
            }

            if !isInsideCode, source[index] == "$" {
                let contentStart = source.index(after: index)
                if let closing = source[contentStart...].firstIndex(of: "$"),
                   closing > contentStart,
                   isPlausibleDollarDelimitedMath(
                       in: source,
                       opening: index,
                       closing: closing
                   )
                {
                    flushMarkdown()
                    result.append(.math(String(source[contentStart..<closing])))
                    index = source.index(after: closing)
                    continue
                }
            }

            if !isInsideCode,
               source[index...].hasPrefix("\\("),
               let closing = source[index...].range(of: "\\)")
            {
                let contentStart = source.index(index, offsetBy: 2)
                guard closing.lowerBound > contentStart else {
                    markdown.append(source[index])
                    index = source.index(after: index)
                    continue
                }
                flushMarkdown()
                result.append(.math(String(source[contentStart..<closing.lowerBound])))
                index = closing.upperBound
                continue
            }

            markdown.append(source[index])
            index = source.index(after: index)
        }
        flushMarkdown()
        return result.isEmpty ? [.markdown(source)] : result
    }

    /// Avoid interpreting ordinary prices such as "$5 and $10" as equations.
    private static func isPlausibleDollarDelimitedMath(
        in source: String,
        opening: String.Index,
        closing: String.Index
    ) -> Bool {
        if opening > source.startIndex,
           source[source.index(before: opening)] == "\\"
        {
            return false
        }

        let afterClosing = source.index(after: closing)
        return afterClosing == source.endIndex || !source[afterClosing].isNumber
    }

    private enum InlineSegment {
        case markdown(String)
        case math(String)
    }
}

private struct MarkdownListRow: View {
    let item: MarkdownListItem

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: Look.Space.small) {
            Text(item.marker)
                .font(.body.monospacedDigit())
                .foregroundStyle(Color.secondary)
                .frame(minWidth: 20, alignment: .trailing)
                .accessibilityHidden(true)

            InlineMarkdownText(item.text, font: .body)
                .lineSpacing(4)
        }
        .padding(.leading, CGFloat(item.depth) * Look.Space.medium)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            item.marker == "•" ? item.text.source : "\(item.marker) \(item.text.source)"
        )
    }
}

private struct MarkdownTableView: View {
    @Environment(\.displayScale) private var displayScale

    let table: MarkdownTable

    var body: some View {
        ScrollView(.horizontal) {
            Grid(horizontalSpacing: 0, verticalSpacing: 0) {
                tableRow(table.header, isHeader: true)
                ForEach(table.rows) { row in
                    tableRow(row, isHeader: false)
                }
            }
            .overlay {
                RoundedRectangle(cornerRadius: 12)
                    .stroke(Look.line, lineWidth: 0.75)
            }
            .clipShape(.rect(cornerRadius: 12))
        }
        .scrollIndicators(.hidden)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Table with \(table.rows.count) rows")
    }

    private func tableRow(_ row: MarkdownTableRow, isHeader: Bool) -> some View {
        GridRow {
            ForEach(row.cells) { cell in
                InlineMarkdownText(
                    cell.text,
                    font: isHeader
                        ? .subheadline.weight(.semibold)
                        : .subheadline
                )
                .frame(
                    minWidth: 96,
                    maxWidth: 220,
                    minHeight: 44,
                    alignment: cell.alignment.frameAlignment
                )
                .padding(.horizontal, 12)
                .background(isHeader ? Look.quiet : Look.paper)
                // `Divider()` picks its axis from the layout it is in, and an
                // overlay is not a stack — both of these drew a *horizontal*
                // rule, and the column separator landed vertically centred,
                // striking through the text in every cell. Explicit geometry
                // cannot be re-interpreted by context.
                .overlay(alignment: .trailing) { rule(vertical: true) }
                .overlay(alignment: .bottom) { rule(vertical: false) }
            }
        }
    }

    /// A hairline at the device's real pixel width, matching what `Divider`
    /// would have drawn had it been given the right axis.
    private func rule(vertical: Bool) -> some View {
        let thickness = 1 / max(displayScale, 1)
        return Rectangle()
            .fill(Look.line.opacity(0.7))
            .frame(
                width: vertical ? thickness : nil,
                height: vertical ? nil : thickness
            )
            .frame(
                maxWidth: vertical ? nil : .infinity,
                maxHeight: vertical ? .infinity : nil
            )
    }
}

private struct MarkdownMathBlock: View {
    let equation: String

    var body: some View {
        ScrollView(.horizontal) {
            Text(InlineMarkdown.normalizedMath(equation))
                .font(.body.italic())
                .foregroundStyle(Color.primary)
                .textSelection(.enabled)
                .padding(Look.Space.medium)
        }
        .scrollIndicators(.hidden)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Look.quiet)
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .stroke(Look.line, lineWidth: 0.75)
        }
        .clipShape(.rect(cornerRadius: 12))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Equation")
        .accessibilityValue(equation)
    }
}

private struct MarkdownCodeBlock: View {
    @State private var copied = false

    let language: String?
    let code: String

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: Look.Space.small) {
                Text(languageLabel)
                    .font(.caption)
                    .foregroundStyle(Color.secondary)

                Spacer(minLength: Look.Space.small)

                Button(action: copyCode) {
                    Label(
                        copied ? "Copied" : "Copy",
                        systemImage: copied ? "checkmark" : "doc.on.doc"
                    )
                        .font(.caption.weight(.medium))
                        .foregroundStyle(
                            copied ? Look.good : Color.secondary
                        )
                        .frame(minHeight: 44)
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(copied ? "Code copied" : "Copy code")
            }
            .padding(.leading, 12)
            .padding(.trailing, Look.Space.small)

            Divider()
                .overlay(Look.line)

            ScrollView(.horizontal) {
                Text(code.isEmpty ? " " : code)
                    .font(.system(.footnote, design: .monospaced))
                    .foregroundStyle(Color.primary)
                    .textSelection(.enabled)
                    .padding(12)
            }
            .scrollIndicators(.hidden)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Code block")
            .accessibilityValue(code)
        }
        .background(Look.quiet)
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .stroke(Look.line.opacity(0.9), lineWidth: 0.5)
        }
        .compositingGroup()
        .clipShape(.rect(cornerRadius: 12))
        .sensoryFeedback(.success, trigger: copied) { oldValue, newValue in
            !oldValue && newValue
        }
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(1.6))
            guard !Task.isCancelled else { return }
            copied = false
        }
    }

    private var languageLabel: String {
        guard let language, !language.isEmpty else { return "Code" }
        return language
    }

    private func copyCode() {
        UIPasteboard.general.string = code
        copied = true
        UIAccessibility.post(notification: .announcement, argument: "Code copied")
    }
}

private nonisolated struct MarkdownDocument: Equatable, Sendable {
    var blocks: [MarkdownBlock]

    @concurrent
    static func parseOffMain(_ source: String) async -> MarkdownDocument {
        parse(source)
    }

    static func lines(of source: String) -> [String] {
        source
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map(String.init)
    }

    static func parse(_ source: String) -> MarkdownDocument {
        let lines = lines(of: source)
        var blocks: [MarkdownBlock] = []
        var index = 0
        var blockStart = 0

        func append(_ content: MarkdownBlock.Content) {
            blocks.append(
                MarkdownBlock(id: blocks.count, startLine: blockStart, content: content)
            )
        }

        while index < lines.count {
            let line = lines[index]
            if line.trimmingCharacters(in: .whitespaces).isEmpty {
                index += 1
                continue
            }
            // Captured by `append`, which runs after `index` has moved past the block's body.
            blockStart = index

            if let fence = fenceInfo(in: line) {
                var codeLines: [String] = []
                index += 1
                while index < lines.count, !isClosingFence(lines[index], marker: fence.marker) {
                    codeLines.append(lines[index])
                    index += 1
                }
                if index < lines.count {
                    index += 1
                }
                append(.code(language: fence.language, code: codeLines.joined(separator: "\n")))
                continue
            }

            if let math = mathBlock(in: lines, startingAt: index) {
                append(.math(math.equation))
                index = math.nextIndex
                continue
            }

            if let heading = heading(in: line) {
                append(.heading(level: heading.level, text: InlineMarkdown.parse(heading.text)))
                index += 1
                continue
            }

            if let table = table(in: lines, startingAt: index) {
                append(.table(table.table))
                index = table.nextIndex
                continue
            }

            if quoteText(in: line) != nil {
                var quoteLines: [String] = []
                while index < lines.count, let text = quoteText(in: lines[index]) {
                    quoteLines.append(text)
                    index += 1
                }
                append(.quote(InlineMarkdown.parse(quoteLines.joined(separator: "\n"))))
                continue
            }

            if listItem(in: line) != nil {
                var items: [MarkdownListItem] = []
                while index < lines.count, let item = listItem(in: lines[index]) {
                    items.append(
                        MarkdownListItem(
                            id: items.count,
                            marker: item.marker,
                            depth: item.depth,
                            text: InlineMarkdown.parse(item.text)
                        )
                    )
                    index += 1
                }
                append(.list(items))
                continue
            }

            var paragraphLines: [String] = []
            while index < lines.count, !isBlockBoundary(lines, at: index) {
                paragraphLines.append(lines[index].trimmingCharacters(in: .whitespaces))
                index += 1
            }
            append(.paragraph(InlineMarkdown.parse(paragraphLines.joined(separator: " "))))
        }

        return MarkdownDocument(blocks: blocks)
    }

    private static func fenceInfo(in line: String) -> (marker: String, language: String?)? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        let marker: String
        if trimmed.hasPrefix("```") {
            marker = "```"
        } else if trimmed.hasPrefix("~~~") {
            marker = "~~~"
        } else {
            return nil
        }

        let info = trimmed.dropFirst(marker.count).trimmingCharacters(in: .whitespaces)
        return (marker, info.isEmpty ? nil : info)
    }

    private static func isClosingFence(_ line: String, marker: String) -> Bool {
        line.trimmingCharacters(in: .whitespaces).hasPrefix(marker)
    }

    private static func heading(in line: String) -> (level: Int, text: String)? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        let hashes = trimmed.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes) else { return nil }
        let remainder = trimmed.dropFirst(hashes)
        guard remainder.first == " " else { return nil }
        return (hashes, remainder.dropFirst().trimmingCharacters(in: .whitespaces))
    }

    private static func quoteText(in line: String) -> String? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.first == ">" else { return nil }
        return trimmed.dropFirst().trimmingCharacters(in: .whitespaces)
    }

    private static func listItem(in line: String) -> (marker: String, depth: Int, text: String)? {
        let indentation = line.prefix { $0 == " " || $0 == "\t" }.reduce(0) { count, character in
            count + (character == "\t" ? 4 : 1)
        }
        let depth = min(6, indentation / 2)
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        for marker in ["- ", "* ", "+ "] where trimmed.hasPrefix(marker) {
            return ("•", depth, String(trimmed.dropFirst(marker.count)))
        }
        let digits = trimmed.prefix { $0.isNumber }
        guard !digits.isEmpty, let ordinal = Int(digits) else { return nil }
        let remainder = trimmed.dropFirst(digits.count)
        let marker: String
        if remainder.hasPrefix(". ") {
            marker = ". "
        } else if remainder.hasPrefix(") ") {
            marker = ") "
        } else {
            return nil
        }
        return ("\(ordinal).", depth, String(remainder.dropFirst(marker.count)))
    }

    private static func mathBlock(
        in lines: [String],
        startingAt index: Int
    ) -> (equation: String, nextIndex: Int)? {
        let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("$$"), trimmed.hasSuffix("$$"), trimmed.count > 4 {
            return (String(trimmed.dropFirst(2).dropLast(2)), index + 1)
        }
        let closingMarker: String
        if trimmed == "$$" {
            closingMarker = "$$"
        } else if trimmed == "\\[" {
            closingMarker = "\\]"
        } else {
            return nil
        }

        var equationLines: [String] = []
        var nextIndex = index + 1
        while nextIndex < lines.count {
            if lines[nextIndex].trimmingCharacters(in: .whitespaces) == closingMarker {
                return (equationLines.joined(separator: "\n"), nextIndex + 1)
            }
            equationLines.append(lines[nextIndex])
            nextIndex += 1
        }
        // Streaming output may not have received its closing delimiter yet. Render the partial
        // equation now instead of flashing back to plain text until the final token arrives.
        return (equationLines.joined(separator: "\n"), nextIndex)
    }

    private static func table(
        in lines: [String],
        startingAt index: Int
    ) -> (table: MarkdownTable, nextIndex: Int)? {
        guard index + 1 < lines.count,
              let headerCells = pipeCells(in: lines[index]),
              let separatorCells = pipeCells(in: lines[index + 1]),
              headerCells.count == separatorCells.count,
              !headerCells.isEmpty
        else {
            return nil
        }
        let alignments = separatorCells.map(tableAlignment)
        guard alignments.allSatisfy({ $0 != nil }) else { return nil }
        let resolvedAlignments = alignments.compactMap { $0 }

        func row(_ values: [String], id: Int) -> MarkdownTableRow {
            MarkdownTableRow(
                id: id,
                cells: headerCells.indices.map { column in
                    MarkdownTableCell(
                        id: column,
                        text: InlineMarkdown.parse(column < values.count ? values[column] : ""),
                        alignment: resolvedAlignments[column]
                    )
                }
            )
        }

        var rows: [MarkdownTableRow] = []
        var nextIndex = index + 2
        while nextIndex < lines.count,
              !lines[nextIndex].trimmingCharacters(in: .whitespaces).isEmpty,
              let values = pipeCells(in: lines[nextIndex])
        {
            rows.append(row(values, id: rows.count + 1))
            nextIndex += 1
        }
        return (
            MarkdownTable(header: row(headerCells, id: 0), rows: rows),
            nextIndex
        )
    }

    private static func pipeCells(in line: String) -> [String]? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|") else { return nil }
        let withoutLeading = trimmed.hasPrefix("|") ? String(trimmed.dropFirst()) : trimmed
        let withoutEdges = withoutLeading.hasSuffix("|")
            ? String(withoutLeading.dropLast())
            : withoutLeading
        let cells = withoutEdges
            .split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
        return cells.isEmpty ? nil : cells
    }

    private static func tableAlignment(_ separator: String) -> MarkdownTableAlignment? {
        let trimmed = separator.trimmingCharacters(in: .whitespaces)
        let startsColon = trimmed.hasPrefix(":")
        let endsColon = trimmed.hasSuffix(":")
        let rule = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: ":"))
        guard rule.count >= 3, rule.allSatisfy({ $0 == "-" }) else { return nil }
        if startsColon, endsColon { return .center }
        if endsColon { return .trailing }
        return .leading
    }

    private static func isBlockBoundary(_ lines: [String], at index: Int) -> Bool {
        let line = lines[index]
        if line.trimmingCharacters(in: .whitespaces).isEmpty {
            return true
        }
        return fenceInfo(in: line) != nil
            || mathBlock(in: lines, startingAt: index) != nil
            || heading(in: line) != nil
            || table(in: lines, startingAt: index) != nil
            || quoteText(in: line) != nil
            || listItem(in: line) != nil
    }
}

private nonisolated struct MarkdownBlock: Identifiable, Equatable, Sendable {
    nonisolated enum Content: Equatable, Sendable {
        case paragraph(InlineMarkdown)
        case heading(level: Int, text: InlineMarkdown)
        case list([MarkdownListItem])
        case table(MarkdownTable)
        case math(String)
        case quote(InlineMarkdown)
        case code(language: String?, code: String)
    }

    let id: Int
    /// The line of the source this block started on. It is what lets the view re-parse the tail of
    /// a streaming reply *with its context* — the open fence, the table's header row, the sentence
    /// still being added to — instead of rendering it as loose text underneath.
    let startLine: Int
    let content: Content
}

private nonisolated struct MarkdownListItem: Identifiable, Equatable, Sendable {
    let id: Int
    let marker: String
    let depth: Int
    let text: InlineMarkdown
}

private nonisolated struct MarkdownTable: Equatable, Sendable {
    let header: MarkdownTableRow
    let rows: [MarkdownTableRow]
}

private nonisolated struct MarkdownTableRow: Identifiable, Equatable, Sendable {
    let id: Int
    let cells: [MarkdownTableCell]
}

private nonisolated struct MarkdownTableCell: Identifiable, Equatable, Sendable {
    let id: Int
    let text: InlineMarkdown
    let alignment: MarkdownTableAlignment
}

private nonisolated enum MarkdownTableAlignment: Equatable, Sendable {
    case leading
    case center
    case trailing

    var frameAlignment: Alignment {
        switch self {
        case .leading: .leading
        case .center: .center
        case .trailing: .trailing
        }
    }
}

/// A narrow test seam for the renderer's structural parser. Keeping the parsed view types private
/// prevents feature code from coupling to rendering internals while regression tests can still
/// protect tables, math blocks, and nested-list recognition.
nonisolated enum MarkdownFeatureInspector {
    static func inspect(_ source: String) -> MarkdownFeatureSummary {
        let document = MarkdownDocument.parse(source)
        var tableCount = 0
        var mathBlockCount = 0
        var maximumListDepth = 0
        for block in document.blocks {
            switch block.content {
            case .table:
                tableCount += 1
            case .math:
                mathBlockCount += 1
            case .list(let items):
                maximumListDepth = max(maximumListDepth, items.map(\.depth).max() ?? 0)
            default:
                break
            }
        }
        return MarkdownFeatureSummary(
            tableCount: tableCount,
            mathBlockCount: mathBlockCount,
            maximumListDepth: maximumListDepth
        )
    }
}

nonisolated struct MarkdownFeatureSummary: Equatable, Sendable {
    let tableCount: Int
    let mathBlockCount: Int
    let maximumListDepth: Int
}
