import SwiftUI

/// A question and everything that came of it.
struct TurnView: View {
    let chat: ChatModel
    let turn: Turn
    let isLast: Bool
    let isLive: Bool
    var edit: () -> Void
    @State private var selecting: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if turn.summaryAbove {
                HStack {
                    VStack { Divider() }
                    Text("The model reads a summary of what is above").font(.caption).foregroundStyle(.secondary).fixedSize()
                    VStack { Divider() }
                }
            }
            if !turn.question.isEmpty || !turn.attachments.isEmpty { question }
            ForEach(Self.blocks(of: turn.parts)) { block in
                switch block.content {
                case .work(let parts):
                    WorkView(chat: chat, parts: parts, isOpenEnded: isLive && block.isLast)
                case .part(let part): view(of: part)
                }
            }
            if isLive { WaitView(wait: chat.transcript.wait) }
            if let ending = turn.ending { EndingView(chat: chat, turn: turn, ending: ending, isLast: isLast) }
            if !isLive { actions }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .sheet(item: Binding(get: { selecting.map(Selected.init) }, set: { selecting = $0?.text })) { SelectView(text: $0.text) }
    }

    private struct Selected: Identifiable { var text: String; var id: String { text } }

    // MARK: - What was asked

    private var question: some View {
        VStack(alignment: .trailing, spacing: Look.Space.small) {
            ForEach(turn.attachments) { FileView(line: chat.home.line, file: $0) }
            if !turn.question.isEmpty {
                let asked = Research.question(in: turn.question)
                if asked != nil {
                    Label("Deep research", systemImage: "text.magnifyingglass").font(.footnote).foregroundStyle(.secondary)
                }
                Text(asked ?? turn.question)
                    .padding(.horizontal, Look.Space.medium).padding(.vertical, 10)
                    .background(Look.ink.opacity(0.08), in: .rect(cornerRadius: Look.Round.bubble))
                    .contentShape(.contextMenuPreview, .rect(cornerRadius: Look.Round.bubble))
                    .contextMenu {
                        Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = turn.question }
                        Button("Edit", systemImage: "pencil") { edit() }.disabled(chat.transcript.isAnswering)
                        Button("Select text", systemImage: "selection.pin.in.out") { selecting = turn.question }
                    }
                    .accessibilityIdentifier("question")
            }
            if let versions = turn.questionVersions { arrows(versions) }
        }
        .padding(.leading, Look.Space.huge)
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private func arrows(_ versions: Versions) -> some View {
        HStack(spacing: 0) {
            arrow("chevron.left", "Earlier version", versions.back)
            Text("\(versions.number) of \(versions.total)").font(.footnote).monospacedDigit().foregroundStyle(.secondary)
            arrow("chevron.right", "Later version", versions.on)
        }
        .disabled(chat.transcript.isAnswering)
    }

    private func arrow(_ symbol: String, _ label: String, _ to: Int?) -> some View {
        Button(label, systemImage: symbol) { if let to { Task { await chat.show(version: to, of: turn) } } }
            .labelStyle(.iconOnly).imageScale(.small).frame(width: 44, height: 44).contentShape(.rect)
            .buttonStyle(.plain).foregroundStyle(to == nil ? .tertiary : .primary).disabled(to == nil)
    }

    // MARK: - What came of it

    nonisolated struct Block: Identifiable {
        enum Content { case work([Part]); case part(Part) }
        var id: String
        var content: Content
        var isLast = false
    }

    /// Thoughts and steps that follow each other are one line: what was done, to open if wanted.
    nonisolated static func blocks(of parts: [Part]) -> [Block] {
        var blocks: [Block] = []
        for part in parts {
            switch part.content {
            case .thinking, .step:
                if case .work(let before)? = blocks.last?.content {
                    blocks[blocks.count - 1].content = .work(before + [part])
                } else {
                    blocks.append(Block(id: "work-" + part.id, content: .work([part])))
                }
            default: blocks.append(Block(id: part.id, content: .part(part)))
            }
        }
        if !blocks.isEmpty { blocks[blocks.count - 1].isLast = true }
        return blocks
    }

    @ViewBuilder private func view(of part: Part) -> some View {
        switch part.content {
        case .text(let text):
            ForEach(Array(Segment.split(text).enumerated()), id: \.offset) { _, segment in
                switch segment {
                case .text(let text):
                    MarkdownText(text)
                        .contentShape(.rect)
                        .contextMenu {
                            Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = text }
                            Button("Select text", systemImage: "selection.pin.in.out") { selecting = text }
                        }
                case .card(let card): CardView(card: card) { chat.say($0) }
                case .drawing:
                    Text("Drawing a card").font(.subheadline).foregroundStyle(.secondary).card()
                }
            }
        case .card(let card): CardView(card: card) { chat.say($0) }
        case .question(let question):
            if let answer = question.answer {
                VStack(alignment: .leading, spacing: 4) {
                    Text(question.text).font(.subheadline).foregroundStyle(.secondary)
                    Text(answer == Question.skipped ? question.answerShown : answer).fontWeight(.medium)
                }
                .card()
            }
        case .plan(let plan, let approved):
            VStack(alignment: .leading, spacing: Look.Space.small) {
                Text(approved == true ? "Plan, approved" : approved == false ? "Plan, not approved" : "Plan").font(.headline)
                MarkdownText(plan)
            }
            .card()
        case .note(let text):
            Text(text).font(.subheadline).foregroundStyle(.secondary)
        case .thinking, .step: EmptyView()
        }
    }

    @ViewBuilder private var actions: some View {
        let answer = turn.answer
        if !answer.isEmpty || turn.answerVersions != nil {
            HStack(spacing: 0) {
                if !answer.isEmpty {
                    CopyButton(text: answer)
                    ShareLink(item: answer) { Image(systemName: "square.and.arrow.up").frame(width: 44, height: 44).contentShape(.rect) }
                        .buttonStyle(.plain)
                }
                if isLast, !turn.question.isEmpty {
                    Button("Answer again", systemImage: "arrow.clockwise") { chat.regenerate(turn) }
                        .labelStyle(.iconOnly).frame(width: 44, height: 44).contentShape(.rect).buttonStyle(.plain)
                }
                if let versions = turn.answerVersions { arrows(versions) }
                Spacer(minLength: Look.Space.small)
                if isLast, let stats = turn.stats { Text(said(stats)).font(.caption).lineLimit(1) }
            }
            .foregroundStyle(.secondary)
            .padding(.leading, -12)
        }
    }

    private func said(_ stats: Stats) -> String {
        var parts = [chat.home.models.name(of: stats.model)]
        if let speed = stats.tokensPerSecond { parts.append("\(Int(speed.rounded())) tokens/s") }
        else if stats.seconds >= 1 { parts.append(duration(stats.seconds)) }
        return parts.joined(separator: " · ")
    }
}

struct CopyButton: View {
    let text: String
    @State private var copied = false

    var body: some View {
        Button(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc") {
            UIPasteboard.general.string = text
            copied = true
        }
        .labelStyle(.iconOnly).contentTransition(.symbolEffect(.replace))
        .frame(width: 44, height: 44).contentShape(.rect).buttonStyle(.plain)
        .sensoryFeedback(.success, trigger: copied) { _, now in now }
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(1.6))
            copied = false
        }
    }
}

/// What the model does at the moment, with the mark turning beside it.
private struct WaitView: View {
    let wait: Transcript.Wait
    @State private var since = Date()

    var body: some View {
        if let words {
            TimelineView(.periodic(from: since, by: 1)) { moment in
                let seconds = moment.date.timeIntervalSince(since)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 10) {
                        Mark(size: 24, turning: true)
                        Text(words).lineLimit(1)
                        if seconds >= 3 { Text(duration(seconds)).monospacedDigit().foregroundStyle(.tertiary) }
                    }
                    if let hint = hint(seconds) { Text(hint).font(.footnote).padding(.leading, 34) }
                }
                .foregroundStyle(.secondary)
            }
            .onChange(of: words) { since = .now }
            .accessibilityElement(children: .combine)
        }
    }

    private var words: String? {
        switch wait {
        case .none: nil
        case .sending: "Sending"
        case .thinking: "Thinking"
        case .loading(let model, let waitsFor):
            waitsFor == "reply" ? "Waiting for another reply" : waitsFor == "load" ? "Waiting for another model" : "Loading \(model)"
        case .writing(let what): what.isEmpty ? "Writing" : what
        case .reconnecting: "Connecting again"
        }
    }

    private func hint(_ seconds: Double) -> String? {
        switch wait {
        case .loading(_, ""): seconds >= 4 ? "The next messages won’t wait for this." : nil
        case .reconnecting: "Your computer goes on writing meanwhile."
        default: nil
        }
    }
}

private struct EndingView: View {
    let chat: ChatModel
    let turn: Turn
    let ending: Ending
    let isLast: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: Look.Space.small) {
            Label {
                Text(ending.text)
            } icon: {
                if ending.how == .failed { Image(systemName: "exclamationmark.triangle").foregroundStyle(Look.bad) }
            }
            .font(.subheadline)
            .foregroundStyle(ending.how == .failed ? .primary : .secondary)
            if isLast, ending.how != .stopped, !chat.transcript.isAnswering {
                Button(ending.code == "lost" ? "Look again" : "Try again") {
                    if ending.code == "lost" { Task { await chat.load() } } else { chat.regenerate(turn) }
                }
                .font(.subheadline.weight(.semibold)).frame(minHeight: 32)
            }
        }
    }
}

/// Text to select a part of, which SwiftUI's own text doesn't allow.
private struct SelectView: View {
    let text: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Plain(text: text)
                .navigationTitle("Select text").navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close", systemImage: "xmark") { dismiss() } } }
        }
    }

    private struct Plain: UIViewRepresentable {
        let text: String
        func makeUIView(context: Context) -> UITextView {
            let view = UITextView()
            view.isEditable = false
            view.font = .preferredFont(forTextStyle: .body)
            view.adjustsFontForContentSizeCategory = true
            view.textContainerInset = UIEdgeInsets(top: 16, left: 16, bottom: 32, right: 16)
            return view
        }
        func updateUIView(_ view: UITextView, context: Context) { view.text = text }
    }
}

/// A file that went with a message: the picture, or its name.
private struct FileView: View {
    let line: any Line
    let file: Attachment
    @State private var picture: UIImage?

    var body: some View {
        Group {
            if let picture {
                Image(uiImage: picture).resizable().scaledToFit()
                    .frame(maxWidth: 220, maxHeight: 260, alignment: .trailing)
                    .clipShape(.rect(cornerRadius: Look.Round.card))
                    .accessibilityLabel(file.name)
            } else {
                Label(file.name, systemImage: file.isPicture ? "photo" : "doc")
                    .font(.subheadline).lineLimit(1)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(Look.quiet, in: .capsule)
            }
        }
        .task(id: file.path) {
            guard file.isPicture, let data = try? await line.picture(file.path) else { return }
            picture = await UIImage(data: data)?.byPreparingThumbnail(ofSize: CGSize(width: 880, height: 1040).fitting(data))
        }
    }
}

private extension CGSize {
    /// The size of the picture in *data*, made to fit into this one.
    func fitting(_ data: Data) -> CGSize {
        guard let size = UIImage(data: data)?.size, size.width > 0, size.height > 0 else { return self }
        let scale = min(1, min(width / size.width, height / size.height))
        return CGSize(width: size.width * scale, height: size.height * scale)
    }
}
