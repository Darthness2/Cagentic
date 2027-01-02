import SwiftUI

/// "Run this command?" Nothing happens on the computer before this is answered.
struct ApprovalView: View {
    let chat: ChatModel
    let approval: Approval
    /// A thumb that was on its way to the message box must not approve anything.
    @State private var isReady = false
    @Environment(\.dynamicTypeSize) private var largeType

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(approval.title).font(.headline)
                if !approval.file.isEmpty {
                    Text("\(approval.file) in \(approval.folder)").font(.subheadline).foregroundStyle(.secondary)
                } else if approval.request.isEmpty, approval.plan.isEmpty, !approval.summary.isEmpty {
                    Text(approval.summary).font(.subheadline).foregroundStyle(.secondary)
                }
            }
            content
            ForEach(approval.warnings, id: \.self) { text in
                Label(text, systemImage: "exclamationmark.triangle").font(.footnote).foregroundStyle(Look.careful)
            }
            ForEach(approval.facts, id: \.self) { Text($0).font(.footnote).foregroundStyle(.secondary) }
            // One above the other where large letters leave no room, never "Don’t all…".
            let answers = largeType.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: Look.Space.small)) : AnyLayout(HStackLayout(spacing: Look.Space.small))
            answers {
                Button(approval.plan.isEmpty ? "Don’t allow" : "Keep planning") { chat.decide(approval, "no") }.buttonStyle(.side)
                Button(approval.plan.isEmpty ? "Allow" : "Start") { chat.decide(approval, "yes") }.buttonStyle(.main)
                    .accessibilityIdentifier("allow")
            }
            .disabled(!isReady)
            if !approval.onlyOnce {
                Menu("Always allow…") {
                    if !approval.rule.isEmpty {
                        Button("Allow \(approval.ruleLabel.isEmpty ? approval.rule : approval.ruleLabel)") { chat.decide(approval, "rule") }
                    }
                    Button("Allow \(approval.anyLabel.isEmpty ? "this tool" : approval.anyLabel)") { chat.decide(approval, "always") }
                    Section("Until Cagentic is closed on your computer") {}
                }
                .font(.subheadline.weight(.medium)).frame(maxWidth: .infinity, minHeight: 32).disabled(!isReady)
            }
        }
        .padding(Look.Space.medium)
        .glassEffect(.regular, in: .rect(cornerRadius: Look.Round.bar))
        .padding(.horizontal, 12).padding(.bottom, Look.Space.small)
        .task {
            try? await Task.sleep(for: .milliseconds(600))
            isReady = true
        }
        .onAppear { UIAccessibility.post(notification: .screenChanged, argument: approval.title) }
    }

    @ViewBuilder private var content: some View {
        if !approval.plan.isEmpty {
            Tall { MarkdownText(approval.plan) }
        } else if !approval.diff.isEmpty {
            Tall {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(approval.change.enumerated()), id: \.offset) { _, line in
                        Text(line.isEmpty ? " " : line)
                            .frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 1).padding(.horizontal, 6)
                            .background(line.hasPrefix("+") ? Look.good.opacity(0.16) : line.hasPrefix("-") ? Look.bad.opacity(0.16) : .clear)
                    }
                }
                .font(.system(.footnote, design: .monospaced))
            }
        } else if !approval.request.isEmpty {
            Tall { Text(approval.request).font(.system(.footnote, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading) }
        }
    }
}

/// As high as what is in it, and scrolled from a third of the screen on.
private struct Tall<Content: View>: View {
    @ViewBuilder var content: Content
    @State private var height: CGFloat = 40

    var body: some View {
        ScrollView {
            content.padding(10)
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
        }
        .frame(height: min(height, 240))
        .scrollBounceBehavior(.basedOnSize)
        .background(Look.ink.opacity(0.06), in: .rect(cornerRadius: 12))
        .clipShape(.rect(cornerRadius: 12))
    }
}

struct QuestionView: View {
    let chat: ChatModel
    let question: Question
    @State private var text = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(question.text).font(.headline)
            ForEach(question.options, id: \.self) { option in
                Button(option) { chat.answer(question, option) }.buttonStyle(.side)
            }
            HStack(spacing: Look.Space.small) {
                TextField(question.options.isEmpty ? "Your answer" : "Or in your own words", text: $text, axis: .vertical)
                    .lineLimit(1...4).padding(.horizontal, 14).padding(.vertical, 10)
                    .background(Look.ink.opacity(0.06), in: .rect(cornerRadius: 20))
                SendButton(symbol: "arrow.up", label: "Answer") { chat.answer(question, text) }
                    .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            Button("Skip this question") { chat.answer(question, Question.skipped) }
                .font(.subheadline.weight(.medium)).frame(maxWidth: .infinity, minHeight: 32)
        }
        .padding(Look.Space.medium)
        .glassEffect(.regular, in: .rect(cornerRadius: Look.Round.bar))
        .padding(.horizontal, 12).padding(.bottom, Look.Space.small)
    }
}

struct SendButton: View {
    let symbol: String
    let label: String
    var action: () -> Void
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).font(.body.weight(.bold)).foregroundStyle(Look.paper)
                .frame(width: 36, height: 36).background(Look.ink.opacity(isEnabled ? 1 : 0.25), in: .circle)
                .contentTransition(.symbolEffect(.replace)).frame(width: 44, height: 44).contentShape(.rect)
        }
        .buttonStyle(.plain).accessibilityLabel(label)
    }
}
