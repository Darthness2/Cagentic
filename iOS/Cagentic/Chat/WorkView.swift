import SwiftUI

/// What was thought and done on the way to the answer. One line once it is over.
struct WorkView: View {
    let chat: ChatModel
    let parts: [Part]
    /// The reply is still at it.
    let isOpenEnded: Bool
    @State private var isOpen = false
    @State private var shown: Step?

    private var steps: [Step] {
        parts.compactMap { if case .step(let step) = $0.content { step } else { nil } }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Look.Space.small) {
            if isOpenEnded {
                ForEach(parts.suffix(3)) { line($0, whole: false) }
            } else if parts.count == 1, let step = steps.first {
                StepRow(step: step) { shown = step }
            } else {
                Button { withAnimation(.snappy(duration: 0.2)) { isOpen.toggle() } } label: {
                    HStack(spacing: 6) {
                        Text(summary).lineLimit(1)
                        Image(systemName: "chevron.right").imageScale(.small).rotationEffect(.degrees(isOpen ? 90 : 0))
                    }
                    .font(.subheadline).foregroundStyle(.secondary)
                    .frame(minHeight: 32).contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityValue(isOpen ? "Open" : "Closed")
                if isOpen { ForEach(parts) { line($0, whole: true) } }
            }
        }
        .sheet(item: $shown) { StepView(chat: chat, step: $0) }
    }

    @ViewBuilder private func line(_ part: Part, whole: Bool) -> some View {
        switch part.content {
        case .step(let step): StepRow(step: step) { shown = step }
        case .thinking(let text, _):
            Text(whole ? text : String(text.suffix(400)).replacingOccurrences(of: "\n", with: " "))
                .font(.subheadline).foregroundStyle(.secondary)
                .lineLimit(whole ? nil : 3).truncationMode(.head)
                .fixedSize(horizontal: false, vertical: true)
        default: EmptyView()
        }
    }

    private var summary: String {
        var said: [String] = []
        let thought = parts.reduce(0) { sum, part in
            if case .thinking(_, let milliseconds) = part.content { sum + milliseconds } else { sum }
        }
        if parts.contains(where: { if case .thinking = $0.content { true } else { false } }) {
            said.append(thought >= 1000 ? "Thought for \(duration(Double(thought) / 1000))" : "Thought about it")
        }
        if steps.count == 1, let step = steps.first {
            said.append([step.title, step.about].filter { !$0.isEmpty }.joined(separator: " "))
        } else if steps.count > 1 {
            said.append("\(steps.count) steps")
        }
        let failed = steps.filter { $0.state == .failed }.count
        if failed > 0 { said.append("\(failed) failed") }
        return said.joined(separator: " · ")
    }
}

private struct StepRow: View {
    let step: Step
    var open: () -> Void

    var body: some View {
        Button(action: open) {
            HStack(alignment: .firstTextBaseline, spacing: Look.Space.small) {
                sign.frame(width: 18)
                Text("\(Text(step.title).foregroundStyle(.primary)) \(Text(step.about).foregroundStyle(.secondary))").lineLimit(1)
                Spacer(minLength: 4)
                Text(step.state == .running ? step.progress : step.outcome).foregroundStyle(.secondary).lineLimit(1).layoutPriority(-1)
            }
            .font(.subheadline)
            .frame(minHeight: 32)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .disabled(step.detail.isEmpty && step.edit.isEmpty)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var sign: some View {
        switch step.state {
        case .running: Mark(size: 18, turning: true)
        case .done: Image(systemName: "checkmark").imageScale(.small).foregroundStyle(.secondary)
        case .failed: Image(systemName: "xmark").imageScale(.small).foregroundStyle(Look.bad)
        case .stopped: Image(systemName: "minus").imageScale(.small).foregroundStyle(.secondary)
        }
    }
}

private struct StepView: View {
    let chat: ChatModel
    let step: Step
    @Environment(\.dismiss) private var dismiss
    @State private var undoing = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: Look.Space.medium) {
                    if !step.about.isEmpty { Text(step.about).font(.headline) }
                    if !step.outcome.isEmpty { Text(step.outcome).foregroundStyle(.secondary) }
                    if !step.detail.isEmpty {
                        Text(step.detail).font(.system(.footnote, design: .monospaced)).textSelection(.enabled).card()
                    }
                    if !step.edit.isEmpty {
                        Button(undoing ? "Undoing…" : "Undo this change") {
                            undoing = true
                            Task { await chat.undo(step); dismiss() }
                        }
                        .buttonStyle(.side).disabled(undoing || chat.transcript.isAnswering)
                    }
                }
                .padding()
            }
            .navigationTitle(step.title).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close", systemImage: "xmark") { dismiss() } }
                if !step.detail.isEmpty { ToolbarItem(placement: .topBarTrailing) { CopyButton(text: step.detail) } }
            }
        }
        .presentationDetents([.medium, .large])
        // Glass lets the chat shine through at half height, right behind the words.
        .presentationBackground(Look.paper)
    }
}
