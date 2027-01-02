import SwiftUI

/// Which model answers in this chat, how hard it thinks, and what is in memory.
struct ModelSheet: View {
    let chat: ChatModel
    @Environment(\.dismiss) private var dismiss
    @State private var problem: String?

    private var home: Home { chat.home }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker("Effort", selection: Binding(get: { home.effort }, set: { level in run { try await home.setEffort(level) } })) {
                        Text("Low").tag("low")
                        Text("Medium").tag("medium")
                        Text("High").tag("high")
                    }
                    .pickerStyle(.segmented)
                    .listRowBackground(Color.clear).listRowInsets(EdgeInsets())
                } header: { Text("Effort") } footer: { Text("How long it thinks before it answers. Counts for every chat.") }
                ForEach(home.models.groups) { group in
                    Section(group.label) { ForEach(group.models) { row($0) } }
                }
                if !home.models.problem.isEmpty { Text(home.models.problem).foregroundStyle(.secondary) }
                if home.models.groups.isEmpty, home.models.problem.isEmpty {
                    Text("No models yet. Get one on your computer, in Models.").foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Model").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close", systemImage: "xmark") { dismiss() } } }
            .refreshable { await home.loadModels() }
            .task {
                await home.loadModels()
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(home.memory.isChanging ? 1 : 4))
                    await home.lookAtMemory()
                }
            }
        }
        .presentationDetents([.medium, .large])
        // Glass lets the chat shine through at half height, right behind the words.
        .scrollContentBackground(.hidden)
        .presentationBackground(Look.quiet)
        .problem($problem)
    }

    private func run(_ work: @escaping () async throws -> Void) {
        Task { do { try await work() } catch { problem = LineError.words(error) } }
    }

    private func row(_ model: Model) -> some View {
        let state = home.memory.state(of: model.spec)
        return HStack(spacing: 12) {
            Button {
                Task { await chat.choose(model.spec) }
                dismiss()
            } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.name).foregroundStyle(model.canAnswer ? .primary : .secondary)
                        if !model.facts.isEmpty { Text(model.facts).font(.footnote).foregroundStyle(.secondary) }
                        if let told = Self.told(state) { Text(told).font(.footnote).foregroundStyle(state == "loaded" ? Look.good : .secondary) }
                    }
                    Spacer()
                    if model.spec == chat.model { Image(systemName: "checkmark").fontWeight(.semibold).accessibilityLabel("In use") }
                }
                .contentShape(.rect)
            }
            .buttonStyle(.plain).disabled(!model.canAnswer)
            if model.isLocal, model.canAnswer, !home.isDemo {
                Menu("Memory", systemImage: "memorychip") {
                    if state.isEmpty { Button("Load into memory", systemImage: "arrow.down.to.line") { run { try await home.bringIn(model.spec, true) } } }
                    else { Button("Free its memory", systemImage: "eject") { run { try await home.bringIn(model.spec, false) } } }
                }
                .labelStyle(.iconOnly).foregroundStyle(.secondary).frame(minWidth: 44, minHeight: 44)
            }
        }
    }

    private static func told(_ state: String) -> String? {
        switch state {
        case "loaded": "In memory"
        case "loading": "Loading"
        case "unloading": "Freeing its memory"
        default: nil
        }
    }
}
