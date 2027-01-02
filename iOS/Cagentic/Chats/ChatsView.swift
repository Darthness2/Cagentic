import SwiftUI

struct ChatsView: View {
    let home: Home
    @Environment(AppModel.self) private var app
    @Environment(\.scenePhase) private var phase
    @State private var path: [String] = []
    @State private var words = ""
    @State private var hits: [Home.Hit]?
    @State private var renaming: ChatRow?
    @State private var newTitle = ""
    @State private var deleting: ChatRow?
    @State private var showsSettings = false
    @State private var showsConnect = false
    @State private var problem: String?

    var body: some View {
        NavigationStack(path: $path) {
            list
                .navigationTitle("Chats")
                .navigationDestination(for: String.self) { id in
                    ChatView(chat: home.chat(id)) { path = [] }
                }
                .searchable(text: $words, prompt: "Search chats")
                .toolbar { bar }
        }
        .onAppear { if path.isEmpty, home.chats.isEmpty { path = [home.newChat().id] } }
        .task(id: phase) {
            guard phase == .active else { return }
            await home.refresh()
            await home.loadModels()
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(home.status == .ready ? 4 : 8))
                if !Task.isCancelled { await home.lookAtMarks() }
            }
        }
        .onChange(of: phase) { before, now in if now == .active, before != .active { home.comeBack() } }
        .sheet(isPresented: $showsSettings) { SettingsView(home: home) }
        .sheet(isPresented: $showsConnect) { ConnectView() }
        .alert("Rename chat", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } }), presenting: renaming) { chat in
            TextField("Name", text: $newTitle)
            Button("Rename") { run { try await home.rename(chat.id, to: newTitle) } }
            Button("Cancel", role: .cancel) {}
        }
        .confirmationDialog("Delete this chat?", isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }), titleVisibility: .visible, presenting: deleting) { chat in
            Button("Delete “\(chat.title)”", role: .destructive) { run { try await home.delete(chat.id) } }
        } message: { _ in Text("It is deleted on your computer too. This can’t be undone.") }
        .problem($problem)
    }

    private func run(_ work: @escaping () async throws -> Void) {
        Task { do { try await work() } catch { problem = LineError.words(error) } }
    }

    // MARK: - The list

    private var shown: [ChatRow] {
        let words = words.trimmingCharacters(in: .whitespaces)
        return words.isEmpty ? home.chats : home.chats.filter { $0.title.localizedStandardContains(words) }
    }

    private var list: some View {
        List {
            if case .trouble(let error) = home.status {
                TroubleRow(home: home, error: error).listRowSeparator(.hidden)
            }
            if words.isEmpty {
                ForEach(Self.byDay(shown), id: \.0) { day, chats in
                    Section(day) { ForEach(chats) { row($0) } }
                }
            } else {
                ForEach(shown) { row($0) }
                if let hits {
                    let more = hits.filter { hit in !shown.contains { $0.id == hit.id } }
                    if !more.isEmpty {
                        Section("In the messages") {
                            ForEach(more) { hit in
                                Button { path = [hit.id] } label: {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(hit.title).lineLimit(1)
                                        Text(hit.snippet).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
                                    }
                                }
                                .foregroundStyle(.primary)
                            }
                        }
                    }
                }
            }
        }
        .listStyle(.plain)
        .refreshable { await home.refresh() }
        .overlay { emptiness }
        .task(id: words) {
            hits = nil
            guard words.trimmingCharacters(in: .whitespaces).count > 1 else { return }
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled else { return }
            hits = (try? await home.search(words)) ?? []
        }
    }

    @ViewBuilder private var emptiness: some View {
        if !words.isEmpty, shown.isEmpty, hits?.isEmpty == true {
            ContentUnavailableView.search(text: words)
        } else if words.isEmpty, home.chats.isEmpty {
            if home.hasLoaded {
                ContentUnavailableView("No chats yet", systemImage: "bubble", description: Text("What you ask here or on your computer shows up in this list."))
            } else if home.status == .connecting {
                Mark(size: 40, turning: true).accessibilityHidden(false).accessibilityLabel("Connecting")
            }
        }
    }

    private func row(_ chat: ChatRow) -> some View {
        Button { path = [chat.id] } label: { ChatRowView(chat: chat, project: home.projects[chat.projectID]) }
            .foregroundStyle(.primary)
            .swipeActions(edge: .trailing) {
                Button("Delete", systemImage: "trash") { deleting = chat }.tint(Look.bad)
                Button("Rename", systemImage: "pencil") { newTitle = chat.title; renaming = chat }.tint(.gray)
            }
            .contextMenu {
                Button("Rename", systemImage: "pencil") { newTitle = chat.title; renaming = chat }
                Button("Delete", systemImage: "trash", role: .destructive) { deleting = chat }
            }
    }

    static func byDay(_ chats: [ChatRow], now: Date = .now) -> [(String, [ChatRow])] {
        let calendar = Calendar.current
        var groups: [(String, [ChatRow])] = []
        for chat in chats {
            let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: chat.updated), to: calendar.startOfDay(for: now)).day ?? 0
            let name = days <= 0 ? "Today" : days == 1 ? "Yesterday" : days < 7 ? "This week" : days < 31 ? "This month" : "Earlier"
            if groups.last?.0 == name { groups[groups.count - 1].1.append(chat) } else { groups.append((name, [chat])) }
        }
        return groups
    }

    // MARK: - The bars

    @ToolbarContentBuilder private var bar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Menu {
                ForEach(app.computers) { computer in
                    Button {
                        if computer.id != app.current?.id { app.open(computer) }
                    } label: {
                        if computer.id == app.current?.id { Label(computer.name, systemImage: "checkmark") } else { Text(computer.name) }
                    }
                }
                if home.isDemo { Button("Leave the demo", systemImage: "xmark") { app.endDemo() } }
                Button(home.isDemo ? "Connect your computer" : "Connect another computer", systemImage: "qrcode.viewfinder") { showsConnect = true }
            } label: {
                HStack(spacing: 6) {
                    Circle().fill(home.status == .ready ? Look.good : home.status == .connecting ? .secondary : Look.bad).frame(width: 8, height: 8)
                    Text(app.name).lineLimit(1)
                }
                .padding(.horizontal, 4)
            }
            .accessibilityLabel("\(app.name), \(home.status == .ready ? "connected" : home.status == .connecting ? "connecting" : "can’t be reached")")
        }
        ToolbarItem(placement: .topBarTrailing) {
            Button("Settings", systemImage: "gearshape") { showsSettings = true }
        }
        DefaultToolbarItem(kind: .search, placement: .bottomBar)
        ToolbarSpacer(.flexible, placement: .bottomBar)
        ToolbarItem(placement: .bottomBar) {
            Button("New chat", systemImage: "square.and.pencil") { path = [home.newChat().id] }
        }
    }
}

private struct ChatRowView: View {
    let chat: ChatRow
    let project: String?

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(chat.title).fontWeight(chat.mark == .new || chat.mark == .waiting ? .semibold : .regular).lineLimit(1)
                if let project { Text(project).font(.subheadline).foregroundStyle(.secondary).lineLimit(1) }
            }
            Spacer(minLength: 0)
            switch chat.mark {
            case .answering, .helping: Mark(size: 20, turning: true).accessibilityHidden(false).accessibilityLabel("Being answered")
            case .waiting:
                Text("Needs you").font(.footnote.weight(.semibold)).foregroundStyle(Look.paper)
                    .padding(.horizontal, 10).padding(.vertical, 4).background(Look.ink, in: .capsule)
            case .new: Circle().fill(Look.ink).frame(width: 9, height: 9).accessibilityLabel("New reply")
            case .none:
                Text(Self.when(chat.updated)).font(.subheadline).foregroundStyle(.secondary).monospacedDigit()
            }
        }
        .padding(.vertical, 6)
        .contentShape(.rect)
    }

    private static func when(_ date: Date) -> String {
        let calendar = Calendar.current
        if calendar.isDateInToday(date) { return date.formatted(date: .omitted, time: .shortened) }
        if calendar.isDateInYesterday(date) { return "" }
        if date > .now - 6 * 86_400 { return date.formatted(.dateTime.weekday(.abbreviated)) }
        return date.formatted(.dateTime.month(.abbreviated).day())
    }
}

/// The computer can't be reached, and what to do about it.
struct TroubleRow: View {
    let home: Home
    let error: LineError
    @Environment(AppModel.self) private var app
    @Environment(\.openURL) private var openURL
    @State private var trying = false

    var body: some View {
        VStack(alignment: .leading, spacing: Look.Space.small) {
            Text(error.words).font(.headline)
            Text(advice).font(.subheadline).foregroundStyle(.secondary)
            Button(button) {
                switch error {
                case .notAllowed: if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                case .unpaired: if let computer = app.current { app.remove(computer) }
                default:
                    trying = true
                    Task { await home.refresh(); home.comeBack(); trying = false }
                }
            }
            .font(.subheadline.weight(.semibold)).frame(minHeight: 32).disabled(trying)
            .buttonStyle(.borderless)
        }
        .card()
    }

    private var advice: String {
        switch error {
        case .notAllowed: "Check that Wi-Fi is on, and that Cagentic has Local Network turned on in the iPhone’s Settings."
        case .unpaired: "Remove it here, then connect it again with a new QR code."
        default: "It has to be on, with Cagentic running. Away from your Wi-Fi, Tailscale has to be on here and there."
        }
    }

    private var button: String {
        switch error {
        case .notAllowed: "Open Settings"
        case .unpaired: "Remove this computer"
        default: trying ? "Trying…" : "Try again"
        }
    }
}
