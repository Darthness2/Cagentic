import SwiftUI

struct ChatView: View {
    @Bindable var chat: ChatModel
    var leave: () -> Void
    @Environment(AppModel.self) private var app
    @State private var position = ScrollPosition(edge: .bottom)
    /// Stays with the end of the reply until somebody scrolls away from it.
    @State private var follows = true
    @State private var showsModels = false
    @State private var renaming = false
    @State private var title = ""
    @State private var deleting = false
    @State private var editing: Turn?
    /// Sent once the sheet is gone, since sending may ask something and two can't be on top at once.
    @State private var edited: (turn: Turn, text: String)?

    private var home: Home { chat.home }

    var body: some View {
        content
            .background(Look.paper)
            .safeAreaInset(edge: .bottom, spacing: 0) { foot }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { bar }
            .task { await chat.load() }
            .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
            .onChange(of: chat.transcript.isAnswering, initial: true) { _, answering in
                // A long reply is watched without touching the screen.
                UIApplication.shared.isIdleTimerDisabled = answering
            }
            .onChange(of: chat.isGone) { _, gone in if gone { leave() } }
            .sheet(isPresented: $showsModels) { ModelSheet(chat: chat) }
            .sheet(item: $editing) {
                if let edited { chat.edit(edited.turn, to: edited.text) }
                edited = nil
            } content: { turn in EditView(chat: chat, turn: turn) { edited = (turn, $0) } }
            .alert("Rename chat", isPresented: $renaming) {
                TextField("Name", text: $title)
                Button("Rename") { run { try await home.rename(chat.id, to: title) } }
                Button("Cancel", role: .cancel) {}
            }
            .confirmationDialog("Delete this chat?", isPresented: $deleting, titleVisibility: .visible) {
                Button("Delete chat", role: .destructive) {
                    run { try await home.delete(chat.id); leave() }
                }
            } message: { Text("It is deleted on your computer too. This can’t be undone.") }
            .alert(
                "Send this to \(chat.asking?.company ?? "")?",
                isPresented: Binding(get: { chat.asking != nil }, set: { if !$0 { chat.asking = nil } }), presenting: chat.asking
            ) { asking in
                Button("Send to \(asking.company)") { app.agree(to: asking.company); asking.goOn() }
                Button("Cancel", role: .cancel) {}
            } message: { asking in
                Text("This model runs at \(asking.company), not on your computer. Your messages in this chat and the files you add go there, under your own account with them. You are asked once.")
            }
            .problem($chat.problem)
            .sensoryFeedback(.impact(weight: .light), trigger: chat.transcript.isAnswering) { was, now in was && !now }
            .sensoryFeedback(.warning, trigger: chat.transcript.approval?.id) { _, now in now != nil }
    }

    private func run(_ work: @escaping () async throws -> Void) {
        Task { do { try await work() } catch { chat.problem = LineError.words(error) } }
    }

    // MARK: - The conversation

    @ViewBuilder private var content: some View {
        if chat.transcript.turns.isEmpty {
            if chat.hasLoaded {
                NewChat(chat: chat)
            } else if let problem = chat.loadProblem {
                ContentUnavailableView {
                    Text("This chat couldn’t be opened")
                } description: { Text(problem.words) } actions: {
                    Button("Try again") { Task { await chat.load() } }.buttonStyle(.main).frame(width: 180)
                }
            } else {
                Mark(size: 40, turning: true).frame(maxWidth: .infinity, maxHeight: .infinity)
                    .accessibilityHidden(false).accessibilityLabel("Opening the chat")
            }
        } else {
            thread
        }
    }

    private var thread: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: Look.Space.large) {
                ForEach(chat.transcript.turns) { turn in
                    let last = turn.id == chat.transcript.turns.last?.id
                    TurnView(chat: chat, turn: turn, isLast: last, isLive: last && chat.transcript.isAnswering) { editing = turn }
                }
            }
            .padding(.horizontal, Look.Space.medium)
            .padding(.vertical, Look.Space.medium)
            .frame(maxWidth: 720)
            .frame(maxWidth: .infinity)
        }
        .scrollPosition($position)
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        .scrollDismissesKeyboard(.interactively)
        .onScrollGeometryChange(for: Bool.self) { view in
            view.contentSize.height - view.visibleRect.maxY < 60
        } action: { _, atEnd in
            if atEnd { follows = true }
        }
        .onScrollPhaseChange { _, now, view in
            if now == .interacting || now == .decelerating || now == .idle {
                let geometry = view.geometry
                follows = geometry.contentSize.height - geometry.visibleRect.maxY < 60
            }
        }
        .onScrollGeometryChange(for: CGFloat.self) { $0.contentSize.height } action: { before, now in
            if follows, now > before { position.scrollTo(edge: .bottom) }
        }
        .onChange(of: chat.transcript.turns.count) { before, now in
            if now > before { toEnd() }
        }
        .overlay(alignment: .bottom) {
            if !follows {
                Button("To the end", systemImage: "arrow.down") { toEnd() }
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .glassEffect(.regular.interactive(), in: .circle)
                    .padding(.bottom, Look.Space.small)
                    .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.15), value: follows)
    }

    private func toEnd() {
        follows = true
        withAnimation(.easeOut(duration: 0.25)) { position.scrollTo(edge: .bottom) }
    }

    /// What the thumb reaches. When the model asks something nothing goes on before that is
    /// answered, so the question stands where the message box was.
    @ViewBuilder private var foot: some View {
        VStack(spacing: Look.Space.small) {
            if case .trouble(let error) = home.status, !chat.transcript.turns.isEmpty || chat.isNew {
                TroubleRow(home: home, error: error).padding(.horizontal, Look.Space.medium)
            }
            if let approval = chat.transcript.approval {
                ApprovalView(chat: chat, approval: approval).id(approval.id)
            } else if let question = chat.transcript.question, chat.transcript.isAnswering {
                QuestionView(chat: chat, question: question).id(question.id)
            } else if chat.hasLoaded {
                Composer(chat: chat) { toEnd() }
            }
        }
        .frame(maxWidth: 720)
        .frame(maxWidth: .infinity)
        .animation(.snappy(duration: 0.25), value: chat.transcript.approval?.id)
    }

    // MARK: - The bar

    @ToolbarContentBuilder private var bar: some ToolbarContent {
        ToolbarItem(placement: .principal) {
            Button { showsModels = true } label: {
                VStack(spacing: 0) {
                    if !chat.transcript.turns.isEmpty {
                        Text(chat.transcript.title.isEmpty ? "New chat" : chat.transcript.title)
                            .font(.subheadline.weight(.semibold)).lineLimit(1)
                    }
                    HStack(spacing: 3) {
                        Text(chat.model.isEmpty ? "Choose a model" : home.models.name(of: chat.model)).lineLimit(1)
                        Image(systemName: "chevron.down").imageScale(.small).fontWeight(.semibold)
                    }
                    .font(chat.transcript.turns.isEmpty ? .subheadline.weight(.semibold) : .caption)
                    .foregroundStyle(chat.transcript.turns.isEmpty ? .primary : .secondary)
                }
                .frame(maxWidth: 220, minHeight: 44)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Model: \(home.models.name(of: chat.model))")
            .accessibilityIdentifier("model")
        }
        if !chat.transcript.turns.isEmpty {
            ToolbarItem(placement: .topBarTrailing) {
                Menu("More", systemImage: "ellipsis") {
                    ShareLink(item: shared) { Label("Share", systemImage: "square.and.arrow.up") }
                    Button("Rename", systemImage: "pencil") { title = chat.transcript.title; renaming = true }
                    Button("Delete", systemImage: "trash", role: .destructive) { deleting = true }
                }
            }
        }
    }

    private var shared: String {
        chat.transcript.turns.map { turn in
            [turn.question.isEmpty ? "" : "> " + turn.question.replacingOccurrences(of: "\n", with: "\n> "), turn.answer]
                .filter { !$0.isEmpty }.joined(separator: "\n\n")
        }.joined(separator: "\n\n")
    }
}

/// Before the first message.
private struct NewChat: View {
    let chat: ChatModel
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Look.Space.large) {
                Mark(size: 56).padding(.leading, -8)
                VStack(alignment: .leading, spacing: Look.Space.small) {
                    Text(chat.home.isDemo ? "Have a look around" : "What can I do for you?").font(.title.weight(.semibold))
                    Text(chat.home.isDemo
                        ? "No computer is connected, so these replies were written beforehand. Everything else works as it will for you."
                        : "\(app.name) does the work and keeps the chat.")
                        .foregroundStyle(.secondary)
                }
                if chat.home.isDemo {
                    VStack(spacing: 0) {
                        ForEach(DemoLine.ideas, id: \.self) { idea in
                            Button { chat.say(idea) } label: {
                                HStack {
                                    Text(idea).multilineTextAlignment(.leading)
                                    Spacer()
                                    Image(systemName: "arrow.up").foregroundStyle(.secondary)
                                }
                                .padding(.vertical, Look.Space.small)
                                .frame(minHeight: 52).contentShape(.rect)
                            }
                            .buttonStyle(.plain)
                            if idea != DemoLine.ideas.last { Divider() }
                        }
                    }
                }
            }
            .padding(.horizontal, Look.Space.large)
            .frame(maxWidth: 720, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.center, for: .alignment)
        .scrollBounceBehavior(.basedOnSize)
        .scrollDismissesKeyboard(.interactively)
    }
}

private struct EditView: View {
    let chat: ChatModel
    let turn: Turn
    var send: (String) -> Void
    @State private var text = ""
    @FocusState private var focused: Bool
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            TextEditor(text: $text)
                .focused($focused)
                .scrollContentBackground(.hidden)
                .padding(.horizontal, 12)
                .safeAreaInset(edge: .bottom) {
                    Text("The reply is written again. The one you have now stays, behind the arrows.")
                        .font(.footnote).foregroundStyle(.secondary).padding()
                }
                .navigationTitle("Edit message")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Cancel", systemImage: "xmark") { dismiss() } }
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Send", systemImage: "arrow.up") { send(text); dismiss() }
                            .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || chat.transcript.isAnswering)
                    }
                }
        }
        .onAppear { text = turn.question; focused = true }
    }
}
