import SwiftUI

@main
struct CagenticApp: App {
    @State private var app = AppModel()
    @AppStorage("look") private var look = "auto"

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(app)
                .tint(Look.ink)
                .preferredColorScheme(look == "light" ? .light : look == "dark" ? .dark : nil)
                .onOpenURL { app.opened($0) }
        }
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var app
    @State private var pairing = false

    var body: some View {
        @Bindable var app = app
        Group {
            if let home = app.home {
                ChatsView(home: home).id(ObjectIdentifier(home))
            } else {
                WelcomeView()
            }
        }
        .alert(
            "Connect to \(app.offered?.name ?? "this computer")?",
            isPresented: Binding(get: { app.offered != nil && !pairing }, set: { if !$0 && !pairing { app.offered = nil } }),
            presenting: app.offered
        ) { link in
            Button("Connect") { connect(link) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Only go on if you just made this code yourself, in Cagentic on your computer.")
        }
        .overlay { if pairing { Connecting() } }
        .problem($app.problem)
    }

    private func connect(_ link: PairingLink) {
        pairing = true
        Task {
            do { try await app.pair(link) } catch { app.problem = AppModel.words(error) }
            pairing = false
            app.offered = nil
        }
    }
}

/// While the code is traded for a key. The first time, iOS asks about the network on top of it.
struct Connecting: View {
    var body: some View {
        VStack(spacing: Look.Space.medium) {
            Mark(size: 44, turning: true)
            Text("Connecting").font(.headline)
            Text("If iOS asks, allow Cagentic to find devices on your network.")
                .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        .padding(Look.Space.large)
        .frame(maxWidth: 300)
        .glassEffect(.regular, in: .rect(cornerRadius: Look.Round.bar))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.black.opacity(0.2))
        .ignoresSafeArea()
        .accessibilityElement(children: .combine)
    }
}
