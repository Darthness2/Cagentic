import SwiftUI

struct WelcomeView: View {
    @Environment(AppModel.self) private var app
    @State private var scanning = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Spacer()
            Mark(size: 88).padding(.leading, -12)
            Text("Your own AI,\nwherever you are.")
                .font(.largeTitle.weight(.semibold))
                .padding(.top, Look.Space.medium)
            Text("Cagentic runs on your computer, with models that stay there. This app is the way to it.")
                .font(.title3).foregroundStyle(.secondary)
                .padding(.top, Look.Space.small)
            Spacer()
            Spacer()
            VStack(spacing: 12) {
                Button("Connect your computer") { scanning = true }.buttonStyle(.main)
                Button("Try the demo") { app.startDemo() }.buttonStyle(.side)
            }
        }
        .padding(.horizontal, Look.Space.large)
        .padding(.bottom, Look.Space.small)
        .frame(maxWidth: 560, maxHeight: .infinity, alignment: .leading)
        .frame(maxWidth: .infinity)
        .background(Look.paper)
        .sheet(isPresented: $scanning) { ConnectView() }
    }
}

/// Scans the QR code, or takes the link behind it.
struct ConnectView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State private var connecting = false
    @State private var problem: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: Look.Space.large) {
                    VStack(alignment: .leading, spacing: Look.Space.medium) {
                        step(1, "Open Cagentic on your computer. If you don’t have it yet, get it at [cagentic.vercel.app](https://cagentic.vercel.app).")
                        step(2, "Go to **Settings > Devices** and turn on **Cagentic for iPhone**.")
                        step(3, "Choose **Show QR code** and point this phone at it.")
                    }
                    Scanner(isActive: !connecting && problem == nil) { take($0) }
                        .frame(height: 300)
                        .clipShape(.rect(cornerRadius: Look.Round.bar))
                    HStack {
                        Text("Can’t scan it? Copy the link there.").font(.subheadline).foregroundStyle(.secondary)
                        Spacer()
                        PasteButton(payloadType: String.self) { if let text = $0.first { take(text) } }
                            .labelStyle(.titleOnly).buttonBorderShape(.capsule).tint(Look.ink)
                    }
                }
                .padding(Look.Space.large)
            }
            .navigationTitle("Connect your computer")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close", systemImage: "xmark") { dismiss() } } }
            .overlay { if connecting { Connecting() } }
        }
        .problem($problem)
        .interactiveDismissDisabled(connecting)
    }

    private func step(_ number: Int, _ text: LocalizedStringKey) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("\(number)").font(.body.weight(.semibold)).monospacedDigit().foregroundStyle(.secondary)
            Text(text)
        }
    }

    private func take(_ text: String) {
        guard !connecting, problem == nil else { return }
        connecting = true
        Task {
            do {
                try await app.pair(PairingLink(text))
                dismiss()
            } catch { problem = AppModel.words(error) }
            connecting = false
        }
    }
}
