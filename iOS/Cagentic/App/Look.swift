import SwiftUI

/// Black and white, like everywhere in Cagentic: a colour means something (done, careful, failed).
/// Type is the system's, so it follows the size somebody chose for all their apps.
nonisolated enum Look {
    static let ink = Color("AccentColor")
    static let paper = Color(.systemBackground)
    /// Behind a card, a table or a sheet. The system's own grey is bluish, which shows beside ours.
    static let quiet = Color("Quiet")
    static let line = Color(.separator)
    static let good = Color("Good")
    static let careful = Color("Careful")
    static let bad = Color("Bad")

    /// The parts of a chart.
    static let greys: [Color] = [ink, ink.opacity(0.55), ink.opacity(0.3), ink.opacity(0.16)]

    enum Space {
        static let tight: CGFloat = 4
        static let small: CGFloat = 8
        static let medium: CGFloat = 16
        static let large: CGFloat = 24
        static let huge: CGFloat = 40
    }

    enum Round {
        static let card: CGFloat = 16
        static let bubble: CGFloat = 20
        static let bar: CGFloat = 26
    }
}

/// The one thing to do on a screen.
struct MainButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.semibold))
            .frame(maxWidth: .infinity, minHeight: 50)
            .padding(.horizontal, Look.Space.medium)
            .foregroundStyle(Look.paper)
            .background(Look.ink.opacity(isEnabled ? (configuration.isPressed ? 0.7 : 1) : 0.3), in: .capsule)
            .contentShape(.capsule)
    }
}

struct SideButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.medium))
            .frame(maxWidth: .infinity, minHeight: 50)
            .padding(.horizontal, Look.Space.medium)
            .foregroundStyle(Look.ink)
            .background(Look.ink.opacity(configuration.isPressed ? 0.16 : 0.08), in: .capsule)
            .contentShape(.capsule)
    }
}

extension ButtonStyle where Self == MainButtonStyle { static var main: MainButtonStyle { .init() } }
extension ButtonStyle where Self == SideButtonStyle { static var side: SideButtonStyle { .init() } }

extension View {
    func card() -> some View {
        padding(Look.Space.medium)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Look.quiet, in: .rect(cornerRadius: Look.Round.card))
    }

    /// An alert with what went wrong, gone once it was read.
    func problem(_ text: Binding<String?>) -> some View {
        alert(
            "That didn’t work", isPresented: Binding(get: { text.wrappedValue != nil }, set: { if !$0 { text.wrappedValue = nil } }),
            actions: { Button("OK", role: .cancel) {} }, message: { Text(text.wrappedValue ?? "") })
    }
}

func duration(_ seconds: Double) -> String {
    let whole = Int(seconds.rounded())
    return whole < 60 ? "\(max(1, whole)) s" : "\(whole / 60) min \(whole % 60) s"
}
