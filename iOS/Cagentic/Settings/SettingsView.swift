import SwiftUI

struct SettingsView: View {
    let home: Home
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @AppStorage("look") private var look = "auto"
    @State private var removing: Computer?
    @State private var connects = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    ForEach(app.computers) { computer in
                        Button { app.open(computer) } label: {
                            HStack {
                                Text(computer.name).foregroundStyle(.primary)
                                Spacer()
                                if computer.id == app.current?.id { Image(systemName: "checkmark").fontWeight(.semibold).accessibilityLabel("In use") }
                            }
                        }
                        .swipeActions { Button("Remove") { removing = computer }.tint(Look.bad) }
                        .contextMenu { Button("Remove", systemImage: "trash", role: .destructive) { removing = computer } }
                    }
                    Button("Connect a computer") { connects = true }
                    if home.isDemo { Button("Leave the demo") { dismiss(); app.endDemo() } }
                } header: { Text("Computers") } footer: {
                    Text("Messages go straight to your computer, encrypted. At home that is over your Wi-Fi, and elsewhere over Tailscale if it is on here and there.")
                }
                Section("Appearance") {
                    Picker("Appearance", selection: $look) {
                        Text("Automatic").tag("auto")
                        Text("Light").tag("light")
                        Text("Dark").tag("dark")
                    }
                    .pickerStyle(.segmented).labelsHidden()
                }
                Section {
                    Link("Help", destination: URL(string: "https://cagentic.vercel.app/support")!)
                    Link("Privacy policy", destination: URL(string: "https://cagentic.vercel.app/privacy")!)
                } footer: {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Cagentic \(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "") for iPhone")
                        if !home.version.isEmpty, !home.isDemo { Text("\(app.name) has Cagentic \(home.version)") }
                    }
                }
            }
            .scrollContentBackground(.hidden).background(Look.quiet)
            .navigationTitle("Settings").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close", systemImage: "xmark") { dismiss() } } }
            .sheet(isPresented: $connects) { ConnectView() }
            .confirmationDialog("Remove this computer?", isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }), titleVisibility: .visible, presenting: removing) { computer in
                Button("Remove \(computer.name)", role: .destructive) { app.remove(computer) }
            } message: { _ in Text("Your chats stay on the computer. To use it here again, scan a new code.") }
        }
    }
}
