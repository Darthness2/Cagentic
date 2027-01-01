import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct Composer: View {
    @Bindable var chat: ChatModel
    var sent: () -> Void
    @Environment(AppModel.self) private var app
    @FocusState private var focused: Bool
    @State private var photos: [PhotosPickerItem] = []
    @State private var picksPhotos = false
    @State private var picksFiles = false
    @State private var takesPhoto = false
    @State private var uploading = 0
    @State private var asksAbout: String?

    var body: some View {
        VStack(spacing: 0) {
            if !chat.files.isEmpty || uploading > 0 { attached }
            HStack(alignment: .bottom, spacing: 0) {
                Menu {
                    Button("Files", systemImage: "folder") { picksFiles = true }
                    Button("Photos", systemImage: "photo.on.rectangle") { picksPhotos = true }
                    if UIImagePickerController.isSourceTypeAvailable(.camera) {
                        Button("Camera", systemImage: "camera") { takesPhoto = true }
                    }
                } label: {
                    Image(systemName: "plus").font(.body.weight(.medium)).frame(width: 44, height: 44).contentShape(.rect)
                }
                .accessibilityLabel("Add a file")
                TextField("Message", text: $chat.draft, axis: .vertical)
                    .lineLimit(1...8).focused($focused).padding(.vertical, 11)
                    .accessibilityIdentifier("message")
                if chat.transcript.isAnswering {
                    SendButton(symbol: "stop.fill", label: "Stop") { chat.stop() }
                } else {
                    SendButton(symbol: "arrow.up", label: "Send") { send() }.disabled(!chat.canSend || uploading > 0)
                }
            }
        }
        .padding(4)
        .glassEffect(.regular.interactive(), in: .rect(cornerRadius: Look.Round.bar))
        .padding(.horizontal, 12).padding(.bottom, Look.Space.small)
        .photosPicker(isPresented: $picksPhotos, selection: $photos, maxSelectionCount: 5, matching: .images)
        .onChange(of: photos) { _, picked in
            guard !picked.isEmpty else { return }
            photos = []
            for photo in picked {
                add("photo.jpg") {
                    guard let data = try await photo.loadTransferable(type: Data.self) else { throw CocoaError(.fileReadUnknown) }
                    return data
                }
            }
        }
        .fileImporter(isPresented: $picksFiles, allowedContentTypes: [.item], allowsMultipleSelection: true) { result in
            guard case .success(let urls) = result else { return }
            for url in urls { add(url.lastPathComponent) { try await Self.read(url) } }
        }
        .fullScreenCover(isPresented: $takesPhoto) {
            CameraView { image in
                if let data = image.jpegData(compressionQuality: 0.9) { add("photo.jpg") { data } }
            }
            .ignoresSafeArea()
        }
        .alert("Send this to \(asksAbout ?? "")?", isPresented: Binding(get: { asksAbout != nil }, set: { if !$0 { asksAbout = nil } }), presenting: asksAbout) { company in
            Button("Send to \(company)") { app.agree(to: company); send() }
            Button("Cancel", role: .cancel) {}
        } message: { company in
            Text("This model runs at \(company), not on your computer. Your messages in this chat and the files you add go there, under your own account with them. You are asked once.")
        }
    }

    private func send() {
        guard chat.canSend else { return }
        if let company = Model.company(chat.model), !app.agreed.contains(company) {
            asksAbout = company
            return
        }
        chat.send()
        focused = false
        sent()
    }

    private var attached: some View {
        ScrollView(.horizontal) {
            HStack(spacing: Look.Space.small) {
                ForEach(chat.files) { file in
                    HStack(spacing: 6) {
                        Image(systemName: file.isPicture ? "photo" : "doc")
                        Text(file.name).lineLimit(1).frame(maxWidth: 160)
                        Button("Remove \(file.name)", systemImage: "xmark") { chat.files.removeAll { $0.id == file.id } }
                            .labelStyle(.iconOnly).imageScale(.small).frame(width: 32, height: 36).contentShape(.rect)
                    }
                    .font(.subheadline).padding(.leading, 12).background(Look.ink.opacity(0.08), in: .capsule)
                }
                if uploading > 0 {
                    HStack(spacing: 8) { Mark(size: 18, turning: true); Text("Adding") }
                        .font(.subheadline).foregroundStyle(.secondary).padding(.horizontal, 12).frame(height: 36)
                }
            }
            .padding(Look.Space.small)
        }
        .scrollIndicators(.hidden)
    }

    private func add(_ name: String, _ load: @escaping () async throws -> Data) {
        uploading += 1
        Task {
            defer { uploading -= 1 }
            do {
                var (name, data) = (name, try await load())
                if let smaller = await Self.smaller(data, name) { (name, data) = smaller }
                chat.files.append(try await chat.upload(name, data))
            } catch let error as LineError { chat.problem = error.words } catch {
                chat.problem = "“\(name)” couldn’t be read."
            }
        }
    }

    @concurrent private static func read(_ url: URL) async throws -> Data {
        let open = url.startAccessingSecurityScopedResource()
        defer { if open { url.stopAccessingSecurityScopedResource() } }
        return try Data(contentsOf: url)
    }

    /// A photo has 12 million points and a model looks at two. It is also turned upright here, and
    /// what the camera wrote into it (the place, for one) stays on the phone.
    @concurrent private static func smaller(_ data: Data, _ name: String) async -> (String, Data)? {
        guard UTType(filenameExtension: (name as NSString).pathExtension)?.conforms(to: .image) == true,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let small = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 2048,
              ] as CFDictionary),
              let jpeg = UIImage(cgImage: small).jpegData(compressionQuality: 0.85)
        else { return nil }
        return ((name as NSString).deletingPathExtension + ".jpg", jpeg)
    }
}

private struct CameraView: UIViewControllerRepresentable {
    var took: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeCoordinator() -> Coordinator { Coordinator(self) }
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ picker: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        private let view: CameraView
        init(_ view: CameraView) { self.view = view }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let image = info[.originalImage] as? UIImage { view.took(image) }
            view.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { view.dismiss() }
    }
}
