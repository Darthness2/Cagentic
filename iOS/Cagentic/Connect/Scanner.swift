import AVFoundation
import SwiftUI
import VisionKit

struct Scanner: View {
    var isActive: Bool
    var found: (String) -> Void
    @State private var access = AVCaptureDevice.authorizationStatus(for: .video)
    @Environment(\.openURL) private var openURL

    var body: some View {
        ZStack {
            Look.quiet
            if access == .authorized, DataScannerViewController.isSupported {
                Camera(isActive: isActive, found: found)
            } else if access == .denied || access == .restricted {
                VStack(spacing: Look.Space.small) {
                    Text("Cagentic can’t use the camera.").font(.headline)
                    Button("Open Settings") { if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) } }
                }
            } else if access == .authorized {
                Text("This device can’t scan codes. Paste the link instead.")
                    .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center).padding()
            }
        }
        .task {
            if access == .notDetermined {
                _ = await AVCaptureDevice.requestAccess(for: .video)
                access = AVCaptureDevice.authorizationStatus(for: .video)
            }
        }
    }

    private struct Camera: UIViewControllerRepresentable {
        var isActive: Bool
        var found: (String) -> Void

        func makeCoordinator() -> Coordinator { Coordinator(found) }

        func makeUIViewController(context: Context) -> DataScannerViewController {
            let scanner = DataScannerViewController(
                recognizedDataTypes: [.barcode(symbologies: [.qr])], qualityLevel: .balanced,
                isHighFrameRateTrackingEnabled: false, isHighlightingEnabled: true)
            scanner.delegate = context.coordinator
            return scanner
        }

        func updateUIViewController(_ scanner: DataScannerViewController, context: Context) {
            context.coordinator.found = found
            if isActive { try? scanner.startScanning() } else { scanner.stopScanning() }
        }

        static func dismantleUIViewController(_ scanner: DataScannerViewController, coordinator: Coordinator) {
            scanner.stopScanning()
        }

        final class Coordinator: NSObject, DataScannerViewControllerDelegate {
            var found: (String) -> Void
            init(_ found: @escaping (String) -> Void) { self.found = found }

            func dataScanner(_ dataScanner: DataScannerViewController, didAdd addedItems: [RecognizedItem], allItems: [RecognizedItem]) {
                for case .barcode(let code) in addedItems {
                    if let text = code.payloadStringValue { found(text); return }
                }
            }
        }
    }
}
