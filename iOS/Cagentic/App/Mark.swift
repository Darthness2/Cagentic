import SwiftUI

/// The ring of four arcs. The numbers are those of `design-system/brand/make-icons.py`.
nonisolated struct Ring: Shape {
    static let centres: [Double] = [30, 120, 210, 300]
    static let span = 65.0
    static let radius = 0.3486
    static let stroke = 0.09375

    func path(in rect: CGRect) -> Path {
        let centre = CGPoint(x: rect.midX, y: rect.midY)
        let radius = min(rect.width, rect.height) * Self.radius
        var path = Path()
        for degrees in Self.centres {
            // y grows downwards here, so the angles are negated and their ends change places.
            let start = Angle.degrees(-(degrees + Self.span / 2)), end = Angle.degrees(-(degrees - Self.span / 2))
            path.move(to: CGPoint(x: centre.x + radius * cos(start.radians), y: centre.y + radius * sin(start.radians)))
            path.addArc(center: centre, radius: radius, startAngle: start, endAngle: end, clockwise: false)
        }
        return path
    }
}

/// The mark, and the sign that something is being worked on: then it turns.
struct Mark: View {
    var size: CGFloat = 28
    var turning = false
    @Environment(\.accessibilityReduceMotion) private var still

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 60, paused: !turning || still)) { moment in
            let time = moment.date.timeIntervalSinceReferenceDate
            Ring()
                .stroke(Look.ink, style: StrokeStyle(lineWidth: max(1.5, size * Ring.stroke), lineCap: .round))
                .rotationEffect(.degrees(turning && !still ? Self.turn(time) : 0))
                .opacity(turning && still ? 0.6 : 1)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }

    /// A quarter turn and a breath, over and over: the ring looks the same after each.
    private static func turn(_ time: Double) -> Double {
        let beat = time / 0.9
        let part = beat - beat.rounded(.down)
        let eased = part < 0.5 ? 4 * part * part * part : 1 - pow(-2 * part + 2, 3) / 2
        return (beat.rounded(.down).truncatingRemainder(dividingBy: 4) + eased) * 90
    }
}
