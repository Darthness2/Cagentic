import Foundation

/// What the computer sends, read as it comes.
///
/// The gateway and this app are updated separately. With a `Codable` struct per answer, one field
/// that is missing or of another type makes the whole chat unreadable; here it only makes that one
/// field empty.
nonisolated enum JSON: Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSON])
    case object([String: JSON])

    subscript(key: String) -> JSON {
        if case .object(let fields) = self { return fields[key] ?? .null }
        return .null
    }

    subscript(index: Int) -> JSON {
        if case .array(let items) = self, items.indices.contains(index) { return items[index] }
        return .null
    }

    var isNull: Bool { self == .null }

    var text: String {
        switch self {
        case .string(let value): value
        case .number(let value):
            value == value.rounded() && abs(value) < 1e15 ? String(Int64(value)) : String(value)
        case .bool(let value): value ? "true" : "false"
        default: ""
        }
    }

    var double: Double? {
        switch self {
        case .number(let value): value
        case .string(let value): Double(value.trimmingCharacters(in: .whitespaces))
        default: nil
        }
    }

    var int: Int {
        guard let double, double.isFinite, abs(double) < 1e15 else { return 0 }
        return Int(double)
    }

    var flag: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    var isOn: Bool { flag ?? false }

    var list: [JSON] {
        if case .array(let items) = self { return items }
        return []
    }

    var fields: [String: JSON] {
        if case .object(let fields) = self { return fields }
        return [:]
    }

    static func parse(_ data: Data) -> JSON? {
        guard let value = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed)
        else { return nil }
        return JSON(any: value)
    }

    static func parse(_ text: String) -> JSON? { parse(Data(text.utf8)) }

    init(any value: Any) {
        switch value {
        case let value as NSNumber:
            // A bool is a number to Foundation; only its encoding tells them apart.
            #if canImport(ObjectiveC)
            if CFGetTypeID(value) == CFBooleanGetTypeID() {
                self = .bool(value.boolValue)
                return
            }
            #else
            if String(cString: value.objCType) == "c" {
                self = .bool(value.boolValue)
                return
            }
            #endif
            self = .number(value.doubleValue)
        case let value as String: self = .string(value)
        case let value as [Any]: self = .array(value.map(JSON.init(any:)))
        case let value as [String: Any]: self = .object(value.mapValues(JSON.init(any:)))
        default: self = .null
        }
    }

    private var plain: Any {
        switch self {
        case .null: NSNull()
        case .bool(let value): value
        case .number(let value): value == value.rounded() && abs(value) < 1e15 ? Int64(value) : value
        case .string(let value): value
        case .array(let items): items.map(\.plain)
        case .object(let fields): fields.mapValues(\.plain)
        }
    }

    var data: Data {
        (try? JSONSerialization.data(withJSONObject: plain, options: [.fragmentsAllowed, .sortedKeys]))
            ?? Data("null".utf8)
    }
}

nonisolated extension JSON: ExpressibleByStringLiteral, ExpressibleByBooleanLiteral,
    ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral, ExpressibleByArrayLiteral,
    ExpressibleByDictionaryLiteral, ExpressibleByNilLiteral
{
    init(stringLiteral value: String) { self = .string(value) }
    init(booleanLiteral value: Bool) { self = .bool(value) }
    init(integerLiteral value: Int) { self = .number(Double(value)) }
    init(floatLiteral value: Double) { self = .number(value) }
    init(arrayLiteral elements: JSON...) { self = .array(elements) }
    init(dictionaryLiteral elements: (String, JSON)...) {
        self = .object(Dictionary(elements, uniquingKeysWith: { _, last in last }))
    }
    init(nilLiteral: ()) { self = .null }
}
