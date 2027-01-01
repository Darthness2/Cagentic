import Foundation
import Security

/// The key each computer gave this phone. It never leaves this device, not in a backup either.
nonisolated enum Keychain {
    private static func item(_ id: String) -> [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: "com.cagentic.mobile.computer", kSecAttrAccount: id]
    }

    static func save(_ token: String, for id: String) throws {
        SecItemDelete(item(id) as CFDictionary)
        var new = item(id)
        new[kSecValueData] = Data(token.utf8)
        new[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let status = SecItemAdd(new as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw LineError.refused("The key couldn’t be saved on this iPhone.", code: "", status: Int(status))
        }
    }

    static func token(for id: String) -> String? {
        var asked = item(id)
        asked[kSecReturnData] = true
        var found: CFTypeRef?
        guard SecItemCopyMatching(asked as CFDictionary, &found) == errSecSuccess, let data = found as? Data
        else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func delete(_ id: String) { SecItemDelete(item(id) as CFDictionary) }

    /// The Keychain outlives the app, and a phone set up anew starts without old keys.
    static func deleteAll() {
        SecItemDelete([kSecClass: kSecClassGenericPassword, kSecAttrService: "com.cagentic.mobile.computer"] as CFDictionary)
    }
}
