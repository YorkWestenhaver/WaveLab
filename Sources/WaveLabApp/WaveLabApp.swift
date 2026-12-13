import AppKit
import SwiftUI

final class WaveLabAppDelegate: NSObject, NSApplicationDelegate {
    /// Launched with `-background YES`, the app takes no focus, shows no Dock
    /// icon and keeps its window behind every other. For captures taken
    /// while someone is using the Mac.
    private let staysInBackground = UserDefaults.standard.bool(forKey: "background")

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard staysInBackground else {
            NSApp.setActivationPolicy(.regular)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        NSApp.setActivationPolicy(.accessory)
        for window in NSApp.windows { window.orderBack(nil) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct WaveLabMainApp: App {
    @NSApplicationDelegateAdaptor(WaveLabAppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup("WaveLab") {
            ContentView()
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1480, height: 920)
    }
}
