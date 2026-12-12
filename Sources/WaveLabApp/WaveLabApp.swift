import AppKit
import SwiftUI

final class WaveLabAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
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
