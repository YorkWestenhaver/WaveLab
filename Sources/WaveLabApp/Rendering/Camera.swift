import simd

/// Orbit camera for the views drawn in three dimensions.
struct OrbitCamera {
    var yaw: Float = 0.62
    var pitch: Float = 0.56
    var distance: Float = 5.4

    mutating func orbit(dx: Float, dy: Float) {
        yaw -= dx * 0.0085
        pitch = max(-1.32, min(1.32, pitch - dy * 0.0085))
    }

    mutating func zoom(by delta: Float) {
        distance = max(2.2, min(11.5, distance - delta))
    }

    /// Where the camera sits when it orbits the origin at `distance`.
    func position(distance: Float) -> SIMD3<Float> {
        let p = max(-1.35, min(1.35, pitch))
        return SIMD3(distance * cos(p) * sin(yaw), distance * sin(p), distance * cos(p) * cos(yaw))
    }

    /// Pulls the camera back in a narrow pane so the box still fits across it.
    static func fitFactor(_ aspect: Float) -> Float { max(1, 1.25 / aspect) }

    static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>) -> simd_float4x4 {
        let f = simd_normalize(target - eye)
        let s = simd_normalize(simd_cross(f, SIMD3(0, 1, 0)))
        let u = simd_cross(s, f)
        return simd_float4x4(columns: (
            SIMD4(s.x, u.x, -f.x, 0),
            SIMD4(s.y, u.y, -f.y, 0),
            SIMD4(s.z, u.z, -f.z, 0),
            SIMD4(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
        ))
    }

    static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1 / tan(fovY * 0.5)
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4(ys / aspect, 0, 0, 0),
            SIMD4(0, ys, 0, 0),
            SIMD4(0, 0, zs, -1),
            SIMD4(0, 0, near * zs, 0)
        ))
    }
}
