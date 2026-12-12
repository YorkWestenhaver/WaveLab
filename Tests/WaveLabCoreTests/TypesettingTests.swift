import XCTest
import SwiftMath
@testable import WaveLabCore

/// Every piece of mathematics a model hands to the interface must typeset.
final class TypesettingTests: XCTestCase {
    private func assertTypesets(_ latex: String, _ context: String) {
        var error: NSError?
        let list = MTMathListBuilder.build(fromString: latex, error: &error)
        XCTAssertNotNil(list, "\(context): \(latex)")
        XCTAssertNil(error, "\(context): \(latex): \(error?.localizedDescription ?? "")")
    }

    /// The parts of `prose` between dollar signs.
    private func mathSegments(_ prose: String) -> [String] {
        let parts = prose.components(separatedBy: "$")
        XCTAssertEqual(parts.count % 2, 1, "unbalanced $ in: \(prose)")
        return stride(from: 1, to: parts.count, by: 2).map { parts[$0] }
    }

    func testEveryModelTypesets() {
        for model in ModelRegistry.standard.models {
            for token in model.equation + model.energy + model.spectrum {
                assertTypesets(token.latex, "\(model.id).\(token.id)")
                for segment in mathSegments(token.explanation) + mathSegments(token.analogy) {
                    assertTypesets(segment, "\(model.id).\(token.id) prose")
                }
                XCTAssertFalse(token.role.contains("$") || token.name.contains("$"), "\(token.id): names and roles are plain text")
            }
            for parameter in model.parameters {
                assertTypesets(parameter.latex, "\(model.id).\(parameter.id)")
            }
        }
    }

    func testTokenAndParameterIdsAreUnique() {
        for model in ModelRegistry.standard.models {
            let tokens = (model.equation + model.energy + model.spectrum).map(\.id)
            XCTAssertEqual(Set(tokens).count, tokens.count, model.id)
            XCTAssertEqual(Set(model.parameters.map(\.id)).count, model.parameters.count, model.id)
            for preset in model.presets {
                for key in preset.values.keys {
                    XCTAssertTrue(model.parameters.contains { $0.id == key }, "\(model.id)/\(preset.id) sets unknown parameter \(key)")
                }
            }
        }
    }
}
