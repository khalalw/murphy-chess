import Foundation

/// Read seven inputs and one scikit-learn probability per headerless CSV row.
@main
struct CheckPredictions {
    private static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }

    static func main() {
        guard CommandLine.arguments.count == 2 else {
            fail("Usage: CheckPredictions model.json < predictions.csv")
        }
        var count = 0
        var maxError = 0.0
        do {
            let model = try Murphy1(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
            while let line = readLine() {
                let fields = line.split(separator: ",", omittingEmptySubsequences: false)
                let values = fields.compactMap { Double($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
                guard fields.count == Murphy1.featureNames.count + 1, values.count == fields.count,
                      let expected = values.last, (0...1).contains(expected) else {
                    fail("Invalid CSV row \(count + 1)")
                }
                let actual = try model.predict(Array(values.dropLast()))
                let error = abs(actual - expected)
                guard error <= 1e-12 else {
                    fail("Mismatch on row \(count + 1), expected \(expected), got \(actual)")
                }
                maxError = max(maxError, error)
                count += 1
            }
        } catch {
            fail("Check failed after \(count) rows, \(error)")
        }
        guard count > 0 else { fail("No CSV rows supplied") }
        print("count=\(count) max_abs_difference=\(maxError)")
    }
}
