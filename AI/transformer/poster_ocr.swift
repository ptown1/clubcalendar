// Recognize one local image and emit its text in reading order.
import Foundation
import ImageIO
import Vision

do {
    let url = URL(fileURLWithPath: CommandLine.arguments[1])
    guard let image = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw NSError(domain: "UnreadableImage", code: 1)
    }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: 4096
    ]
    guard let bitmap = CGImageSourceCreateThumbnailAtIndex(image, 0, options as CFDictionary) else {
        throw NSError(domain: "UnreadableImage", code: 2)
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    try VNImageRequestHandler(cgImage: bitmap).perform([request])
    for observation in request.results ?? [] {
        if let text = observation.topCandidates(1).first?.string { print(text) }
    }
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
