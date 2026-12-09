import Foundation
import AppKit
import CoreGraphics
import CoreText
import Vision

// MARK: - Config Models

struct PosterConfig: Codable {
    let width: Int
    let height: Int
    let paperHex: String
    let halftonePitch: Double
    let showSwatch: Bool
    let hexFontName: String?
    let hexTextColorHex: String?
    let usePetalColorForText: Bool?
    let flowers: [FlowerItem]
}

struct FlowerItem: Codable {
    let id: String
    let name: String
    let photo: String
    let petalHex: String?
    let textColorHex: String?
    let detailColorHex: String?
    let zoom: Double?
    let offsetX: Double?
    let offsetY: Double?
    let textCenterX: Double?
    let textBottomY: Double?
    let textMaxHeight: Double?
    let fadeStartFrac: Double?
    let fadeEndFrac: Double?
}

struct RGB {
    var r: Double
    var g: Double
    var b: Double

    static func fromHex(_ hex: String) -> RGB {
        let cleaned = hex.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "#", with: "")
        var val: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&val)
        return RGB(
            r: Double((val >> 16) & 0xFF),
            g: Double((val >> 8) & 0xFF),
            b: Double(val & 0xFF)
        )
    }

    func toHex() -> String {
        let ri = Int(min(255, max(0, r.rounded())))
        let gi = Int(min(255, max(0, g.rounded())))
        let bi = Int(min(255, max(0, b.rounded())))
        return String(format: "#%02X%02X%02X", ri, gi, bi)
    }

    func darkened(_ factor: Double) -> RGB {
        return RGB(r: r * factor, g: g * factor, b: b * factor)
    }
}

@inline(__always)
func clamp01(_ v: Double) -> Double {
    return min(1.0, max(0.0, v))
}

@inline(__always)
func smoothstep(_ edge0: Double, _ edge1: Double, _ x: Double) -> Double {
    let t = clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)
}

@inline(__always)
func lerp(_ a: Double, _ b: Double, _ t: Double) -> Double {
    return a + (b - a) * t
}

@inline(__always)
func paperNoise(_ x: Int, _ y: Int) -> Double {
    var n = UInt32(truncatingIfNeeded: x) &* 374761393 &+ UInt32(truncatingIfNeeded: y) &* 668265263
    n = (n ^ (n >> 13)) &* 1274126177
    n = n ^ (n >> 16)
    return (Double(n & 0xFFFF) / 65535.0 - 0.5) * 2.0
}

// MARK: - Vision Foreground Mask

func generateForegroundMask(imageURL: URL) throws -> CGImage {
    let request = VNGenerateForegroundInstanceMaskRequest()
    let handler = VNImageRequestHandler(url: imageURL, options: [:])
    try handler.perform([request])
    guard let observation = request.results?.first else {
        throw NSError(domain: "PosterGen", code: 1, userInfo: [NSLocalizedDescriptionKey: "Vision returned no foreground observation"])
    }
    let maskBuffer = try observation.generateScaledMaskForImage(forInstances: observation.allInstances, from: handler)
    CVPixelBufferLockBaseAddress(maskBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(maskBuffer, .readOnly) }

    let mw = CVPixelBufferGetWidth(maskBuffer)
    let mh = CVPixelBufferGetHeight(maskBuffer)
    let fmt = CVPixelBufferGetPixelFormatType(maskBuffer)
    let baseAddr = CVPixelBufferGetBaseAddress(maskBuffer)!
    let srcBpr = CVPixelBufferGetBytesPerRow(maskBuffer)

    var grayBytes = [UInt8](repeating: 0, count: mw * mh)
    if fmt == kCVPixelFormatType_OneComponent32Float {
        for y in 0..<mh {
            let rowPtr = baseAddr.advanced(by: y * srcBpr).assumingMemoryBound(to: Float32.self)
            for x in 0..<mw {
                let v = clamp01(Double(rowPtr[x]))
                grayBytes[y * mw + x] = UInt8((v * 255.0).rounded())
            }
        }
    } else {
        for y in 0..<mh {
            let rowPtr = baseAddr.advanced(by: y * srcBpr).assumingMemoryBound(to: UInt8.self)
            for x in 0..<mw {
                grayBytes[y * mw + x] = rowPtr[x]
            }
        }
    }

    let grayCS = CGColorSpaceCreateDeviceGray()
    guard let ctx = CGContext(
        data: &grayBytes,
        width: mw,
        height: mh,
        bitsPerComponent: 8,
        bytesPerRow: mw,
        space: grayCS,
        bitmapInfo: CGImageAlphaInfo.none.rawValue
    ), let cgMask = ctx.makeImage() else {
        throw NSError(domain: "PosterGen", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to build CGImage from Vision mask"])
    }
    return cgMask
}

// MARK: - Automatic Palette Extraction

func rgbToHSV(_ r: Double, _ g: Double, _ b: Double) -> (h: Double, s: Double, v: Double) {
    let rn = r / 255.0, gn = g / 255.0, bn = b / 255.0
    let mx = max(rn, max(gn, bn))
    let mn = min(rn, min(gn, bn))
    let d = mx - mn
    var h = 0.0
    if d > 1e-6 {
        if mx == rn {
            h = 60.0 * (((gn - bn) / d).truncatingRemainder(dividingBy: 6.0))
        } else if mx == gn {
            h = 60.0 * ((bn - rn) / d + 2.0)
        } else {
            h = 60.0 * ((rn - gn) / d + 4.0)
        }
        if h < 0 { h += 360.0 }
    }
    let s = mx > 1e-6 ? d / mx : 0.0
    return (h, s, mx)
}

func extractAutoPalette(photoBuf: [UInt8], maskBuf: [UInt8], w: Int, h: Int) -> (petal: RGB, text: RGB) {
    // 1. Find dominant vibrant petal color from foreground (preferring non-foliage hues, fallback to any saturated foreground)
    var petalSamples: [(Double, Double, Double, Double)] = [] // r, g, b, hue
    var foliageSamples: [(Double, Double, Double)] = []
    var darkAccentSamples: [(Double, Double, Double)] = []

    let step = 3
    for y in stride(from: 0, to: h, by: step) {
        for x in stride(from: 0, to: w, by: step) {
            let m = Double(maskBuf[y * w + x]) / 255.0
            if m < 0.7 { continue }
            let i = (y * w + x) * 4
            let r = Double(photoBuf[i]), g = Double(photoBuf[i + 1]), b = Double(photoBuf[i + 2])
            let hsv = rgbToHSV(r, g, b)
            // Foliage green range: hue ~75..165, moderate-dark value
            if hsv.h >= 72 && hsv.h <= 165 && hsv.s >= 0.18 && hsv.v >= 0.14 && hsv.v <= 0.58 {
                foliageSamples.append((r, g, b))
            } else if hsv.s >= 0.25 && hsv.v >= 0.30 {
                petalSamples.append((r, g, b, hsv.h))
            }
            if hsv.s >= 0.16 && hsv.v >= 0.16 && hsv.v <= 0.45 {
                darkAccentSamples.append((r, g, b))
            }
        }
    }

    // Group petal samples into 12 hue buckets to pick the dominant petal hue cluster
    var petalRGB = RGB(r: 216, g: 184, b: 29)
    if !petalSamples.isEmpty {
        var buckets = [[(Double, Double, Double)]](repeating: [], count: 12)
        for s in petalSamples {
            let bIdx = min(11, Int(s.3 / 30.0))
            buckets[bIdx].append((s.0, s.1, s.2))
        }
        if let best = buckets.max(by: { $0.count < $1.count }), !best.isEmpty {
            let rs = best.map { $0.0 }.sorted()
            let gs = best.map { $0.1 }.sorted()
            let bs = best.map { $0.2 }.sorted()
            let mid = best.count / 2
            petalRGB = RGB(r: rs[mid], g: gs[mid], b: bs[mid])
        }
    }

    // Text color: prefer rich muted botanical foliage color if abundant, else dark saturated accent
    var textRGB = RGB(r: 68, g: 86, b: 58)
    let chosenPool = foliageSamples.count > 120 ? foliageSamples : darkAccentSamples
    if !chosenPool.isEmpty {
        let rs = chosenPool.map { $0.0 }.sorted()
        let gs = chosenPool.map { $0.1 }.sorted()
        let bs = chosenPool.map { $0.2 }.sorted()
        let mid = chosenPool.count / 2
        textRGB = RGB(r: rs[mid], g: gs[mid], b: bs[mid])
        // Ensure good editorial contrast against warm off-white paper (keep luminance moderate-dark)
        let lum = 0.299 * textRGB.r + 0.587 * textRGB.g + 0.114 * textRGB.b
        if lum > 105 {
            let scale = 88.0 / lum
            textRGB = textRGB.darkened(scale)
        } else if lum < 45 {
            let scale = 60.0 / max(1.0, lum)
            textRGB = RGB(r: min(255, textRGB.r * scale), g: min(255, textRGB.g * scale), b: min(255, textRGB.b * scale))
        }
    }

    return (petalRGB, textRGB)
}

// MARK: - Vertical Text Rendering (90° Counterclockwise, Bottom to Top)

func renderVerticalTitleLayer(
    text: String,
    color: RGB,
    canvasW: Int,
    canvasH: Int,
    centerX: Double,
    bottomYTopDown: Double,
    maxHeight: Double
) -> (rgba: [UInt8], alpha: [UInt8]) {
    let bpr = canvasW * 4
    var rgba = [UInt8](repeating: 0, count: canvasH * bpr)
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: &rgba,
        width: canvasW,
        height: canvasH,
        bitsPerComponent: 8,
        bytesPerRow: bpr,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.setAllowsFontSmoothing(true)
    ctx.setShouldSmoothFonts(true)

    let fontName = "BodoniSvtyTwoITCTT-Bold" as CFString
    let maxFontSize = 560.0
    let minFontSize = 180.0
    var chosenFontSize = maxFontSize
    var chosenKern = 14.0

    func makeLine(size: Double, kern: Double) -> (CTLine, CGFloat, CGFloat) {
        let font = CTFontCreateWithName(fontName, CGFloat(size), nil)
        let cgColor = CGColor(
            colorSpace: cs,
            components: [CGFloat(color.r / 255.0), CGFloat(color.g / 255.0), CGFloat(color.b / 255.0), 1.0]
        )!
        let attrs: [NSAttributedString.Key: Any] = [
            kCTFontAttributeName as NSAttributedString.Key: font,
            kCTForegroundColorAttributeName as NSAttributedString.Key: cgColor,
            kCTKernAttributeName as NSAttributedString.Key: CGFloat(kern)
        ]
        let attrStr = NSAttributedString(string: text, attributes: attrs)
        let line = CTLineCreateWithAttributedString(attrStr)
        let bounds = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
        let capH = CTFontGetCapHeight(font)
        return (line, bounds.width, capH)
    }

    // Auto-fit vertical length to maxHeight AND cap height within ~66% of canvas width
    let maxCapW = Double(canvasW) * 0.66
    var bestLine: CTLine?
    var bestLineW: CGFloat = 0
    var bestCapH: CGFloat = 0

    for fs in stride(from: maxFontSize, through: minFontSize, by: -4.0) {
        let kern = max(4.0, fs * 0.032)
        let (line, lw, capH) = makeLine(size: fs, kern: kern)
        if Double(lw) <= maxHeight && Double(capH) <= maxCapW {
            chosenFontSize = fs
            chosenKern = kern
            bestLine = line
            bestLineW = lw
            bestCapH = capH
            break
        }
    }
    if bestLine == nil {
        let (line, lw, capH) = makeLine(size: minFontSize, kern: 4.0)
        chosenFontSize = minFontSize
        chosenKern = 4.0
        bestLine = line
        bestLineW = lw
        bestCapH = capH
    }

    let line = bestLine!
    let glyphBounds = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
    let cgBottomY = CGFloat(canvasH) - CGFloat(bottomYTopDown)

    // Rotate +90° counterclockwise: +X runs UPWARD (bottom to top), +Y runs LEFT
    // Center the glyph vertical cap-height horizontally around centerX
    let glyphMinY = glyphBounds.minY
    let glyphMidY = glyphMinY + glyphBounds.height * 0.5
    ctx.saveGState()
    ctx.translateBy(x: CGFloat(centerX) + glyphMidY, y: cgBottomY - glyphBounds.minX)
    ctx.rotate(by: .pi / 2.0)
    ctx.textPosition = .zero
    CTLineDraw(line, ctx)
    ctx.restoreGState()

    var alpha = [UInt8](repeating: 0, count: canvasW * canvasH)
    for i in 0..<(canvasW * canvasH) {
        alpha[i] = rgba[i * 4 + 3]
    }
    _ = (chosenFontSize, chosenKern, bestLineW, bestCapH)
    return (rgba, alpha)
}

// MARK: - Top Minimalist HEX Code + Swatch (Rendered BEFORE halftone so it shares the exact same CMYK halftone effect)

func renderTopHexLayer(
    canvasW: Int,
    canvasH: Int,
    hexString: String,
    petalColor: RGB,
    textColor: RGB,
    showSwatch: Bool,
    hexFontName: String
) -> (rgba: [UInt8], textMask: [Double], swatchMask: [Double]) {
    let bpr = canvasW * 4
    var rgba = [UInt8](repeating: 0, count: canvasH * bpr)
    var textMask = [Double](repeating: 0.0, count: canvasW * canvasH)
    var swatchMask = [Double](repeating: 0.0, count: canvasW * canvasH)

    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: &rgba,
        width: canvasW,
        height: canvasH,
        bitsPerComponent: 8,
        bytesPerRow: bpr,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!

    let cgColor = CGColor(
        colorSpace: cs,
        components: [CGFloat(textColor.r / 255.0), CGFloat(textColor.g / 255.0), CGFloat(textColor.b / 255.0), 1.0]
    )!

    // Clean, architectural lining-figure font (e.g. DINAlternate-Bold) where #, 0-9, and A-F share strictly uniform height
    let targetW = CGFloat(canvasW) * 0.80
    let fontName = hexFontName as CFString
    var bestLine: CTLine!
    var bestBounds = CGRect.zero

    for sz in stride(from: 172.0, through: 64.0, by: -2.0) {
        let font = CTFontCreateWithName(fontName, CGFloat(sz), nil)
        let attrs: [NSAttributedString.Key: Any] = [
            kCTFontAttributeName as NSAttributedString.Key: font,
            kCTForegroundColorAttributeName as NSAttributedString.Key: cgColor,
            kCTKernAttributeName as NSAttributedString.Key: CGFloat(sz * 0.06)
        ]
        let line = CTLineCreateWithAttributedString(NSAttributedString(string: hexString.uppercased(), attributes: attrs))
        let b = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
        if b.width <= targetW {
            bestLine = line
            bestBounds = b
            break
        }
    }

    let textStartX = (CGFloat(canvasW) - bestBounds.width) * 0.5
    let textTopYTopDown: CGFloat = 145.0
    let textBottomYTopDown = textTopYTopDown + bestBounds.height
    let textBaselineCGY = CGFloat(canvasH) - textBottomYTopDown - bestBounds.minY

    ctx.saveGState()
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.setAllowsFontSmoothing(true)
    ctx.setShouldSmoothFonts(true)
    ctx.textPosition = CGPoint(x: textStartX - bestBounds.minX, y: textBaselineCGY)
    CTLineDraw(bestLine, ctx)
    ctx.restoreGState()

    // Record text alpha mask before drawing swatch
    for p in 0..<(canvasW * canvasH) {
        let a = Double(rgba[p * 4 + 3]) / 255.0
        if a > 0.0 {
            textMask[p] = a
        }
    }

    if showSwatch {
        let barH: CGFloat = 40.0
        let barGap: CGFloat = 34.0
        let barTopYTopDown = textBottomYTopDown + barGap
        let barCGY = CGFloat(canvasH) - barTopYTopDown - barH
        let barRect = CGRect(
            x: textStartX.rounded(),
            y: barCGY.rounded(),
            width: bestBounds.width.rounded(),
            height: barH
        )
        ctx.saveGState()
        ctx.setFillColor(
            red: CGFloat(petalColor.r / 255.0),
            green: CGFloat(petalColor.g / 255.0),
            blue: CGFloat(petalColor.b / 255.0),
            alpha: 1.0
        )
        ctx.fill(barRect)
        ctx.restoreGState()

        let y0 = max(0, Int(barTopYTopDown.rounded()))
        let y1 = min(canvasH, Int((barTopYTopDown + barH).rounded()))
        let x0 = max(0, Int(textStartX.rounded()))
        let x1 = min(canvasW, Int((textStartX + bestBounds.width).rounded()))
        for y in y0..<y1 {
            for x in x0..<x1 {
                swatchMask[y * canvasW + x] = 1.0
            }
        }
    }

    return (rgba, textMask, swatchMask)
}

// MARK: - Unified Vintage CMYK Halftone Screen

struct CMYKPlate {
    let ca: Double
    let sa: Double
    let ox: Double
    let oy: Double
    let absR: Double
    let absG: Double
    let absB: Double

    init(deg: Double, ox: Double, oy: Double, absR: Double, absG: Double, absB: Double) {
        let rad = deg * .pi / 180.0
        self.ca = cos(rad)
        self.sa = sin(rad)
        self.ox = ox
        self.oy = oy
        self.absR = absR
        self.absG = absG
        self.absB = absB
    }
}

func applyUnifiedCMYKHalftone(
    buf: inout [UInt8],
    fgAlpha: [Double],
    textAlpha: [Double],
    swatchAlpha: [Double],
    w: Int,
    h: Int,
    paper: RGB,
    pitch: Double
) {
    let plates = [
        CMYKPlate(deg: 15.0, ox:  0.48, oy: -0.36, absR: 0.84, absG: 0.14, absB: 0.06), // Cyan
        CMYKPlate(deg: 75.0, ox: -0.42, oy:  0.38, absR: 0.10, absG: 0.78, absB: 0.22), // Magenta
        CMYKPlate(deg:  0.0, ox:  0.28, oy:  0.44, absR: 0.03, absG: 0.08, absB: 0.84), // Yellow
        CMYKPlate(deg: 45.0, ox:  0.00, oy:  0.00, absR: 0.86, absG: 0.86, absB: 0.84)  // Key
    ]

    let invPR = 1.0 / max(1.0, paper.r)
    let invPG = 1.0 / max(1.0, paper.g)
    let invPB = 1.0 / max(1.0, paper.b)
    let invPitch = 1.0 / pitch

    for y in 0..<h {
        let rowBase = y * w
        let dy = Double(y)
        for x in 0..<w {
            let pIdx = rowBase + x
            let i = pIdx * 4
            let r = Double(buf[i])
            let g = Double(buf[i + 1])
            let b = Double(buf[i + 2])

            let c0 = 1.0 - clamp01(r * invPR)
            let m0 = 1.0 - clamp01(g * invPG)
            let y0 = 1.0 - clamp01(b * invPB)

            // Skip nearly pure clean paper pixels -> add only subtle organic paper tooth
            let maxInk = max(c0, max(m0, y0))
            let tooth = paperNoise(x, y) * 1.8
            if maxInk < 0.012 {
                buf[i]     = UInt8(min(255.0, max(0.0, (paper.r + tooth).rounded())))
                buf[i + 1] = UInt8(min(255.0, max(0.0, (paper.g + tooth).rounded())))
                buf[i + 2] = UInt8(min(255.0, max(0.0, (paper.b + tooth * 0.9).rounded())))
                continue
            }

            let kRaw = min(c0, min(m0, y0))
            let k = pow(kRaw, 1.15) * 0.76
            let denom = max(0.08, 1.0 - k * 0.82)
            let c = clamp01((c0 - k * 0.82) / denom)
            let m = clamp01((m0 - k * 0.82) / denom)
            let yv = clamp01((y0 - k * 0.82) / denom)

            let inks = (c, m, yv, k)
            let dx = Double(x)

            var hr = paper.r
            var hg = paper.g
            var hb = paper.b

            @inline(__always)
            func applyPlate(_ pl: CMYKPlate, _ density: Double) {
                if density < 0.014 { return }
                let px = dx + pl.ox
                let py = dy + pl.oy
                let u = px * pl.ca + py * pl.sa
                let v = -px * pl.sa + py * pl.ca
                let cu = (u * invPitch).rounded() * pitch
                let cv = (v * invPitch).rounded() * pitch
                let dist = hypot(u - cu, v - cv)
                let rad = pitch * 0.57 * sqrt(density)
                let cov = 1.0 - smoothstep(rad - 0.55, rad + 0.55, dist)
                hr *= (1.0 - cov * pl.absR)
                hg *= (1.0 - cov * pl.absG)
                hb *= (1.0 - cov * pl.absB)
            }

            applyPlate(plates[0], inks.0)
            applyPlate(plates[1], inks.1)
            applyPlate(plates[2], inks.2)
            applyPlate(plates[3], inks.3)

            // Blend strength: strongest on fading background/wall, crisp editorial halftone on letters & realistic photo
            let fg = fgAlpha[pIdx]
            let tx = textAlpha[pIdx]
            let sw = swatchAlpha[pIdx]
            var strength = 0.84 // background wall / tablecloth / fade zone
            if tx > 0.05 && fg < 0.5 {
                // Inside large vertical letters AND HEX header: clearly visible fine circular CMYK dots while keeping hairlines unbroken
                strength = lerp(0.84, 0.64, tx)
            }
            if sw > 0.5 {
                // Subtle halftone on color swatch bar so it belongs to the same vintage print while keeping pure petal hue
                strength = 0.42
            }
            if fg > 0.05 {
                // On foreground floral subject: preserve fuzzy photographic petal texture + clear halftone print feel
                strength = lerp(strength, 0.62, fg)
            }

            let outR = lerp(r, hr, strength) + tooth
            let outG = lerp(g, hg, strength) + tooth
            let outB = lerp(b, hb, strength) + tooth * 0.9

            buf[i]     = UInt8(min(255.0, max(0.0, outR.rounded())))
            buf[i + 1] = UInt8(min(255.0, max(0.0, outG.rounded())))
            buf[i + 2] = UInt8(min(255.0, max(0.0, outB.rounded())))
        }
    }
}

// MARK: - Render Single Poster

func renderPoster(item: FlowerItem, config: PosterConfig, baseDir: URL) throws {
    let photoURL = baseDir.appendingPathComponent(item.photo)
    guard FileManager.default.fileExists(atPath: photoURL.path) else {
        print("Skipping \(item.id) (\(item.name)): photo not found at \(item.photo)")
        return
    }

    guard let srcNS = NSImage(contentsOf: photoURL),
          let srcCG = srcNS.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        throw NSError(domain: "PosterGen", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to load \(photoURL.path)"])
    }

    let W = config.width
    let H = config.height
    let paper = RGB.fromHex(config.paperHex)
    let cs = CGColorSpaceCreateDeviceRGB()
    let bpr = W * 4

    print("Generating \(item.id) (\(item.name)) -> \(W)x\(H)...")

    // 1. Vision foreground mask
    let maskCG = try generateForegroundMask(imageURL: photoURL)

    // 2. Compute photo placement at bottom of 720x4096 canvas preserving natural aspect ratio
    let srcW = Double(srcCG.width)
    let srcH = Double(srcCG.height)
    let zoom = item.zoom ?? 1.18
    let drawW = Double(W) * zoom
    let drawH = drawW * (srcH / srcW)
    let drawX = (Double(W) - drawW) * 0.5 + (item.offsetX ?? 0.0)
    let photoBottomYTopDown = Double(H) + (item.offsetY ?? 0.0)
    let photoTopYTopDown = photoBottomYTopDown - drawH
    let cgDrawRect = CGRect(
        x: drawX,
        y: Double(H) - photoBottomYTopDown,
        width: drawW,
        height: drawH
    )

    // Draw scaled source photo into full-canvas RGBA buffer
    var photoBuf = [UInt8](repeating: 0, count: H * bpr)
    for p in 0..<(W * H) {
        photoBuf[p * 4]     = UInt8(paper.r)
        photoBuf[p * 4 + 1] = UInt8(paper.g)
        photoBuf[p * 4 + 2] = UInt8(paper.b)
        photoBuf[p * 4 + 3] = 255
    }
    let photoCtx = CGContext(
        data: &photoBuf, width: W, height: H,
        bitsPerComponent: 8, bytesPerRow: bpr, space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    photoCtx.interpolationQuality = .high
    photoCtx.draw(srcCG, in: cgDrawRect)

    // Draw aligned Vision mask into full-canvas 8-bit grayscale buffer
    var maskBuf = [UInt8](repeating: 0, count: W * H)
    let grayCS = CGColorSpaceCreateDeviceGray()
    let maskCtx = CGContext(
        data: &maskBuf, width: W, height: H,
        bitsPerComponent: 8, bytesPerRow: W, space: grayCS,
        bitmapInfo: CGImageAlphaInfo.none.rawValue
    )!
    maskCtx.interpolationQuality = .high
    maskCtx.draw(maskCG, in: cgDrawRect)

    // 3. Determine petal HEX & typography colors (manual overrides or automatic from photo)
    let autoPal = extractAutoPalette(photoBuf: photoBuf, maskBuf: maskBuf, w: W, h: H)
    let petalRGB = item.petalHex.map { RGB.fromHex($0) } ?? autoPal.petal
    let petalHexStr = item.petalHex?.uppercased() ?? petalRGB.toHex()
    let usePetalForText = config.usePetalColorForText ?? false
    let textRGB: RGB
    if usePetalForText {
        textRGB = petalRGB
    } else {
        textRGB = item.textColorHex.map { RGB.fromHex($0) } ?? autoPal.text
    }
    let hexTextRGB = config.hexTextColorHex.map { RGB.fromHex($0) } ?? textRGB

    // 4. Render 90° vertical title layer (bottom-to-top) + matching halftone HEX header layer
    let textCenterX = item.textCenterX ?? (Double(W) * 0.5)
    let textBottomY = item.textBottomY ?? 2940.0
    let textMaxH = item.textMaxHeight ?? 2340.0
    let titleLayer = renderVerticalTitleLayer(
        text: item.name.uppercased(),
        color: textRGB,
        canvasW: W,
        canvasH: H,
        centerX: textCenterX,
        bottomYTopDown: textBottomY,
        maxHeight: textMaxH
    )
    let hexLayer = renderTopHexLayer(
        canvasW: W,
        canvasH: H,
        hexString: petalHexStr,
        petalColor: petalRGB,
        textColor: hexTextRGB,
        showSwatch: config.showSwatch,
        hexFontName: config.hexFontName ?? "DINAlternate-Bold"
    )

    // Estimate upper-wall background color (for cleaning trapped wall haze inside tiny foliage gaps)
    var wallRs: [Double] = [], wallGs: [Double] = [], wallBs: [Double] = []
    let topPhotoYInt = max(0, Int(photoTopYTopDown))
    let midPhotoYInt = min(H, Int(photoTopYTopDown + drawH * 0.55))
    for y in stride(from: topPhotoYInt, to: midPhotoYInt, by: 4) {
        for x in stride(from: 0, to: W, by: 4) {
            if maskBuf[y * W + x] < 20 {
                let idx = (y * W + x) * 4
                wallRs.append(Double(photoBuf[idx]))
                wallGs.append(Double(photoBuf[idx + 1]))
                wallBs.append(Double(photoBuf[idx + 2]))
            }
        }
    }
    var hasWallRef = false
    var wallRef = RGB(r: 195, g: 170, b: 145)
    if wallRs.count > 60 {
        wallRs.sort(); wallGs.sort(); wallBs.sort()
        let mid = wallRs.count / 2
        wallRef = RGB(r: wallRs[mid], g: wallGs[mid], b: wallBs[mid])
        hasWallRef = true
    }

    // 5. Composite 3 layers cleanly (dissolving background -> 90° vertical title -> foreground flower)
    var compBuf = [UInt8](repeating: 0, count: H * bpr)
    var fgAlphaArr = [Double](repeating: 0.0, count: W * H)
    var txAlphaArr = [Double](repeating: 0.0, count: W * H)

    let fadeStart = item.fadeStartFrac ?? 0.20
    let fadeEnd = item.fadeEndFrac ?? 0.88

    for y in 0..<H {
        // Height fraction from bottom of photo (0 at bottom, 1 at photoTopYTopDown)
        let tFromBottom = (photoBottomYTopDown - Double(y)) / max(1.0, drawH)
        let inPhotoY = (Double(y) >= photoTopYTopDown && Double(y) < photoBottomYTopDown)
        // Keep the very bottom scene (tablecloth / vase base) unbroken
        let fullSceneKeep = inPhotoY ? (1.0 - smoothstep(0.15, 0.27, tFromBottom)) : 0.0

        for x in 0..<W {
            let pIdx = y * W + x
            let i = pIdx * 4

            let pr = Double(photoBuf[i])
            let pg = Double(photoBuf[i + 1])
            let pb = Double(photoBuf[i + 2])

            // Subtle organic x-variation in background fade height so no straight horizontal cutoff appears
            let xFrac = Double(x) / Double(W)
            let localBias = (xFrac - 0.45) * 0.09 + sin(xFrac * .pi * 2.0) * 0.03
            let localFade = smoothstep(fadeStart, fadeEnd, tFromBottom - localBias)
            let bgKeep = inPhotoY ? pow(1.0 - localFade, 1.35) : 0.0

            // Layer 1: Paper + smoothly fading photo background
            var cr = lerp(paper.r, pr, bgKeep)
            var cg = lerp(paper.g, pg, bgKeep)
            var cb = lerp(paper.b, pb, bgKeep)

            // Layer 2: Large vertical 90° serif lettering + top HEX header (both receive identical CMYK halftone effect)
            let ta = Double(titleLayer.alpha[pIdx]) / 255.0
            let ha = hexLayer.textMask[pIdx]
            let sa = hexLayer.swatchMask[pIdx]
            txAlphaArr[pIdx] = max(ta, ha)
            if ta > 0.0 {
                cr = cr * (1.0 - ta) + textRGB.r * ta
                cg = cg * (1.0 - ta) + textRGB.g * ta
                cb = cb * (1.0 - ta) + textRGB.b * ta
            }
            if ha > 0.0 {
                cr = cr * (1.0 - ha) + hexTextRGB.r * ha
                cg = cg * (1.0 - ha) + hexTextRGB.g * ha
                cb = cb * (1.0 - ha) + hexTextRGB.b * ha
            }
            if sa > 0.0 {
                cr = lerp(cr, petalRGB.r, sa)
                cg = lerp(cg, petalRGB.g, sa)
                cb = lerp(cb, petalRGB.b, sa)
            }

            // Layer 3: Foreground floral subject crossing IN FRONT OF vertical letters
            let rawMask = inPhotoY ? (Double(maskBuf[pIdx]) / 255.0) : 0.0
            var fgA = max(fullSceneKeep, smoothstep(0.24, 0.80, rawMask))

            // Rescue vibrant blooms/stems that Vision occasionally misses on ultra-thin detached stems (avoiding right-edge curtain)
            if hasWallRef && inPhotoY && tFromBottom > 0.25 && x < Int(Double(W) * 0.86) && fgA < 0.99 {
                let dWall = hypot(pr - wallRef.r, hypot(pg - wallRef.g, pb - wallRef.b))
                let hsv = rgbToHSV(pr, pg, pb)
                if dWall > 62.0 && hsv.s > 0.34 && hsv.v > 0.22 {
                    let rescue = smoothstep(62.0, 96.0, dWall) * smoothstep(0.34, 0.50, hsv.s)
                    fgA = max(fgA, rescue)
                }
            }

            // Clean trapped wall-colored haze inside small gaps between upper delicate stems/blossoms
            if hasWallRef && tFromBottom > 0.35 && fgA > 0.0 {
                let dWall = hypot(pr - wallRef.r, hypot(pg - wallRef.g, pb - wallRef.b))
                if dWall < 42.0 {
                    let wallFactor = smoothstep(18.0, 42.0, dWall)
                    fgA *= wallFactor
                }
            }

            fgAlphaArr[pIdx] = fgA
            if fgA > 0.0 {
                cr = lerp(cr, pr, fgA)
                cg = lerp(cg, pg, fgA)
                cb = lerp(cb, pb, fgA)
            }

            compBuf[i]     = UInt8(min(255.0, max(0.0, cr.rounded())))
            compBuf[i + 1] = UInt8(min(255.0, max(0.0, cg.rounded())))
            compBuf[i + 2] = UInt8(min(255.0, max(0.0, cb.rounded())))
            compBuf[i + 3] = 255
        }
    }

    // 6. Apply unified vintage magazine CMYK halftone printing across whole poster (including vertical title & HEX header)
    applyUnifiedCMYKHalftone(
        buf: &compBuf,
        fgAlpha: fgAlphaArr,
        textAlpha: txAlphaArr,
        swatchAlpha: hexLayer.swatchMask,
        w: W,
        h: H,
        paper: paper,
        pitch: config.halftonePitch
    )

    // 7. Save PNG
    let outCtx = CGContext(
        data: &compBuf, width: W, height: H,
        bitsPerComponent: 8, bytesPerRow: bpr, space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    guard let outCG = outCtx.makeImage() else {
        throw NSError(domain: "PosterGen", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to make output CGImage"])
    }
    let outURL = baseDir.appendingPathComponent("output/\(item.id).png")
    let rep = NSBitmapImageRep(cgImage: outCG)
    guard let pngData = rep.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "PosterGen", code: 5, userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG"])
    }
    try pngData.write(to: outURL)
    print("  Saved \(outURL.path) [petal=\(petalHexStr), text=\(textRGB.toHex())]")
}

// MARK: - Main

let args = CommandLine.arguments
let scriptDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let configPath = args.count > 1 ? args[1] : scriptDir.appendingPathComponent("flowers.json").path
let configURL = URL(fileURLWithPath: configPath)
let baseDir = configURL.deletingLastPathComponent()

let data = try Data(contentsOf: configURL)
let config = try JSONDecoder().decode(PosterConfig.self, from: data)

let filterId: String? = args.count > 2 ? args[2] : nil

for flower in config.flowers {
    if let fid = filterId, flower.id != fid { continue }
    try renderPoster(item: flower, config: config, baseDir: baseDir)
}
print("Done.")
