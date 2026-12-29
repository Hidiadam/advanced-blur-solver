// citool.swift — Minimal macOS Core Text batch renderer for Menlo-Bold glyphs.
// Compile: swiftc -O citool.swift -o citool
import Foundation
import CoreGraphics
import CoreText

let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

func renderText(_ text: String, _ px: Double, _ x: Double, _ base: Double,
                _ W: Int, _ H: Int, ox: Int, oy: Int) -> CGImage {
    let ctx = CGContext(
        data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0,
        space: srgb, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.setFillColor(CGColor(colorSpace: srgb, components: [13/255, 10/255, 19/255, 1])!)
    ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))
    ctx.setShouldAntialias(true)
    ctx.setShouldSmoothFonts(false)
    ctx.setAllowsFontSubpixelPositioning(true)
    ctx.setShouldSubpixelPositionFonts(true)
    ctx.setAllowsFontSubpixelQuantization(true)

    let font = CTFontCreateWithName("Menlo-Bold" as CFString, px, nil)
    let fg = CGColor(colorSpace: srgb, components: [1, 1, 1, 1])!
    let attr: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): fg
    ]
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attr))
    ctx.textPosition = CGPoint(x: x - Double(ox), y: Double(H) - (base - Double(oy)))
    CTLineDraw(line, ctx)
    return ctx.makeImage()!
}

func rgbBytes(_ img: CGImage) -> [UInt8] {
    let w = img.width, h = img.height
    var buf = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(
        data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
        space: srgb, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    var out = [UInt8]()
    out.reserveCapacity(w * h * 3)
    for i in 0..<(w * h) {
        out.append(buf[4 * i])
        out.append(buf[4 * i + 1])
        out.append(buf[4 * i + 2])
    }
    return out
}

let a = CommandLine.arguments
guard a.count == 11, a[1] == "render_batch" else {
    fputs("usage: citool render_batch <list.txt> <fontPx> <x> <baseY> <ox> <oy> <W> <H> <out.raw>\n", stderr)
    exit(1)
}
let lines = try! String(contentsOfFile: a[2], encoding: .utf8).split(separator: "\n").map(String.init)
let px = Double(a[3])!, x = Double(a[4])!, base = Double(a[5])!
let ox = Int(a[6])!, oy = Int(a[7])!, W = Int(a[8])!, H = Int(a[9])!

var data = Data()
data.reserveCapacity(lines.count * W * H * 3)
for text in lines {
    let img = renderText(text, px, x, base, W, H, ox: ox, oy: oy)
    data.append(contentsOf: rgbBytes(img))
}
try! data.write(to: URL(fileURLWithPath: a[10]))
