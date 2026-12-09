# flower-posters

Native macOS Swift CLI that turns botanical photographs into vintage CMYK halftone exhibition posters using **Vision**, **CoreGraphics**, and **CoreText**.

<table>
  <tr>
    <td><img src="samples/01_mimosa.jpg" alt="Mimosa poster sample" width="240" /></td>
    <td><img src="samples/03_poppy.jpg" alt="Poppy poster sample" width="240" /></td>
    <td><img src="samples/07_lilac.jpg" alt="Lilac poster sample" width="240" /></td>
  </tr>
</table>

## Pipeline

1. **Subject segmentation:** Uses Apple's `Vision` framework (`VNGenerateForegroundInstanceMaskRequest`) to isolate the flower specimen from `photos/`.
2. **Vertical typography & swatch header:** Lays out rotated display lettering via `CoreText` and `CoreGraphics`, paired with per-specimen HEX palette swatches from `flowers.json`.
3. **Unified CMYK halftone screen:** Applies a magazine-style CMYK halftone dot screen across the specimen, paper grain, typography, and header swatch in a single pass.

## Usage (macOS)

```bash
swiftc -O generate_posters.swift -o generate_posters
mkdir -p output
./generate_posters flowers.json
```

Render a single poster by ID:

```bash
./generate_posters flowers.json 01_mimosa
```

## Configuration (`flowers.json`)

- `width`, `height`: Output canvas dimensions (default `720 x 4096`).
- `paperHex`: Warm paper base color.
- `halftonePitch`: CMYK screen dot pitch in pixels.
- `flowers[]`: Per-poster `id`, `name`, `photo`, `petalHex`, `textColorHex`, framing (`zoom`, `offsetX`, `offsetY`), and typography fade stops.

## License

[MIT](LICENSE)
