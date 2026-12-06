# PixelCNN-demo

A class-conditional **Gated PixelCNN** (van den Oord et al., *Conditional Image Generation with
PixelCNN Decoders*, NeurIPS 2016) trained on binarized MNIST. The demo runs the model in the
browser. It has six tabs:

1. **Masked convolution.** One test digit goes through the original PixelCNN (one stack of masked
   convolutions) and through the Gated PixelCNN. The tab draws the input, the kernels at pixel xᵢ
   (mask A / B, or the vertical and horizontal stacks), the receptive field of xᵢ and the output.
   *Training* feeds in the true digit, and one pass gives all 784 conditionals and the loss.
   *Generation* needs one pass per pixel, and each sample is fed back in. The original PixelCNN
   never reaches a wedge of earlier pixels (the blind spot). *Flip every blind-spot pixel* changes
   them in the input: the output at xᵢ stays exactly the same while the outputs around it change.
   The field and kernels come from the architecture alone. The outputs come from both trained models.
2. **Blind spot.** How the blind spot forms and how the Gated PixelCNN removes it, drawn as vector
   grids with no model needed. Each earlier pixel shows the fewest layers through which it reaches xᵢ.
   One layer moves information by one kernel tap, and in the PixelCNN a tap that moves right also
   moves up. So the numbers stop at a 45° staircase and the wedge above-right of it never gets one.
   In the Gated PixelCNN the vertical stack also moves sideways on its own row (it is shifted down
   one row, so this never reaches xᵢ's future), and every earlier pixel gets a number. Hover a pixel
   to draw one shortest path in both models at once. *Play* adds layers one at a time.
   Below the grids, the hovered pixel is unrolled layer by layer, one small grid per layer, with
   rows for PixelCNN, Gated v and Gated h. Colour marks where that pixel's information is after
   each layer, grey marks the nodes that still feed xᵢ, and orange marks both. For a blind pixel
   the PixelCNN's colour moves only down and right, reaches xᵢ's row to the right of xᵢ, and never
   touches the grey in any layer. No single layer causes the blind spot: every layer has the same
   hops. In Gated the two meet in every layer. The one hop that makes the difference, the vertical
   stack reading its right neighbour on its own row, is the orange arrow in the glyph.
   The *Footprint vs reach* view answers a different question: per layer both models read
   almost the same cells (Gated's footprint is one row taller, not wider), so why does only one
   have a blind spot? For each model it composes one layer's footprint L times, as if there were
   a single feature map, next to the real receptive field. For the PixelCNN the two are identical
   cell for cell. For the Gated PixelCNN the composition predicts the same 45° wedge, and the
   real network fills it (orange): the vertical stack's sideways hop never shows in the footprint,
   because v reaches h only after `shift_down`.
3. **No leak.** Why that sideways hop does not let xᵢ see its own future. Three grids over one test
   digit: what the vertical-stack feature at (r−1, c) depends on (only rows above xᵢ), what the one
   at (r, c) depends on (xᵢ and the rest of its row too), and xᵢ's whole receptive field. The
   horizontal stack only ever reads the first: `shift_down` hands it v from the row above, so
   row r's information enters the vertical stack but leaves it only into later rows. Switch
   `shift_down` off and the right grid takes in xᵢ itself and every pixel right of it. Below, the
   trained weights run both ways on the real digit: flip xᵢ (or xᵢ and every later pixel) and
   p(xᵢ = 1) changes by exactly 0 with the shift, and by a lot without it.
4. **Sampling.** Pick a class y and watch the image fill in, one network evaluation per pixel (784
   in all). You can also adjust the temperature and sample one of every digit.
5. **Inpainting.** Keep the top half of a test digit and the model completes the bottom half. Keep
   the bottom half instead and the model fails, because it can only condition on the past. The
   −log p of the kept half shows the difference. Drag the dashed line (or focus an image and use
   the arrow keys) to choose how many rows the model is given.
6. **Kernels in code.** For each layer, every learned tensor as `model.py` builds it: the module
   and its constructor call, the weight shape, the `F.pad` offsets, where the kernel sits relative
   to the output pixel, and the trained values. The Gated PixelCNN is split into its parts:
   vertical stack `v`, `shift_down` + `v2h`, horizontal stack `h`, `h_out` and the two class
   embeddings. It has no masks: each kernel is a plain rectangle (4×7 and 1×3 in layer 1, 2×3 and
   1×2 after it), placed by padding so it cannot reach a later pixel. The original PixelCNN stores
   full 7×7 and 3×3 kernels and multiplies them by mask A/B, so 25 of 49 and 4 of 9 taps are
   always 0. Click any output channel to read its kernel's numbers.

## Setup

```bash
uv sync
```

This installs the CUDA 12.8 build of PyTorch on Windows/Linux (see `[tool.uv.sources]` in
`pyproject.toml`).

## 1. Train (run it yourself, in a terminal)

```bash
uv run python -m pixelcnn_demo.train
```

The defaults are 12 gated layers × 64 channels, a 7×7 first layer and 3×3 after it, 30 epochs,
Adam at 1e-3 with cosine decay, and bf16 autocast on CUDA. With probability 0.1 a training image is
given the "no class" label, so the same network also samples unconditionally. The run is written to
`runs/gated/`: `model.pt`, `history.json` and `samples.png`. The checkpoint is saved after every
epoch, so you can stop the run and continue later with `--resume`. Useful flags:

```bash
uv run python -m pixelcnn_demo.train --epochs 40 --figures          # samples.png after every epoch
uv run python -m pixelcnn_demo.train --resume                        # continue an interrupted run
uv run python -m pixelcnn_demo.train --out runs/smoke --channels 32 --layers 8 --head 64 --epochs 1 --max-steps 300 --force
```

The last command is a smoke test of about 30 s.

Tab 1 also needs the original PixelCNN for comparison: the same size, head and class conditioning,
but one stack of masked convolutions (7×7 mask A, then 3×3 mask B) instead of the two gated stacks.
It is written to `runs/masked/`:

```bash
uv run python -m pixelcnn_demo.train --arch masked --epochs 15
```

Without it, tab 1 shows the PixelCNN's receptive field and kernels but no outputs. A smoke test
(about 20 s): `--arch masked --out runs/smoke_masked --epochs 1 --max-steps 300 --force`. Each epoch prints the test NLL in nats per image
and in bits/dim, both with the true class and with no class.

## 2. Check the browser engine against PyTorch

```bash
uv run python scripts/check_js.py
```

This needs `node` on PATH and runs these checks:

- **Logits:** the JS logits match a PyTorch forward pass (same float16 weights, tolerance 2e-3).
- **Sampling:** JS sampling (incremental, one step per pixel) gives the same image as PyTorch's
  naive sampler (784 full forward passes) when both use the same random numbers.
- **Receptive fields:** the receptive fields drawn in tab 1 match the nonzero input gradients of
  real PyTorch models, for both architectures.
- **Original PixelCNN** (if `runs/masked` exists; pick another run with `--masked-run`): logits and
  sampling as above. It also flips every pixel in the blind spot of (12, 14). That pixel's logit
  must not move in PyTorch, and in JS it must not change by a single bit.
- **Kernels:** the W[o, ci] slices shown in tab 6 equal PyTorch's weight tensors exactly
  (weight * mask for the masked convolutions).
- **Hop paths:** the per-pixel layer counts drawn in tab 2 reproduce the receptive fields above at
  every depth, and each drawn path runs from xᵢ to its pixel one layer per hop. Its unrolled view
  runs the same graph forward from one pixel and backward from xᵢ, and both directions match the
  receptive fields too.
- **Footprint vs reach:** one layer's footprint composed L times equals the PixelCNN's torch
  receptive field exactly. For the Gated PixelCNN it predicts the PixelCNN's blind spot (it reaches
  none of those pixels), while the torch field fills it.
- **No shift** (tab 3): with `shift_down` patched out of `model.py`, PyTorch's logits match the
  JS full forward pass with the shift off, and its receptive fields match the ones drawn. Flipping
  xᵢ itself then moves xᵢ's logit (by the same amount in both), while with the shift it moves by
  exactly 0.

The PyTorch side of the sampling check runs 784 full forward passes per sample on the CPU, so
the whole script takes a few minutes.

## 3. Build and preview the site

```bash
uv run python scripts/build_site.py
```

```bash
uv run python -m http.server -d docs
```

Then open http://localhost:8000. You can link straight to a tab with `?tab=blind` (tab 1), `?tab=spot`,
`?tab=shift`, `?tab=sample`, `?tab=inpaint` or `?tab=kernels`. The bundle is about 2 MB of float16 weights plus 30 test images. To publish,
commit `docs/` and set **Settings → Pages → Source** to `main` / `/docs`.

## Notebook

```bash
uv run jupyter lab main.ipynb
```

The notebook contains the same demo as an anywidget (`PixelCNNDemo.from_run("runs/gated")`), the
training curves, samples drawn in PyTorch, and the blind spot computed from gradients. The widget
carries the model weights, so clear the outputs before you commit the notebook.

## How the browser runs it

`pixelcnn_demo/static/pixelcnn_demo.js` is plain JS with no framework and no build step. It
evaluates the network incrementally in raster order:

- **Vertical stack:** row r depends only on rows ≤ r, so it is computed once, as soon as that row
  is finished.
- **Horizontal stack:** at (r, c) it depends only on earlier pixels and on features to its left that
  are already cached, so each pixel needs one step through every layer.

The result is exactly what 784 full forward passes would give (check 2 above verifies this). A full
sample takes about 1 s on a laptop.

## Differences from the paper

- **Binary pixels:** each conditional is one Bernoulli logit, not a 256-way softmax.
- **One channel:** there is no R→G→B ordering inside a pixel.
- **Class conditioning:** a one-hot vector, i.e. one learned bias per class and gate (eq. 4).
  An extra "no class" index makes the model unconditional.

## Presenting it (about 3.5 minutes)

| Time | Tab | Do | Say |
| --- | --- | --- | --- |
| 0:00–0:50 | Masked convolution | *PixelCNN*, *Training*: point at the 7×7 mask A, press *Flip every blind-spot pixel*. Then *Generation* for a few seconds. | Training feeds in the true digit: one pass, 784 conditionals. The masks keep xᵢ from seeing itself or later pixels. The red wedge comes earlier, yet flipping all of it leaves xᵢ's output exactly the same. Generation needs 784 passes, one per pixel, each sample fed back in. |
| 0:50–1:30 | Blind spot | Press *Play 1 → 12*. Hover a red pixel two rows up, five columns right, and point at the unrolled rows below. | Each layer is one hop of the kernel, and in the PixelCNN a hop moves right only while it moves up, so the numbers stop at the staircase. Unrolled, that pixel's information drifts down and right and never meets what feeds xᵢ, in any layer. The Gated vertical stack also reads its right neighbour (the orange hop), shifted down one row so it stays in the past, and the same pixel arrives in five layers. |
| 1:30–2:30 | Sampling | Sample a 7 at *slow*, then *All digits*, then *none*. Move the temperature. | Each pixel needs its own pass, 784 one after another. Training needs one pass, because the real image supplies every x<ᵢ at once. y enters every gate as a bias. |
| 2:30–3:30 | Inpainting | Keep the top half and complete it two or three times. Then *keep bottom half*. | The model can only condition on the past. With the top missing, it generates the top blind and the halves do not fit. The −log p of the kept half jumps. |

If someone asks why the vertical stack, which reads the current row, does not leak (spare
time or Q&A), open *No leak*: hover the digit's own row, then *shift_down off*. Its feature at
(r, c) does see xᵢ and the pixels right of it, but the horizontal stack reads it only one row
later. Without the shift, flipping xᵢ alone moves p(xᵢ = 1) from about 0 to about 0.4.

## Layout

| Path | What |
| --- | --- |
| `pixelcnn_demo/model.py` | `CausalConv`, `GatedLayer`, `GatedPixelCNN`; `MaskedConv`, `MaskedPixelCNN` (original PixelCNN, tab 1); `OriginalPixelCNN` (receptive-field checks) |
| `pixelcnn_demo/data.py` | binarized MNIST (train resampled, test one fixed draw) |
| `pixelcnn_demo/train.py` | training CLI |
| `pixelcnn_demo/export.py` | model bundle (`manifest.json` + `weights.bin` + test images) |
| `pixelcnn_demo/widget.py`, `pixelcnn_demo/static/` | anywidget and the single JS/CSS front end |
| `site/index.html`, `scripts/build_site.py` | standalone page and its builder (→ `docs/`) |
| `scripts/check_js.py`, `scripts/check_js.mjs` | JS-vs-PyTorch checks |
