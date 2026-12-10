# PixelCNN-demo

A class-conditional **Gated PixelCNN** (van den Oord et al., *Conditional Image Generation with
PixelCNN Decoders*, NeurIPS 2016) trained on binarized MNIST. The demo runs the model in the
browser. Its first three tabs follow the talk:

1. **Sampling.** Pick a class y and watch the image fill in, one network evaluation per pixel (784
   in all). You can also adjust the temperature and sample one of every digit.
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
3. **Deciding the class.** The question of the talk: when the model draws a digit with no class,
   at which row does it decide which digit it is drawing? Three views.
   *One sample* draws a digit with class *none* while ten bars show the model's own belief
   p(y | pixels so far): the same network, run with each of the ten labels, scores the pixels drawn so
   far, and p(y | x<ᵢ) ∝ p(x<ᵢ | y) with a uniform prior (as in `experiments/commit_row/posterior.py`).
   The class models only score, they never draw. When the digit is done, r* marks the first row after
   which the final class stays at or above τ = 0.9. Eleven networks run per pixel, so a digit takes about 10 s.
   *The experiment* replays the commit-row runs (`experiments/commit_row`): the model sees only the
   top r rows of a seed and finishes the drawing 32 times with no class, a CNN classifier labels the
   completions, and A_r is the fraction that agree with its call c* on the whole seed. Pick one of four
   seeds and drag *rows given* (or *Play r*) to see 8 of the completions, the histogram of all 32
   labels, and that seed's A_r curve next to the model's posterior p(c* | top r rows).
   *Results* draws A_r over all 50 seeds with a 95% bootstrap band, the posterior curve, and the r*
   of every seed with its median. Seeds are MNIST test digits; a toggle switches to the model's own
   samples. The data are `bundle/commit_row/test.json` and `main.json`, which `build_site.py`
   copies from `experiments/commit_row/report/commit_row/<set>/demo.json`.

The other four tabs are extras for questions. They are not numbered in the tab bar.

- **Masked convolution.** One test digit goes through the original PixelCNN (one stack of masked
  convolutions) and through the Gated PixelCNN. The tab draws the input, the kernels at pixel xᵢ
  (mask A / B, or the vertical and horizontal stacks), the receptive field of xᵢ and the output.
  *Training* feeds in the true digit, and one pass gives all 784 conditionals and the loss.
  *Generation* needs one pass per pixel, and each sample is fed back in. The original PixelCNN
  never reaches a wedge of earlier pixels (the blind spot). *Flip every blind-spot pixel* changes
  them in the input: the output at xᵢ stays exactly the same while the outputs around it change.
  The field and kernels come from the architecture alone. The outputs come from both trained models.
- **No leak.** Why that sideways hop does not let xᵢ see its own future. Three grids over one test
  digit: what the vertical-stack feature at (r−1, c) depends on (only rows above xᵢ), what the one
  at (r, c) depends on (xᵢ and the rest of its row too), and xᵢ's whole receptive field. The
  horizontal stack only ever reads the first: `shift_down` hands it v from the row above, so
  row r's information enters the vertical stack but leaves it only into later rows. Switch
  `shift_down` off and the right grid takes in xᵢ itself and every pixel right of it. Below, the
  trained weights run both ways on the real digit: flip xᵢ (or xᵢ and every later pixel) and
  p(xᵢ = 1) changes by exactly 0 with the shift, and by a lot without it.
- **Inpainting.** Keep the top half of a test digit and the model completes the bottom half. Keep
  the bottom half instead and the model fails, because it can only condition on the past. The
  −log p of the kept half shows the difference. Drag the dashed line (or focus an image and use
  the arrow keys) to choose how many rows the model is given.
- **Kernels in code.** For each layer, every learned tensor as `model.py` builds it: the module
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

The *Masked convolution* tab also needs the original PixelCNN for comparison: the same size, head and class conditioning,
but one stack of masked convolutions (7×7 mask A, then 3×3 mask B) instead of the two gated stacks.
It is written to `runs/masked/`:

```bash
uv run python -m pixelcnn_demo.train --arch masked --epochs 15
```

Without it, that tab shows the PixelCNN's receptive field and kernels but no outputs. A smoke test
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
- **Receptive fields:** the receptive fields drawn in *Masked convolution* match the nonzero input gradients of
  real PyTorch models, for both architectures.
- **Original PixelCNN** (if `runs/masked` exists; pick another run with `--masked-run`): logits and
  sampling as above. It also flips every pixel in the blind spot of (12, 14). That pixel's logit
  must not move in PyTorch, and in JS it must not change by a single bit.
- **Kernels:** the W[o, ci] slices shown in *Kernels in code* equal PyTorch's weight tensors exactly
  (weight * mask for the masked convolutions).
- **Hop paths:** the per-pixel layer counts drawn in *Blind spot* reproduce the receptive fields above at
  every depth, and each drawn path runs from xᵢ to its pixel one layer per hop. Its unrolled view
  runs the same graph forward from one pixel and backward from xᵢ, and both directions match the
  receptive fields too.
- **Footprint vs reach:** one layer's footprint composed L times equals the PixelCNN's torch
  receptive field exactly. For the Gated PixelCNN it predicts the PixelCNN's blind spot (it reaches
  none of those pixels), while the torch field fills it.
- **No shift** (*No leak*): with `shift_down` patched out of `model.py`, PyTorch's logits match the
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

Then open http://localhost:8000. You can link straight to a tab with `?tab=sample` (the default), `?tab=spot`,
`?tab=commit`, `?tab=blind` (masked convolution), `?tab=shift`, `?tab=inpaint` or `?tab=kernels`. The bundle is about 2 MB of float16 weights plus 30 test images. To publish,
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

The tabs follow the five points of the talk. Open the page with `?tab=sample` and keep the browser warm:
press *Sample* once on *Deciding the class* before you start, because the first sample runs slower.

| Time | Point | Tab | Do | Say |
| --- | --- | --- | --- | --- |
| 0:00–0:40 | 1 · Autoregressive generation | Sampling | Sample a 7 at *slow*, then *All digits*. | The model writes the image one pixel at a time, in raster order. Each pixel is a coin flip whose odds depend on every pixel above and to the left: 784 network passes, one after another. y enters every layer as a bias. |
| 0:40–1:30 | 2 · Gated PixelCNN | Blind spot | Press *Play 1 → 12*. Hover a red pixel two rows up, five columns right. | Stacked masked convolutions never see this wedge, however deep: a hop that moves right also moves up. The Gated PixelCNN splits the network into a vertical stack (everything above) and a horizontal stack (the row so far). The vertical stack also reads sideways, shifted down one row so it stays in the past, and the wedge is gone. |
| 1:30–2:10 | 3 · The question | Deciding the class → *One sample* | Press *Sample* (fast, about 10 s). Point at the bars while they move. | Now no class is given. Somewhere along the way the model has to decide which digit it is drawing. The bars are its own belief, from the same network run with each label. Early on any digit is possible; then one class takes over. When does that happen? |
| 2:10–2:50 | 4 · The experiment | *The experiment* | Seed *3* opens at r = 4. Press *Play r*. | We freeze the top r rows of a real digit and let the model finish it 32 times, without telling it the label. A classifier labels each completion. A_r is how many agree with the original. At r = 4 the completions are almost any digit, from r = 6 to 12 about half are 3s, and at r = 14 all 32 are. |
| 2:50–3:30 | 5 · Results | *Results* | Point at the orange curve, then the histogram. Toggle *model's own samples*. | Over 50 test digits the class locks in around rows 12–16 (median r* = 16), about half way down the strokes, and fast: within about 4 rows. The model's own posterior says the same, 4 rows earlier (median 12). The model's own samples lock in later (median 20). |

If the live sample in point 3 ends ambiguous ("never reached 0.9"), say so: that happens with some of
the model's own samples, and it is the same effect as the later lock-in in point 5. Press *Sample* again
if there is time. The other tabs (*Masked convolution*, *No leak*, *Inpainting*, *Kernels in code*) are
for questions. If someone asks why the vertical stack, which reads the current row, does not leak, open
*No leak*: hover the digit's own row, then *shift_down off*. Its feature at (r, c) does see xᵢ and the
pixels right of it, but the horizontal stack reads it only one row later. Without the shift, flipping
xᵢ alone moves p(xᵢ = 1) from about 0 to about 0.4.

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
