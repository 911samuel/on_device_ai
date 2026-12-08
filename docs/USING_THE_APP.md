# Using the app

What every control and every readout means. New to the terminology? Read [`GLOSSARY.md`](GLOSSARY.md) first.

To get it running, see the Quick start in [`../README.md`](../README.md). This page assumes it's already on a
device.

---

## The screen

One screen, one scrolling list. Four controls are always present; the cards below them appear only when they
have something to report.

```text
┌─ On-Device Image Classification ────────────┐  ← a thin progress bar appears
│                                             │    under the title while busy
├─ INPUT ─────────────────────────────────────┤
│   [ image preview ]                         │  always
│   (Grace Hopper) (Labrador)                 │
│   (Cat on snow) (Gallery)                   │
├─ Backend  [ CompiledModel · float32 · … ▾ ] ┤  always
├─ [ Stretch | Centre-crop ]                  ┤  always
├─ [ ▶ Run inference ] [ ⏱ Benchmark 30× ]    ┤  always
├─ ERROR ─────────────────────────────────────┤  when something failed
├─ PREDICTION ────────────────────────────────┤  after a run
├─ LATENCY ───────────────────────────────────┤  after a run
├─ BENCHMARK · 30 runs ───────────────────────┤  after a benchmark
└─ MODEL & RUNTIME ───────────────────────────┘  once a model is loaded
```

### State changes worth knowing

| Action | Effect |
|---|---|
| Change **Backend** | Result, Latency and Benchmark cards clear. The old model is disposed and the new one initialises — controls disable and the progress bar runs. **Model & runtime** updates. |
| Change **Stretch / Centre-crop** | Result and Benchmark clear. No model reload. |
| Change image, or use **Gallery** | Result and Benchmark clear. |
| **Run inference** | Prediction + Latency appear. |
| **Benchmark 30×** | Benchmark card appears, plus a fresh Prediction. |

Cards clear rather than persist so that **a result on screen always belongs to the settings on screen**. There is
no state in which the displayed prediction was produced by a different configuration than the one selected.

---

## INPUT

Three bundled sample photos plus **Gallery** for your own. The preview is letterboxed, so it shows the *whole*
photo — not the square the model actually receives. Use the framing toggle to control that.

## Backend

Six configurations, chosen so each isolates one variable. Defined in
[`../lib/data/backend_registry.dart`](../lib/data/backend_registry.dart).

| Entry | API | Model | Requests | Isolates |
|---|---|---|---|---|
| `CompiledModel · float32 · GPU→CPU` | LiteRT Next | V2 float32 | `{gpu, cpu}` | the default path |
| `CompiledModel · float32 · CPU only` | LiteRT Next | V2 float32 | `{cpu}` | **the GPU**, by removing it |
| `CompiledModel · float32 · NPU→CPU` | LiteRT Next | V2 float32 | `{npu, cpu}` | what an NPU request really does |
| `Interpreter · float32 · XNNPACK` | classic | V2 float32 | CPU + XNNPACK | **the API**, on identical weights |
| `Interpreter · uint8 · XNNPACK` | classic | V1 uint8 | CPU + XNNPACK | quantization |
| `Interpreter · uint8 · no delegate` | classic | V1 uint8 | CPU only | **the delegate**, by removing it |

Read them in pairs — that's the point of the list:

* **GPU→CPU vs CPU only** → the GPU is worth about 2× (4.53–4.90 ms vs 9.54 ms).
* **CompiledModel float32 vs Interpreter float32** → the two APIs are **tied** on this hardware; the difference
  sits inside run-to-run noise.
* **uint8 XNNPACK vs uint8 no delegate** → XNNPACK was **76% slower** here (6.17 vs 3.51 ms). A delegate is not
  automatically a win, and you only learn that because the no-delegate baseline exists.

Two API constraints to know:

* `CompiledModel` is **float32-only**, which is why the quantized model cannot use it at all.
* On the `Interpreter` path, a delegate cannot be shared across isolates in this binding, so the XNNPACK
  configurations block the calling isolate for ~5 ms. The no-delegate configuration uses `IsolateInterpreter`
  and does not.

**The `NPU→CPU` entry fails on a physical iPhone, by design.** See [what looks broken](#what-looks-broken-but-isnt).

## Stretch / Centre-crop

How a non-square photo becomes a square tensor.

| | Keeps | Costs | Use when |
|---|---|---|---|
| **Stretch** (default) | the whole frame | distorts the aspect ratio | the subject fills the frame, or is off-centre |
| **Centre-crop** | the aspect ratio | discards the edges | the subject is centred — the standard ImageNet recipe |

Neither wins everywhere. Measured on the bundled samples: cropping takes `labrador.jpg` from 0.2751 to
**0.5101**, and takes `grace_hopper.jpg` from 0.8035 down to 0.5195 by cropping the uniform out of frame.

Stretch is the default because it matches `tool/reference_predict.py`, so the committed fixture and the
bit-level parity tests describe that path.

## Run inference / Benchmark 30×

**Run inference** does one prediction and shows Prediction + Latency.

**Benchmark 30×** runs the same photo 30 times and reports the distribution. It exists because one measurement
is an anecdote — tap Run inference twice and you get different numbers. It answers three questions a single run
cannot:

1. **Is the first run different?** Always — cold caches, unallocated memory, a GPU driver waking, a CPU still
   ramping its clock. Reported separately as `Cold run`, never averaged in.
2. **What is typical?** The **median**, not the mean. One scheduler interruption moves a mean and leaves a
   median alone.
3. **How bad does it get?** `min / med / mean / p90 / max`. On a physical device the max sits ~1.6–1.8× the
   median; on the Android emulator it was 4–8×, which is how the emulator numbers were identified as noise.

The benchmark uses the framing strategy currently selected, so its timings always describe the configuration on
screen.

---

## Reading the cards

### PREDICTION

Top-1 label, then `X% confidence · class #N` — the index is the line number in the 1,001-entry label file.
Below it, runners-up 2–5 with bars.

A note appears when top-1 is under 50%:

| Note | Condition | Meaning |
|---|---|---|
| *(none)* | top-1 ≥ 0.50 | Decisive. Treat it as the model's answer. |
| **Low confidence** | top-1 < 0.50, clearly ahead of #2 | Plausible answer on a hard or ambiguous image. |
| **Inconclusive** | top-1 < 0.50 **and** the #2 gap < 0.10 | Usually means the subject is not one of the model's classes. |

The 0.50 threshold is the same one `integration_test/on_device_inference_test.dart` uses to decide whether a
reference prediction is decisive enough to assert an exact label match — see
[`../lib/domain/prediction.dart`](../lib/domain/prediction.dart).

### LATENCY

| Row | Means |
|---|---|
| Preprocess | Dart-side decode + fit + normalise. Scales with the **source** photo size. |
| Inference | Around the runtime call as observed from Dart. Includes the FFI hop and, on the async path, an isolate round trip. |
| ↳ native invoke | Only on the `Interpreter` path, where the runtime reports its own figure. Absent elsewhere rather than estimated. |
| Postprocess | Dequantise, sort 1,001 scores, map to labels. |
| Total | The three above. |
| Model init | How long this backend took to load. |

Expect preprocessing to dominate — roughly 15 ms against 3.5–9.5 ms of inference on an A15.

### BENCHMARK · 30 runs

`Cold run`, `Warm median`, then full distributions for inference and total as `min / med / mean / p90 / max`.

### MODEL & RUNTIME

| Row | Means |
|---|---|
| Model / Input / Output / Size | The tensor contract, read out of the `.tflite` file itself. |
| Runtime | Native LiteRT version. Note it differs per platform. |
| API | `CompiledModel` or `Interpreter`. |
| Accelerator | What the runtime **actually kept**. When the request was narrowed it reads `CPU (requested NPU + CPU)`. |
| Device | `On-device · no network`. |

The Accelerator row is the one that matters: LiteRT silently reduces the accelerator set when a device cannot
honour a request, so *requested* and *effective* are tracked separately.

---

## What looks broken but isn't

| Observation | Explanation |
|---|---|
| **`NPU→CPU` shows a red error on a physical iPhone** | Intentional. The startup check compared the Neural Engine against a plain-CPU reference, measured a 4.946% deviation, and refused the backend. Reproducible bit-for-bit across three runs. See [`BENCHMARKS.md`](BENCHMARKS.md). |
| **The same backend loads fine on the simulator** | A simulator has no Neural Engine — Core ML runs on the host Mac and reports 0.0002%. This is why the project insists on physical-device validation. |
| **Your own photos score 10–30%** | The 1,001 ImageNet classes include no `person`, `building`, `road`, `food` or `smartphone`. The model cannot abstain, so it returns the nearest class it knows. See [`FAQ.md`](FAQ.md) A5b. |
| **The first prediction takes 200–900 ms** | Cold start: model load plus Dart warm-up, paid once per session. Warm runs settle around 20 ms. |
| **Latency ~10× the documented figures** | Debug build or simulator. Documented numbers are release builds on a physical iPhone 13 Pro. |
| **Cards disappeared** | A setting changed. Results never outlive the configuration that produced them. |
| **Build fails with `status code 255`** | Usually a full disk. Delete `build/` and check `df -h /`. |
| **`Missing assets/models/*.tflite`** | The weights are not committed. Run `./tool/fetch_models.sh`. |

---

## Choosing test images

High confidence needs three things at once: the subject is one of the 1,001 classes, that class has few
visually similar neighbours, and the photo is shot cleanly.

**Rank candidates instead of guessing:**

```bash
python3 tool/rank_demo_images.py <folder-of-photos>
```

It scores every photo under both framing strategies and reports which to use. On the bundled samples it shows
that `labrador.jpg` only performs well on Centre-crop (0.51 vs 0.28) — not something you would guess.

### Reliable classes

| Category | Examples |
|---|---|
| Fruit & veg | banana, pineapple, lemon, orange, strawberry, pomegranate, bell pepper, broccoli, cauliflower, corn, artichoke |
| Prepared food | pizza, cheeseburger, bagel, pretzel, espresso, ice cream, guacamole |
| Sports balls | soccer ball, basketball, tennis ball, golf ball, baseball, volleyball |
| Distinctive objects | umbrella, teapot, corkscrew, hourglass, candle, padlock, harmonica, acoustic guitar, violin, broom, backpack |
| Tools & appliances | screwdriver, hammer, power drill, dumbbell, toaster, microwave, electric fan, sewing machine |

A banana on a plain background typically clears 90% — unmistakable colour and shape, no competing class.

### Classes whose score splits

Real classes, but the label set contains near-twins, so probability divides even when the model is right:

| Subject | Competing classes |
|---|---|
| a laptop | `laptop` · `notebook` · `monitor` · `screen` · `desk` — five ways to be right; the worst case in the set |
| sunglasses | `sunglasses` **and** `sunglass` |
| a mug | `coffee mug` · `cup` · `measuring cup` · `coffeepot` |
| a bottle | `water bottle` · `pop bottle` · `wine bottle` · `beer bottle` |
| a phone | `cellular telephone` · `iPod` · `hand-held computer` — and the class was trained on pre-2012 handsets |

### Subjects to avoid

People (no `person` class exists), dogs and cats (51 breed-name classes compete — this is why the Labrador
sample scores 0.28–0.51), buildings, roads, cluttered scenes, and screens.

### Shooting rules

1. One object, centred, filling most of the frame — the single biggest factor.
2. Plain background; background objects become competing predictions.
3. Even lighting.
4. If the subject is centred, try **Centre-crop** — it often adds 10–20 points to a 4:3 phone photo.

**Keep a deliberately poor photo too.** Something outside the label set demonstrates the *"Inconclusive"* path,
which is a feature of the app rather than a shortcoming — the model always returns one of its 1,001 classes and
has no way to say "I don't know".
