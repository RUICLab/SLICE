# SLICE: Portable Intermittent Neural Inference with Application-Controlled Persistence

SLICE is a portable int8 neural-network inference framework for microcontrollers. It runs well on steady power, and it can also keep its progress through power failures on energy-harvesting, battery-free nodes.

Most intermittent inference frameworks (SONIC, TAILS, HAWAII, Lupe) build persistence into every kernel or into the generated code. Because of that they write NVM all the time, whether or not power fails. SLICE is built on one observation:

> **A stop point and a recovery point need not coincide.**

SLICE therefore keeps three decisions apart:

| Decision | Who makes it in SLICE |
|---|---|
| **Where** computation can stop | The engine exposes a coherent boundary after every work unit |
| **What** must be preserved there | The live state, worked out from the cursor and the dataflow (`nn_live()`) |
| **When** it is preserved | The application calls `ckpt_save()` whenever its own policy decides |

The kernels never write NVM. They only compute. To make an inference intermittent you add one save and one restore call, and you do not rewrite any kernel. The same engine also runs ordinary, uninterrupted inference.

---

## Highlights

- **Efficient resumable engine.** int8 weights and activations with int32 accumulation, static model deployment (no model parsing and no dynamic allocation on the device), and hardware-accelerated dot products (MSP430 LEA, Arm Cortex-M4 SIMD/DSP). A call to `nn_step(ctx, n)` runs at most `n` work units and returns at a coherent boundary.
- **Dataflow-defined live state.** Output-stationary (OS) and input-stationary (IS) builds. The dataflow sets the work unit, which trades checkpoint granularity against checkpoint size.
- **Application-controlled persistence.** A separate save/restore library with an alternating two-slot commit protocol (payload first, header last, CRC-32). If a save is interrupted, the previous committed record is still there.
- **Portable.** To support a new MCU you provide an NVM backend and, if you want, accelerated kernels. The exporter, engine, checkpoint library and application interface stay the same. It is demonstrated on an **FRAM-based TI MSP430FR5994** and an **MRAM-based Ambiq Apollo4**.

---

## How it works

```
Host (offline, once per model)                       Device (MCU, intermittent supply)
───────────────────────────────                      ─────────────────────────────────
Python model ─► int8 quantize ─► .tflite             Application (e.g., camera)
                                   │                   │  work budget n (policy)
                                   ▼                   ▼
                     SLICE exporter                  Resumable engine: nn_step(ctx, n)
                  (parse · pack · plan)                cursor = (layer, unit); every unit
                                   │                   boundary is a stop point
                                   ▼                   │
             model.c / model.h (constant C arrays)     ├─ ckpt_save()  ─► NVM slot A / B
             • int8 (or packed 2–7 b) weights, biases  │   (live state only, on request)
             • requantization multipliers / shifts     │
             • k_layers[], buffer plan, NN_LIVE_MAX    └─ ckpt_restore() on reboot
                                   │                       (newest valid slot, cursor + CRC check)
                                   ▼
                C compiler + SLICE runtime + app ─► firmware
```

### Terminology

- **Unit:** a piece of work that finishes before the engine exposes a coherent boundary.
- **Stop point:** such a boundary in the working (SRAM) state. Reaching one never triggers persistence by itself.
- **Recovery point:** a stop point whose live state has been committed to NVM.
- **Live state `L(p)`** at cursor `p = (layer, unit)`: the inputs still needed, the completed outputs, and any unfinished accumulators. Resuming from `p` and `L(p)` gives the same output as an uninterrupted run.

### Dataflows

| | Output-stationary (OS) | Input-stationary (IS) |
|---|---|---|
| One unit | one complete output element | one input pixel across its channels |
| Open partial sums at a boundary | none | a band of `k_h` output rows |
| LeNet stop points | 8,094 | 2,318 |

Dense layers compute one neuron per unit in both dataflows. Residual tensors stay live until their last consumer.

---

## Usage

### 1. Export a model (host)

The exporter reads a **quantized TensorFlow Lite model** (`.tflite`) and emits constant C arrays (`model.c` / `model.h`). These hold the weights, biases, fixed-point requantization parameters, typed layer descriptors (`k_layers[]`), a static activation-buffer plan, and `NN_LIVE_MAX`, which bounds the checkpoint payload. The exporter also checks arithmetic bounds and rejects configurations that could overflow int32 sums or requantization.

### 2. Run an intermittent inference loop (device)

```c
nn_ctx_t ctx;                                   // cursor + buffers
ckpt_init();                                    // scan both NVM slots
if (ckpt_restore(&ctx) != NN_RESTORED)
    nn_begin(&ctx, input);                      // else: new job
int rc;
while ((rc = nn_step(&ctx, pp_chunk_units()))   // <= n work units
       == NN_MORE)
    if (pp_should_checkpoint())                 // app policy
        ckpt_save(&ctx);                        // live state -> NVM
if (rc == NN_DONE) {                            // job complete
    emit(nn_argmax(&ctx));
    ckpt_clear();                               // retire the record
}
```

Persistence writes happen only when the application asks for them: a save requested by its policy, retiring the record at the end of the job, and invalidating a rejected record on restore. The policy (`pp_chunk_units()`, `pp_should_checkpoint()`) belongs to you. It can be driven by voltage, elapsed time or an application event. The camera prototype uses a BISen-style voltage policy.

### Core API

| Call | Purpose |
|---|---|
| `nn_begin(ctx, input)` | Start a new inference job (on the Apollo4 it also selects and caches each layer's kernel) |
| `nn_step(ctx, n)` | Run at most `n` units. Returns `NN_MORE` at a coherent boundary or `NN_DONE` at completion |
| `nn_live()` | Work out the live inputs, completed outputs and open accumulators at the current cursor |
| `nn_argmax(ctx)` | Read the predicted class |
| `ckpt_init()` | Initialize and scan the two NVM slots |
| `ckpt_save(ctx)` | Write the live state at the current boundary into the alternate slot |
| `ckpt_restore(ctx)` | Restore the newest valid record (returns `NN_RESTORED`), falling back to the older one |
| `ckpt_clear()` | Retire the record of a finished job |

### Supported operators

- Convolution with square or rectangular kernels, padding and stride
- Depthwise and pointwise convolution
- Non-overlapping average pooling and 2×2 max pooling
- Dense layers with optional fused ReLU
- Element-wise residual addition (non-sequential models such as ResNet-8)

Activations are per-tensor int8 with arbitrary zero points. Weights have a zero point of zero and per-tensor or per-output-channel scales. Biases and accumulation are int32.

---

## Checkpoint format and guarantees

- **Two alternating slots.** A save writes the payload first, then a 16 B header (magic, sequence number, cursor, CRC-32 over the payload). Each slot is sized `S_max = 16 + max_p S(p)` over all supported boundaries.
- **Optional lossless packing** stores the touched partial sums at widths derived from offline bounds. A value outside its admitted range makes the save fail; it is never truncated.
- **Restore** validates the saved cursor, derives every span length from it, checks the CRC and picks the newest valid sequence. On the MSP430 builds, configuration-dependent CRC seeding also rejects records written by a different model or build.
- **FRAM backend.** Only 16-bit writes are atomic, so the backend revokes the reused slot's commit token, writes and reads back the payload, header and envelope, then publishes the slot by writing the token last.
- **MRAM backend.** Correctness assumes failure-atomic programming of the 16-byte commit header.
- **Replay bound.** If at most `K` units run past a valid committed record, a failure replays at most `K` units plus the interrupted one.
- **Energy reserve.** The application must keep enough energy to finish a save: `½·C·(V_stop² − V_BO²) ≥ E_detect+work+save + E_margin`.

---

## Porting to a new MCU

The NVM backend is the only persistence code that depends on the platform. A port needs:

1. An **NVM backend** (init, read, write) that meets the commit contract above. In the evaluated builds, the MRAM backend is about 70 lines of C. The FRAM read/write primitives are about 100 lines, plus FRAM-specific verification and commit logic.
2. **Optionally**, accelerated dot-product kernels. Bias, requantization and clamping stay on the CPU. Accelerator scratch space is rebuilt, never checkpointed.

| Platform | NVM | Acceleration |
|---|---|---|
| TI MSP430FR5994 (16 MHz, 256 KB FRAM, 8 KB SRAM) | FRAM | LEA vector accelerator (+ TI DSPLib, DMA) |
| Ambiq Apollo4 Plus (192 MHz, Arm Cortex-M4) | MRAM | SIMD lanes / paired DSP MACs |

---

## Results (from the paper)

### Latency on the MSP430FR5994 (constant power, ms; complete frameworks with intermittent support built in)

| Model | Weights | **SLICE** | Lupe | HAWAII | TAILS | TFLM (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| LeNet | 61,470 | **322.22** | 372.47 | 393.36 | 1,245.5 | 4,598.3 |
| VGG-style, D = 64 | 71,176 | **2,264.92** | 3,237.37 | 3,868.22 | no fit | 13,341.90 |
| VGG-style, D = 110 | 164,924 | **3,491.05** | no fit | no fit | no fit | no fit |
| DS-CNN (KWS) | 22,016 | **4,194.55** | 19,194.47 | n/a | n/a | 30,421.49 |
| ResNet-8 | 77,360 | **20,002.57** | no fit | no fit | no fit | no fit |

- **1.16–4.58×** faster than Lupe's default checkpoint-enabled build, **1.22–1.71×** faster than HAWAII, and **5.9–14.3×** faster than a CPU-based TFLM port.
- On the **Apollo4**, SLICE's engine is **1.58×** faster than TFLM with CMSIS-NN kernels on LeNet (9.62 ms vs. 15.16 ms median).

### Model capacity (256 KB FRAM)

SLICE fits a **164,924-weight** CNN. That is up to **2.4×** the largest model of the evaluated intermittent frameworks and **11%** more than TFLM. It is the only evaluated intermittent framework that fits **ResNet-8** at `-O2`.

### NVM writes (host harness, 100 inferences, one unwarned failure each)

| System | cnn6 writes | ×SLICE | cnn8 writes | ×SLICE |
|---|---:|---:|---:|---:|
| **SLICE** (activations in SRAM, 1 checkpoint) | 78.1 K | 1 | 0.40 M | 1 |
| SLICE, activations in FRAM | 666 K | 8.5 | 4.20 M | 10.6 |
| TFLM+SunSift | 310 K | 4.0 | 1.90 M | 4.8 |
| Lupe | 6.9 M | 88 | 46 M | 116 |
| TAILS | 25.1 M | 322 | 327 M | 824 |
| HAWAII | 47.6 M | 610 | 846 M | 2,132 |
| SONIC | 96.7 M | 1,239 | 1,353 M | 3,409 |

- With one checkpoint per inference, SLICE repeats 25% of the work on average. With three checkpoints, that drops to 12.5% while it still writes 30–44× fewer words than Lupe.
- With a **warned save** at each failure, SLICE repeats almost no work (≤ 0.3%) and still writes 16–19× fewer words than Lupe, even at eight failures per inference.
- **Endurance.** On cnn8, the most-written NVM word is written only 3 times per inference by SLICE, against 6.4×10⁴ (Lupe) to 5.8×10⁶ (SONIC). On a memory rated for 10⁵ cycles, such as the Apollo4's MRAM, SLICE's projected lifetime is about 3.3×10⁴ inferences with two slots. The continuously persisting baselines would exceed that rating within one or two inferences.

### Save and restore cost

- **Apollo4:** median save 1.15 ms (OS) / 2.60 ms (IS); median restore 0.15 / 0.32 ms. Save time scales with the live state, not with the model size.
- **MSP430FR5994:** one LeNet save takes 7.76 ms (2.4% of an inference).

### Correctness and recovery

- Bit-exact against the TFLite reference on all 10,000 MNIST (LeNet, both dataflows), Fashion-MNIST and CIFAR-10 (ResNet-8) test images, and on 120 DS-CNN feature inputs.
- Save → wipe → restore → complete from **every** stop point, including 114,773 for ResNet-8 and 72,077 for DS-CNN. Every restore was exact.
- Apollo4 debugger-reset campaigns, many of them landing inside the save window, produced no wrong output.

### Camera prototype under real power failures

An Apollo4 Plus with a 32×32 phototransistor camera runs from a 10 mF capacitor fed by a replayed harvesting profile. It saves a partially acquired frame, survives **two physical brownouts**, and correctly classifies the digit. All of the persistence glue in this firmware is one 71-line C file.

---

## Related projects

- **BISen:** a framework for CNN inference on battery-free sensor nodes. The camera prototype's voltage policy is modeled on it.
- **SunSift:** solar-powered intelligent sensing through informative sample selection.
- **Capuchin:** the host-side model generator approach that SLICE's exporter follows.

---

## Citation

If you use SLICE, please cite:

```bibtex
@article{labonite2026slice,
  author  = {Labonite, Bobby and Hartstein, Gonzalo and Tabrizchi, Sepehr and Roohi, Arman},
  title   = {{SLICE}: Portable Intermittent Neural Inference with Application-Controlled Persistence},
  journal = {ACM Transactions on Embedded Computing Systems},
  year    = {2026}
}
```

## Acknowledgments

This work is supported in part by the National Science Foundation under Grant Nos. 2504839 and 2447566.

## Contact

iDEA Lab, Department of Electrical and Computer Engineering, University of Illinois Chicago
Bobby Labonite (blabo@uic.edu) · Gonzalo Hartstein (ghart5@uic.edu) · Sepehr Tabrizchi (stabr@uic.edu) · Arman Roohi (aroohi@uic.edu)
