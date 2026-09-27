# Lane Detection Using Semantic Segmentation

### A Cross-Dataset Evaluation and ASPP-Enhanced UNet++

Undergraduate colloquium research, **ABV-IIITM Gwalior** — May–July 2026.
**Kavya Tantuvay** (2023BCS-032), supervised by **Dr. Deepak Kumar Dewangan**.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

---

> **Note on this repository.** The final study is documented in the colloquium report.
> The notebooks committed here are from an **earlier phase** of the work: they cover six
> convolutional architectures and an exploratory ablation on deformable convolutions and
> probabilistic mask attention — a direction that was **not carried into the final study**.
> The results, architecture and conclusions described below are those of the final report:
> thirteen architectures, a three-stage protocol, and an ASPP-enhanced UNet++. The
> notebooks have not yet been updated to match.

---

## Overview

Lane detection is a core perception task in Advanced Driver Assistance Systems. This work
formulates it as **binary semantic segmentation** — every pixel is classified as lane or
not-lane — and asks two questions in sequence:

1. Under a genuinely controlled protocol, **which encoder-decoder architecture is best
   suited to this task across datasets?**
2. Can that architecture be **measurably improved** by a targeted change that addresses a
   known weakness — the extreme variation in the apparent scale of a lane marking within
   a single frame?

The answer to the first is **VGG16-UNet++**, selected by mean rank over thirteen
configurations on four datasets. The answer to the second is an **ASPP module at the
UNet++ bottleneck**, which raises validation IoU on all four datasets for a 14.8%
parameter increase.

The value of the two-part structure is that the architectural contribution has a
reference point. The ASPP module was not bolted onto a backbone chosen for convenience —
it was added to a configuration already shown, under a fixed protocol and across four
datasets, to be the strongest of thirteen.

---

## Research objective

Determine which encoder-decoder architecture is best suited to lane detection posed as
semantic segmentation, under an experimental protocol held constant across every
configuration and dataset, and then improve on that architecture with a single targeted
change whose effect can be attributed to the change itself.

---

## Datasets

Four public driving datasets, spanning structured highway scenes through to dense,
all-weather urban driving.

| Dataset | Scene type | Native size | Train | Augmented (3×) | Held-out |
|---|---|---|---|---|---|
| **TuSimple** | Highway, day | 1280 × 720 | 3,263 | 9,789 | 363 |
| **CULane** | Urban, mixed | 1640 × 590 | 2,700 | 8,100 | 300 |
| **KITTI** | Urban, day | 1242 × 375 | 260 | 780 | 29 |
| **BDD100K** | City, all weather | 1280 × 720 | 3,427 | 10,281 | 381 |

**Annotation formats differ, and this matters.** TuSimple and BDD100K supply polylines;
CULane supplies pixel labels roughly 16 px wide; KITTI supplies a **filled ego-lane
region** rather than lane markings. The first three produce thin diagonal lines as
targets; KITTI produces a filled triangular area.

### Preprocessing

- Images scaled to `[0, 1]` and resized to **224 × 224**; masks resized to match.
- **Ground-truth rasterisation to a common 30-pixel width:** TuSimple and BDD100K
  polylines are stroked at 30 px at native resolution; CULane's ~16 px labels are dilated
  by 7 px per side to the same nominal width; KITTI's region annotation is used as
  supplied. Thirty pixels is the width **CULane's official evaluation protocol** uses,
  so the training target is aligned with an established benchmark convention. At a resize
  factor of roughly six this leaves a line two to three pixels wide in the network input —
  thick enough that a one-pixel registration error does not cost a large fraction of the
  overlap.
- Masks stored as **lossless PNG**, resized by **nearest-neighbour** interpolation and
  thresholded to exactly `{0, 1}`, so the overlap metric is computed against a genuinely
  binary reference.
- Training set expanded **offline ×3**: original frame, horizontal mirror, brightness
  perturbation. Masks are mirrored alongside images and left unchanged under brightness.
- **Random 10% held-out split, seed fixed at 42, identical across all three stages**, so
  figures from different stages are measured on exactly the same images.

---

## Methodology — three stages

### Stage 1 — Cross-dataset architecture comparison

Thirteen configurations, chosen to span the design space rather than sample it densely:

| # | Encoder | Decoder / head | Family | Parameters |
|---|---|---|---|---|
| 1 | VGG16 (ImageNet) | UNet++ | CNN | 30,140,545 |
| 2 | VGG16 (ImageNet) | UNet | CNN | 18,636,289 |
| 3 | VGG19 (ImageNet) | UNet++ | CNN | 35,450,241 |
| 4 | VGG19 (ImageNet) | UNet | CNN | 23,945,985 |
| 5 | VGG19 (ImageNet) | SegNet | CNN | 31,798,785 |
| 6 | ResNet34 (ImageNet) | UNet++ | CNN | 25,571,873 |
| 7 | ResNet50 (ImageNet) | UNet++ | CNN | 35,465,025 |
| 8 | ResNet50 (ImageNet) | DeepLabV3+ | CNN | 40,431,425 |
| 9 | MiT-B2 | SegFormer | Transformer | 24,722,881 |
| 10 | MiT-B2 | DeepLabV3+ | Transformer | 29,627,521 |
| 11 | Swin-Tiny | DeepLabV3+ | Transformer | 20,667,275 |
| 12 | Swin-Small | DeepLabV3+ | Transformer | 41,985,179 |
| 13 | VGG16 (truncated) | FCN-8 | CNN | 17,342,819 |

This covers both the **encoder axis** (plain convolutional stacks, residual stacks,
hierarchical transformers) and the **decoder axis** (naive upsampling, index upsampling,
symmetric skips, nested skips, atrous pyramids).

**The protocol is the contribution here.** Resolution, split, augmentation, loss,
optimizer, epoch budget and selection rule are identical for every configuration on every
dataset. Because the protocol is held constant, the ranking that emerges is a property of
the architectures rather than of the surrounding setup.

*51 of the 52 cells completed* (13 architectures × 4 datasets; the Swin-Tiny run on
BDD100K was unavailable).

### Stage 2 — Improved training and data-processing pipeline

The architecture is held fixed; the pipeline around it is revised as a **single
consolidated change**, under three themes:

- **Target and metric** — 30-px ground-truth width matching CULane's evaluation
  convention; lossless mask storage with nearest-neighbour resizing; reported metric
  switched to the **hard-thresholded** Jaccard index at τ = 0.5.
- **Objective** — a recall-weighted **Tversky loss (α = 0.3, β = 0.7) combined with BCE**,
  replacing plain Dice. With β > α the loss penalises missed lane pixels more heavily than
  spurious ones, which suits a thin minority class; the BCE term supplies well-conditioned
  per-pixel gradients early in training, when the overlap term is nearly flat.
- **Optimisation** — **AdamW** (weight decay 10⁻⁴), which decouples weight decay from the
  adaptive gradient update, with a **cosine schedule** decaying the learning rate from
  10⁻³ to 2% of that value, and a larger number of optimizer updates per epoch.

### Stage 3 — The proposed ASPP-enhanced architecture

A single architectural change on top of Stage 2: an **Atrous Spatial Pyramid Pooling
module at the UNet++ bottleneck**. Encoder, decoder, head, loss, optimizer, split and
metric are unchanged, so the difference between Stage 2 and Stage 3 is attributable to
the pyramid.

---

## Architecture

### VGG16-UNet++ (the selected base — 30,140,545 parameters)

The encoder is standard VGG16 with the classifier removed, supplying five feature stages
from `block1_conv2` through `block5_conv3` at resolutions 224, 112, 56, 28 and 14 with
64, 128, 256, 512 and 512 channels. All encoder layers remain trainable.

The decoder follows the UNet++ construction:

```
x(i,j) = H(x(i-1,0))                                      if j = 0
x(i,j) = H([ x(i,0), …, x(i,j-1), U(x(i+1,j-1)) ])        if j > 0
```

where `H` is a convolution block (two 3×3 convolutions, ELU activation, Glorot normal
initialisation, each followed by batch normalisation, with dropout 0.25 between them),
`U` is 2× upsampling and `[·]` is channel concatenation. The head is a 1×1 convolution to
a single channel followed by a sigmoid.

Every node at depth *i* receives all previously computed nodes at that depth plus the
upsampled node from one level below. This dense nested connectivity is the mechanism by
which UNet++ narrows the semantic gap that plain UNet skip connections leave open — which
is exactly what thin structures like lane markings require.

### The ASPP contribution (34,604,161 parameters)

**Motivation.** The Stage 2 model has a single receptive-field size at every layer, while
the apparent scale of a lane marking varies by an order of magnitude within one frame:
tens of pixels at the bottom of the image, close to sub-pixel near the vanishing point. A
feature that is the right size for the near field is the wrong size for the far field.
Atrous convolution addresses this directly — dilation enlarges the receptive field in
proportion to *r* **without adding parameters and without reducing feature-map
resolution** — and applying several rates in parallel lets one layer observe the same
content at several scales at once.

**Module.** Let `t = x(4,0)` be the bottleneck feature map, of size 14 × 14 × 512. Five
branches are computed in parallel:

| Branch | Operation |
|---|---|
| `b₀` | 1 × 1 convolution |
| `b₁, b₂, b₃` | 3 × 3 atrous convolutions at **dilation rates 6, 12, 18** |
| `b₄` | **Image-level pooling** — global average pool → 1×1 conv → bilinear upsample to 14×14 |

Each branch produces 256 channels, uses Glorot normal initialisation and carries no bias
(redundant in front of batch normalisation). The five outputs are concatenated to 1,280
channels and projected back to **512** by a final 1×1 convolution with batch
normalisation and ReLU.

The **image-level branch supplies genuinely global context**: no finite dilation rate can
see the whole map, whereas a global average followed by a 1×1 projection summarises it in
one value per channel and broadcasts that summary back across the map.

**Why the bottleneck?** Three reasons:

1. **Cheapest point in the network** at which to add multi-scale context — at 14 × 14 the
   additional convolutions cost 4.46 M parameters and a small fraction of the arithmetic,
   whereas the same module at 56 × 56 would be roughly **sixteen times** more expensive to
   evaluate.
2. **It is the one stage UNet++ does not already refine.** The nested pathways enrich
   features at every resolution *except* the bottleneck, which has no pathway of its own —
   `x(4,0)` is consumed once by `x(3,1)` and never revisited. Adding context there
   complements the decoder rather than duplicating it.
3. **It keeps the comparison clean.** Projecting back to 512 channels means the decoder
   receives a tensor of exactly the shape it expected, so no other layer requires
   modification.

**Parameter cost:** +4,463,616 parameters, an increase of **14.8%**.

> **On the dilation rates.** The rates (6, 12, 18) are DeepLabV3's values at output stride
> 16, retained unchanged so that the module evaluated here is the *standard* one rather
> than a variant tuned to this task. At a 14 × 14 bottleneck, only the `r = 6` branch keeps
> all nine taps on the feature map; at `r = 12` and `r = 18` the taps span 25 and 37 pixels,
> so only the central tap lands on the map and the off-centre taps read zero padding.
> Those branches therefore contribute a progressively more 1×1-like response at this
> feature size. The reported results are obtained with a rate set **larger than this
> bottleneck strictly requires** — matching rates to the map size, e.g. (2, 4, 6), is
> identified as future work.

---

## Results

All figures are **best validation IoU over 100 epochs** on the held-out split.

### Progression across the three stages

| Dataset | Stage 1 baseline | Stage 2 improved | Stage 3 + ASPP | Δ IoU (ASPP) | Relative |
|---|---|---|---|---|---|
| **TuSimple** | 0.6541 | 0.7624 | **0.7630** | +0.0006 | +0.08% |
| **CULane** | 0.4722 | 0.6171 | **0.6192** | +0.0021 | +0.34% |
| **BDD100K** | 0.5857 | 0.6406 | **0.6510** | +0.0104 | +1.62% |
| **KITTI** | 0.6858 | 0.6723 | **0.7100** | +0.0377 | +5.61% |

The ASPP-enhanced model records a higher best validation IoU than the Stage 2 model on
**all four datasets**, and is the highest-scoring configuration anywhere in the study on
each of them.

**Read honestly, the effect size varies by two orders of magnitude.** On TuSimple the
margin (+0.0006) is smaller than the epoch-to-epoch variation and should be read as the
two models performing *equivalently*. CULane (+0.0021) is of the same order. BDD100K
(+0.0104) is an order of magnitude larger — and falls on the dataset spanning the widest
range of cities, illumination and weather, which is consistent with the mechanism: a
pyramid supplies context at several receptive-field sizes, so it should contribute most
where scene statistics vary most. **The evidence supports the consistency of the sign
across four datasets, not the size of any individual margin.**

### Stage 1 — architecture comparison (best validation IoU)

Ordered by mean rank across the four datasets.

| Architecture | TuSimple | CULane | BDD100K | KITTI | Mean rank |
|---|---|---|---|---|---|
| **VGG16 + UNet++** | **0.6541** | 0.4722 | 0.5857 | **0.6858** | **1.50** |
| ResNet34 + UNet++ | 0.6483 | **0.4800** | **0.6043** | 0.6064 | 2.00 |
| MiT-B2 + SegFormer | 0.6505 | 0.4585 | 0.5743 | 0.5000 | 4.75 |
| VGG19 + UNet | 0.6422 | 0.4491 | 0.5772 | 0.6141 | 4.75 |
| VGG19 + UNet++ | 0.6427 | 0.4692 | 0.5837 | 0.3256 | 5.25 |
| VGG16 + UNet | 0.6360 | 0.4663 | 0.5740 | 0.4399 | 6.75 |
| ResNet50 + UNet++ | 0.6182 | 0.4535 | 0.5795 | 0.4451 | 7.00 |
| MiT-B2 + DeepLabV3+ | 0.6351 | 0.4403 | 0.5568 | 0.4998 | 8.00 |
| ResNet50 + DeepLabV3+ | 0.6141 | 0.4429 | 0.5484 | 0.5830 | 8.00 |
| Swin-Tiny + DeepLabV3+ | 0.6087 | 0.2769 | — | 0.5255 | 9.33 |
| SegNet | 0.6286 | 0.4449 | 0.4561 | 0.3103 | 9.75 |
| Swin-Small + DeepLabV3+ | 0.5955 | 0.4147 | 0.5363 | 0.4693 | 10.25 |
| FCN-8 | 0.2007 | 0.2402 | 0.1422 | 0.2578 | 12.75 |

**Why mean rank, not mean IoU?** IoU scales differ substantially between datasets — a
0.65 on TuSimple and a 0.47 on CULane are not comparable quantities. Averaging raw scores
would let whichever dataset has the widest spread dominate the ordering. Averaging *ranks*
treats each dataset as one equally-weighted vote and measures **consistency**, which is
what "best suited across datasets" actually means.

VGG16-UNet++ leads outright on TuSimple and KITTI and places second on CULane (within
0.008 of ResNet34-UNet++) and BDD100K — the **only configuration placed first or second on
every dataset for which a run is available**.

### Full metric set — proposed model

| Dataset | IoU | Soft IoU | Dice | Precision | Recall | F1 | Epoch |
|---|---|---|---|---|---|---|---|
| TuSimple | **0.7630** | 0.7607 | 0.8638 | 0.8969 | 0.9100 | 0.8638 | 43 |
| CULane | **0.6192** | 0.6171 | 0.7599 | 0.7731 | 0.7867 | 0.7603 | 77 |
| BDD100K | **0.6510** | 0.6431 | 0.7818 | 0.8011 | 0.8586 | 0.7825 | 59 |
| KITTI | **0.7100** | 0.3275 | 0.3958 | 0.4767 | 0.4969 | 0.3957 | 49 |

Each column is a per-metric maximum over 100 epochs, so values in one row need not come
from a single epoch.

On the three lane-marking datasets the metric set is internally coherent. **Recall exceeds
precision** on all three — by 0.013, 0.014 and 0.058 — which is exactly the behaviour the
Tversky asymmetry (β = 0.7 vs α = 0.3) was chosen to produce: the objective prefers a
slightly thick, continuous line to a thin, broken one, which is the right trade for a
downstream curve fitter. The small gap between hard and soft IoU (0.0023, 0.0021, 0.0079)
indicates outputs that are confidently binary rather than hedged near the threshold.

Reported figures are **plateau values, not transient peaks**: on TuSimple 0.7630 against a
0.7615 mean over the final ten epochs, on CULane 0.6192 against 0.6174, on BDD100K 0.6510
against 0.6425.

> **⚠️ The KITTI column is not comparable with the other three.** KITTI's `lane`
> annotation (the ego-lane) is provided only for the `um` (urban marked) category — 95 of
> the 289 training frames. The target is therefore empty on the rest, and an empty
> prediction on an empty target scores 1.0 through the IoU smoothing constant. KITTI IoU
> is consequently **inflated**, which is why the row shows IoU 0.7100 alongside Dice
> 0.3958 and precision 0.4767: the overlap metric is credited for frames with nothing to
> detect, while the region-level metrics are not. Every model was trained and evaluated on
> KITTI identically, so the *ranking* on that dataset remains internally consistent — but
> its absolute values are **excluded from the conclusions of this study**, which rest on
> TuSimple, CULane and BDD100K.

---

## Training and evaluation setup

| Setting | Stage 1 | Stages 2–3 |
|---|---|---|
| Input resolution | 224 × 224 | 224 × 224 |
| Batch size | 16 | 16 |
| Epochs | 100 (no early stopping) | 100 (no early stopping) |
| Optimizer | Adam | AdamW (weight decay 10⁻⁴) |
| Learning rate | 10⁻³ | 10⁻³, cosine decay to 2% |
| Loss | Dice | Tversky(0.3, 0.7) + BCE |
| Mask storage | Lossy, bilinear resize | Lossless, nearest neighbour |
| GT lane width | 15 px | 30 px |
| Reported IoU | Soft | Hard (τ = 0.5) |
| Split | Random 10%, seed 42 | Random 10%, seed 42 |
| Augmentation | Flip + brightness (3×) | Flip + brightness (3×) |
| Selection rule | Best validation IoU | Best validation IoU |

**Hardware:** a single NVIDIA Tesla P100 (16 GB). Stage 2/3 runs took 70–443 minutes each.

**Metric.** IoU with smoothing constant *s* = 1:

```
IoU = (TP + s) / (TP + FP + FN + s)
```

Pixel accuracy is unsuitable: lane pixels occupy a low single-digit percentage of a
driving frame, so a network predicting pure background scores above 95% while detecting
nothing. IoU has no such blind spot, because true positives appear in the numerator and
both error types in the denominator.

**No early stopping** was used — validation IoU does not turn downward over 100 epochs on
any run, which is consistent with a 3× augmented training set and the regularisation
already present.

---

## Key findings

1. **Decoder design matters more than encoder capacity for this task.** The two
   configurations with the best mean rank both use a UNet++ decoder; the three
   worst-placed convolutional configurations (FCN-8, SegNet, ResNet50 + DeepLabV3+) are
   exactly those *without* dense skips.
2. **Parameter count carries essentially no information about accuracy.** Within the
   Stage 1 field there is no usable relationship between capacity and IoU.
3. **The pipeline around the network accounted for a larger change than the architectural
   addition did.** The consolidated Stage 2 revision moved CULane by **0.1449 IoU**; the
   ASPP module moved it by **0.0021**. Both were worth doing, but how the target is
   defined and how the objective is weighted can dominate architectural refinement in a
   task where the positive class is this thin.
4. **The field is tightly packed.** Excluding FCN-8, the twelve remaining configurations
   on TuSimple fall inside a band of 0.059 IoU. Architecture choice matters, but margins
   between reasonable designs are small once the protocol is fixed.
5. **Transformer backbones are competitive without leading.** MiT-B2 + SegFormer places
   second on TuSimple but is never first on any dataset — consistent with vision
   transformers requiring considerably larger training sets; at 3–4 k images per dataset
   that regime is not reached.
6. **FCN-8 sits far below the rest everywhere.** Its coarsest fused prediction has a
   stride of eight pixels, comparable to the width of the target itself after resizing, so
   it has no mechanism for resolving a structure of that size.
7. **The gain from Stage 2 tracks each dataset's annotation convention** — largest on
   CULane (whose ~16 px labels were re-rendered to the 30 px its own benchmark scores at),
   smallest on BDD100K (already drawn at target width), and absent on KITTI (a region
   annotation with no line width, and the one dataset that does not gain).

---

## Limitations

1. **Input resolution.** All models see 224 × 224 inputs, chosen so thirteen architectures
   could be trained on a single 16 GB GPU within the project period. Resizing a 1280 × 720
   frame to that size reduces a 30-pixel target to two or three pixels; conclusions may not
   transfer directly to the higher resolutions common in the literature.
2. **Single-run evaluation.** Every figure is one training run with one random
   initialisation. No confidence intervals, no statistical test. Differences of the order
   of 0.002 IoU — which includes the ASPP margins on TuSimple and CULane — **should not be
   read as separations between models**.
3. **Unmatched training budget in the central comparison.** The Stage 3 runs on TuSimple,
   CULane and BDD100K drew fewer optimizer updates per epoch than the corresponding Stage 2
   runs (e.g. 183 vs 305 on TuSimple), completing in 23–39% less wall-clock time despite
   the extra parameters. Only the KITTI pair ran at an identical budget.
4. **Dataset and annotation heterogeneity.** Preprocessing makes the targets comparable in
   *width* but cannot make them equivalent in *meaning*; the KITTI annotation coverage
   above limits what that column can support.
5. **Scope.** Evaluated offline, on still frames, as a segmentation problem. Not deployed
   on embedded automotive hardware; no latency or power measurement; no temporal
   information across video frames; predicted masks not converted into parametric lane
   instances. Stage 2 was treated as a consolidated pipeline improvement — a
   component-wise ablation remains future work.

---

## Future work

- **Rate-matched dilations and higher resolution.** Re-run with rates matched to the map
  size, e.g. (2, 4, 6), and a second pyramid at 28 × 28, to test whether the reported gains
  are a floor rather than a ceiling. Training at 512 × 256 would test how much of the
  current ceiling is imposed by input size — and would allow the per-epoch budget to be
  matched exactly so accuracy and efficiency separate cleanly.
- **Repeated runs and a dedicated KITTI protocol.** Three to five seeds per configuration,
  reported as mean and standard deviation, would place confidence intervals around the
  margins. Restricting KITTI to the 95 `um` frames that carry an ego-lane annotation, or
  switching to the `road` annotation available for all 289, with *k*-fold cross-validation.
- **Temporal modelling and lightweight architectures.** All four datasets are drawn from
  video, so temporal consistency is an unused supervision signal — a lane visible at *t−1*
  and *t+1* should not vanish at *t*, which would directly address isolated breaks in the
  predictions. Pairing the ASPP-UNet++ decoder with a lightweight encoder would test how
  much accuracy survives at a fraction of the parameter count.
- **Real-time and embedded deployment.** Profiling latency, throughput and power on an
  embedded automotive platform, and reporting an accuracy–latency trade-off.

---

## Repository structure

```text
Experiments/
├── Benchmarking/            Per-dataset architecture notebooks
│   ├── Tusimple/
│   ├── Culane/
│   ├── Kitti/
│   └── Bdd100k/
└── Ablation Study/          Earlier exploratory direction (see note at top):
    ├── Tusimple/            deformable convolution + probabilistic mask attention
    └── Culane/

Docs/
└── benchmarking_report.pdf  Earlier benchmarking write-up
```

As noted above, these notebooks correspond to an earlier phase of the work and do not yet
cover the thirteen-architecture comparison or the ASPP model described in this README.

---

## Technologies

Python · TensorFlow · Keras · OpenCV · NumPy · Matplotlib · Jupyter Notebook

---

## Author

**Kavya Tantuvay** — B.Tech Computer Science and Engineering, ABV-IIITM Gwalior
Supervised by Dr. Deepak Kumar Dewangan

*Interests: deep learning, computer vision, semantic segmentation, autonomous driving.*
