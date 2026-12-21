# Image Features Processor

The Image Features **Processor** (`type: image_features`) extracts per-**Sample** image quality indicators (luminosity, contrast, blur, entropy) from image data. It is a **Feature Processor** — its outputs are columns consumed by downstream **Metrics** like Diversity and Representativeness.

> **See also:** [Concepts](../formal_concepts.md) for definitions of **Sample**, **Feature**, **Metric**, **Processor**, and related terminology.

## What It Produces

Four float-valued feature columns per image:

| Feature | What It Measures | Typical range | Interpretation |
|---------|-----------------|---------------|----------------|
| **Luminosity** | Mean intensity (brightness) | 0.0 (black) – 1.0 (white) | Under-exposed < 0.2, over-exposed > 0.9 |
| **Contrast** | RMS contrast (std of intensities) | 0.0 (flat) – ~0.5 (high) | Low contrast < 0.1 — image may lack detail |
| **Blur** | Variance of Laplacian (sharpness proxy) | 0 (perfectly flat) – high (sharp edges) | Blurry < 0.00077, sharp > 0.0077 under `normalize: true`; blurry < 50, sharp > 500 under `normalize: false` (0–255 scale) |
| **Entropy** | Shannon entropy of the grayscale histogram, in bits | 0 (single tone) – 8 (256 bins, uniform) | Low entropy < 4 — image has little information |

> **Note:** These ranges assume default settings. `normalize: true` (the default) computes the features on gray / 255, `normalize: false` on the 0–255 gray levels: only blur differs between the two, 65,025 (255²) times larger under `false`. Changing `luminosity_weights` or `clip_percentiles` shifts the numerical ranges.

### Use Cases

**1. Filter low-quality images before training**

Set thresholds to remove problematic samples from your dataset:

| Condition | Image Features rule |
|-----------|---------------------|
| Blurry images | `blur < threshold` — find the right threshold by plotting the blur histogram and looking for a natural cutoff |
| Under/over-exposed | `luminosity < 0.1` or `luminosity > 0.95` |
| Low information | `entropy < 3.0` — may indicate damaged or degenerate images |
| Low contrast | `contrast < 0.05` — may indicate flat-field images |

*Tip:* Don't hard-code thresholds. Compute image features on your full dataset, plot histograms, and pick data-driven cutoffs based on percentiles (e.g. remove bottom 1% blurriest images).

**2. Check dataset balance across visual conditions**

A training set where 80% of images are dark (low luminosity) will bias a model toward low-light performance. Image features let you audit:

- Is brightness balanced across classes? (e.g. "zebra" might be consistently bright, "bat" consistently dark)
- Is blur evenly distributed, or does one source consistently produce soft images?
- Does one acquisition session have systematically lower contrast?

These imbalances signal a need for re-balancing, additional collection, or per-source normalization.

**3. Validate augmentation and preprocessing**

After applying augmentations (brightness jitter, random crop, blur, compression), run Image Features on the output:

- Does the brightness distribution still match the original? If not, augmentation may be too aggressive.
- Does blur increase uniformly (good — simulates out-of-focus) or only on a subset (bad — pipeline artifact)?
- Does entropy drop? A significant drop suggests information loss (over-compression, excessive downscaling).

**4. Feed downstream metrics (Diversity, Representativeness)**

Image features are numeric columns that Diversity and Representativeness can analyze:

| Downstream metric | What it reveals |
|------------------|-----------------|
| **Diversity** on `luminosity` | Are brightness values spread across the full range or concentrated? |
| **Diversity** on `blur` | Is there variety in sharpness, or are all images similarly blurry/sharp? |
| **Representativeness** on `contrast` | Does contrast follow a normal distribution? Skewed or bimodal contrast may indicate multiple acquisition sources. |

> **⚠️ Important:** Changing Image Features parameters (`clip_percentiles`, `luminosity_weights`) changes the numerical values of all four output columns, and `normalize` changes the scale of blur. This means **Diversity and Representativeness results will also change** — even with identical image data and metric config. Always document your Image Features settings alongside downstream metric results for reproducibility.

## Processor Information

- **Class**: `VisualFeaturesProcessor`
- **Package**: `dqm-ml-images`
- **Type Name**: `image_features`

## Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Column(s) with image data (bytes or file paths); at least one |
| `features` | list[string] | all four | Which features to compute and write: `luminosity`, `contrast`, `blur`, `entropy` |
| `grayscale` | bool | `true` | Kept for compatibility, no effect: every image is converted to grayscale with `luminosity_weights` |
| `normalize` | bool | `true` | Scale gray levels to [0, 1] as gray / 255, the same scale for every image; with `false`, blur is on the 0–255 scale (see [`normalize`](#normalize)) |
| `laplacian_kernel` | string | `"3x3"` | Laplacian kernel size for blur: `"3x3"` or `"5x5"` (any other value is rejected) |
| `clip_percentiles` | list[int] | `None` | e.g. `[1, 99]` — clip each image to these percentiles of its own gray levels, without rescaling |
| `histogram.bins` | int | `256` | Bins for entropy calculation |
| `luminosity_weights` | string or list | `"bt709"` | RGB → grayscale weights: `"bt601"`, `"bt709"`, `"bt2020"`, or `[R, G, B]`; applied to every RGB image |
| `batch_size` | int | `64` | Images decoded at once: each loader batch is worked through in groups of this size (bounds memory; results unchanged). Above a loader's configured `batch_size`, the whole loader batch is used and a warning says so at startup; smaller batches from a filter or a split do not warn |

## Practical Effect of Parameters

### `grayscale`

Every feature is computed on one grayscale channel. An RGB image is reduced
to it with `luminosity_weights`, whatever `grayscale`; a grayscale image is
used as it is. `grayscale` is kept so that existing configurations still
load, and has no effect.

### `luminosity_weights`

Controls how RGB channels are weighted to produce the grayscale image: the weighted sum is computed in floating point, then rounded to 8-bit gray levels. Different standards reflect different display technologies:

| Standard | Weights (R, G, B) | Emphasis |
|----------|-------------------|----------|
| `"bt601"` | (0.299, 0.587, 0.114) | Standard-def TV — older, green-heavy |
| `"bt709"` (default) | (0.2126, 0.7152, 0.0722) | HDTV and sRGB — even more green-heavy |
| `"bt2020"` | (0.2627, 0.6780, 0.0593) | UHD / 4K — less blue sensitivity |
| Custom | e.g. `[0.33, 0.33, 0.34]` | Equal channel weight |

BT.709 uses the primaries of sRGB, the color space of most JPEG and PNG images. BT.601 is the usual luminance of image libraries (PIL "L", OpenCV): set `"bt601"` to match their values. Use custom weights for domain-specific needs (e.g. medical: weight green channel higher for tissue contrast).

### `normalize`

| Value | Gray levels | Luminosity, contrast, entropy | Blur |
|-------|-------------|-------------------------------|------|
| `true` (default) | gray / 255, in [0, 1] | as listed above | on the [0, 1] scale: blurry < 0.00077, sharp > 0.0077 |
| `false` | 0–255 | the same as `true` | on the 0–255 scale, 65,025 times larger: blurry < 50, sharp > 500 |

The scale is fixed, the same for every image: a darker or flatter image gives a lower luminosity or contrast, and one saturated pixel does not rescale the image. Entropy is the same under both values when `histogram.bins` is at most 256 (with `false`, the histogram has at most 256 bins).

### `laplacian_kernel`

| Kernel | Sensitivity | Best for |
|--------|-------------|----------|
| `"3x3"` (default) | Fine edges — responds to small-scale detail | General-purpose blur detection |
| `"5x5"` | Coarser edges — ignores fine texture, focuses on larger structures | High-resolution images where small-scale texture is expected |

*Tip:* If your dataset has naturally low texture (e.g. medical X-rays, satellite imagery), try `"5x5"` — the 3x3 kernel may falsely mark sharp low-texture images as blurry.

At the image border, the kernel reads the image mirrored about its edge pixels (the edge pixel is not repeated: OpenCV's `BORDER_REFLECT_101`). A flat image has blur 0 whatever its size and brightness.

### `clip_percentiles`

When `None` (default): uses raw pixel values. When set, e.g. `[1, 99]`: clips the bottom 1% and top 1% of pixel values of each image before computing features. The clipped levels keep their scale: the range between the two percentiles is not stretched.

| Scenario | Without clipping | With `[1, 99]` |
|----------|-----------------|----------------|
| Clean images | Correct | Slightly different (outliers trimmed) |
| Images with hot pixels / specular highlights | Luminosity inflated by outliers | Robust — outliers removed |
| Under-exposed with a few bright spots | Contrast inflated by the spots | Contrast of the bulk of the pixels |

*Tip:* Start without clipping. If you see suspicious outliers in feature histograms (spikes at the extremes), add `clip_percentiles: [1, 99]` and compare.

### `features`

Select only the features you need to reduce compute:

```yaml
features:
  processors:
    - name: image_quality
      type: image_features
      columns:
        input: ["image_data"]
      features: ["luminosity", "contrast"]
```

Omitting `blur` saves the Laplacian convolution (the most expensive single operation). Omitting `entropy` saves the histogram computation.

## YAML Configuration Examples

### Minimal — all defaults

```yaml
features:
  processors:
    - name: image_quality
      type: image_features
      columns:
        input: ["image_data"]
```

### Color with custom luminosity weights

```yaml
features:
  processors:
    - name: image_quality_color
      type: image_features
      columns:
        input: ["image_data"]
      luminosity_weights: [0.33, 0.33, 0.34]
```

### Outlier-robust with percentile clipping

```yaml
features:
  processors:
    - name: image_quality_robust
      type: image_features
      columns:
        input: ["image_data"]
      clip_percentiles: [1, 99]
      laplacian_kernel: "5x5"
```

### Lightweight — only luminosity and contrast, no entropy/blur

```yaml
features:
  processors:
    - name: fast_quality
      type: image_features
      columns:
        input: ["image_data"]
      features: ["luminosity", "contrast"]
```

## Output

For each image, the processor generates one column per enabled feature:

| Column | Type | Description |
|--------|------|-------------|
| `luminosity` | float | Mean gray level / 255, in [0, 1] |
| `contrast` | float | Standard deviation of gray level / 255, in [0, 0.5] |
| `blur` | float | Variance of Laplacian (higher = sharper), the border mirrored: 0 on a flat image |
| `entropy` | float | Shannon entropy of the gray histogram, in bits (log base 2): from 0 to log₂(`histogram.bins`), 8 at 256 bins |

These columns can be used directly as inputs to Diversity (`columns.input: ["luminosity", "blur"]`) or Representativeness (`columns.input: ["contrast"]`).
