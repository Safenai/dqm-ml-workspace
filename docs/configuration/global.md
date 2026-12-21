## 4. Global Configuration

Global configuration sets the execution environment. These settings can be overridden at the interface level or per processor.

```yaml
storage:     # where are files located? (4.1)
  type: local
compute:     # what hardware / parallelism? (4.2)
  device: auto
errors:      # what happens on failures? (4.3)
  default: silent_fail
```

### 4.1 Storage

Configure the storage platform for datasets and outputs. The root `storage`
is the default of every part of the job:

- a loader reads its data through its own `storage`, else
  `dataloaders.storage`, else the root `storage`
  (see [Data Loaders](data_selection.md#31-data-loaders));
- an interface writes its outputs through its own `storage`, else the root
  `storage` (see [Interfaces](interfaces.md)).

Without any of them, files are local. To read local data next to an S3 root
`storage`, set `storage: {type: local}` on the loaders (or on `dataloaders`).


```yaml
storage:
  type: s3                              # or local
  bucket: datasets                      # required when type=s3
  # Auth — choose one strategy: keys (shown), anonymous, or a role to assume
  access_key: AKIAIOSFODNN7EXAMPLE
  secret_key: wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
  # session_token: FwoGZXIvYXdzEXAMPLE  # temporary credentials, with the keys
  # anonymous: true                     # anonymous access, without keys
  # role_arn: arn:aws:iam::123456789012:role/MyRole   # role to assume, without keys
  # session_name: dqm-ml                # session name for role assumption
  # external_id: my-external-id
  # load_frequency: 900                 # credential reload frequency (seconds)
  # Connection
  region: us-east-1
  endpoint: https://s3.amazonaws.com    # S3-compatible endpoint
  request_timeout: 60                   # seconds
  connect_timeout: 5                    # seconds
  scheme: https
  proxy_options: http://proxy.example.com:3128
  tls_ca_file_path: /path/to/ca.pem
  # Retry
  retry:
    mode: standard                      # default | standard
    max_attempts: 3
  # Security
  checksum_validation: when_required    # when_required | always | never
```

### 4.2 Compute

Configure computation device, performance, and reproducibility:

```yaml
compute:
  seed: 42                              # reproducibility seed
  log_level: warning                    # debug | info | warning | error
  device: auto                          # auto (default) | cpu | cuda
  progress_bar: true                    # show tqdm progress bar during processing
  threads: 4                            # CPU thread cap (default: unset, no cap)
  max_memory: 512MB                     # features output flush size (default: 512MB)
```

`seed` seeds every random step: the KS draws of
`representativeness` and the classifier of the `pad` gap metric.

`device` is where the models and tensors go. `auto` picks `cuda` when a GPU
is available, else `cpu`. An interface `compute.device`, then a
`image_embedding` `model.device`, override it for their processors; at
those levels `auto` keeps the device of the level above. `cuda` set at any
level on a machine without a GPU stops the job at startup, naming the level.

On CPU, the same input, configuration and `seed` give the same results from
one run to the next. On a GPU, results can differ slightly between runs,
even with a `seed`: the GPU adds up many numbers in parallel, in an order
that can change, and with decimal numbers the order of the additions
changes the last digits. Values computed on a GPU, such as the Embeddings of
a model, usually agree with the CPU values up to about the 6th significant
digit; with the faster reduced-precision modes of recent GPUs, differences
can appear from the 3rd or 4th digit. The differences also depend on the
GPU model and brand, the driver, and the versions of CUDA and PyTorch:
two machines with different GPUs may not give identical values. Compare
results from a GPU with a tolerance, not for exact equality.

`threads` caps the CPU threads of the job: the pyarrow CPU and I/O pools,
torch's thread pool and openTSNE. Without `threads` the libraries keep their
own defaults (openTSNE then uses every core). Results do not depend on
`threads`, except the t-SNE `kl_divergence` value, a parallel sum equal up
to rounding.

`max_memory` is the size of generated features held in memory before the
features output is written: past it, the job writes the rows so far to a
new file and starts again. With a second `{}` in the output `path`
(`features_{}-{}.parquet`) it receives the part number; with one `{}`, the
parts after the first get a `-1`, `-2`… suffix. A `path` without `{}`
holds every row in one file, written at the end. It does not limit the memory of
the process.

Each interface (`features`, `metrics`, `gap`) may set its own `compute`
block: it replaces only the keys it writes, for the processors of that
interface. `threads` of an interface applies while its processors run; the
loaders read under the root value. `features.compute.max_memory` replaces
the root `max_memory` for the features output. The keys each interface
accepts are listed in [Interfaces](interfaces.md#interface-configuration).

### 4.3 Errors (Global)

```yaml
errors:
  default: silent_fail                  # action of every policy left unset (see below)
  max_failure_rate: 0.05                # the job stops when more images fail than this share
  images:
    on_unsupported_format: fail_fast    # image format not recognized
    on_decode_failure: silent_fail      # truncated or corrupt image, image read error (storage)
    on_transform_error: silent_fail     # failure after decoding (grayscale, resize, normalize, tensor)
  tabular:
    on_missing_column: fail_fast        # a processor input column some selections lack
    on_file_not_found: fail_fast        # missing image file or data file
```

The values shown are the built-in defaults. A policy takes, in order: its
own value when written, then `default` when written, then its built-in
default. For example `default: fail_fast` alone makes every image failure
stop the job, while `images.on_decode_failure: silent_fail` next to it
still tolerates corrupt images.

`fail_fast` stops the job on the first failure, with the sample or path
in the message. `silent_fail` logs a warning and goes on: a failed image
gets null features, a loader whose data file is missing is skipped, and a
processor computes without an input column a selection lacks.

`max_failure_rate` is the share of failed images among the images a
processor handled, checked after each batch. A null image (no value in
the data, or a read failure the loader tolerated) does not count.

The loaders read the data files and the image files, and follow the root
`errors` block: `on_file_not_found` for a missing file,
`images.on_decode_failure` for any other image read error.

> An interface `errors` block overrides, for that interface only, the keys
> it writes; the other keys keep the root values. `on_missing_column` is
> read by every processor: a column named in `columns.input` (a name, not a
> pattern) that some selections lack stops the job with `fail_fast`, or
> with `silent_fail` the processor computes without it on these selections,
> or gives no result there when it cannot. A column in no loader's data
> that no features processor produces stops the job at startup,
> `silent_fail` included (see [Columns](processors.md#22-columns)).
