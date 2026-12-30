# Buildkite

<https://buildkite.com/vllm>

The GitHub webhook is configured to trigger the Buildkite pipeline.
The current step configuration of the pipeline:

```yaml
steps:
  - label: ":pipeline: Upload Pipeline"
    agents:
      queue: cpu
    priority: 200
    command: "bash .buildkite/scripts/bootstrap.sh"
```

## Support Matrices

Besides continuous integration and continuous delivery, a major goal of our pipeline is to generate support matrices for our users for each release:

- model support matrix (intended to replace [this](https://github.com/vllm-project/vllm/blob/f552d5e578077574276aa9d83139b91e1d5ae163/docs/models/hardware_supported_models/tpu.md) from the vllm upstream)
- feature support matrix (intended to replace [this](https://github.com/vllm-project/vllm/blob/f552d5e578077574276aa9d83139b91e1d5ae163/docs/features/README.md) from the vllm upstream)
- kernel support matrix
- kernel support matrix (microbenchmarks)
- parallelism support matrix
- quantization support matrix
- rl support matrix

To support this requirement, each model and feature will go through a series of stages of testing, and the test results will be used to generate the support matrices automatically.

## Test wheels

`pipeline_build_wheels.yml` builds the `tpu-inference` and `vllm-tpu` wheels
from the build's commit with the release's scripts and checks that the two
wheels resolve together (`release/check_wheels.sh`). `bootstrap.sh` uploads it
wherever it uploads the test pipelines, except on a scheduled kube lane
(`CI_LANES`). The wheels are artifacts of the build and are uploaded nowhere
else: their version, `0.0.0+g<commit>`, is a local version, which PyPI
rejects.

Its last step (`release/smoke_test_wheels.sh`) installs the two wheels into a
new venv in a v7x TPU pod, serves `Qwen/Qwen3-0.6B` from it in the build's
`MODEL_IMPL_TYPE` and checks that every request completes. It checks the
wheels ahead of a release, so only some builds run it:
`runs_wheel_smoke_test` in `scripts/wheel_steps.sh` has the rule.

## Adding a new model to CI

To add a new model to CI, model owners can use the prepared [`add_model_to_ci.py`](https://github.com/vllm-project/tpu-inference/blob/main/.buildkite/pipeline_generation/add_model_to_ci.py) script. The script will populate a buildkite yaml config file in the `.buildkite/models` directory; config files under this directory will be integrated to our pipeline automatically.

## Interactive Mode

The script will prompt you for inputs and generate a YAML in the appropriate directory based on your inputs.

```bash
python .buildkite/pipeline_generation/add_model_to_ci.py
```

## Adding a new feature to CI

To add a new feature to CI, feature owners can use the prepared [`add_feature_to_ci.py`](https://github.com/vllm-project/tpu-inference/blob/main/.buildkite/pipeline_generation/add_feature_to_ci.py) script. The script will populate a buildkite yaml config file in the appropriate subdirectory (e.g., `.buildkite/features`, `.buildkite/parallelism`, etc.). These files will be integrated into our pipeline automatically.

## Interactive Mode

The script will prompt you for inputs and generate a YAML in the appropriate directory based on your inputs.

```bash
python .buildkite/pipeline_generation/add_feature_to_ci.py
```
