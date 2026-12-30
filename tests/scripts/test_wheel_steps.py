# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the wheel steps (.buildkite/pipeline_build_wheels.yml).

The steps run the release's wheel scripts on CI builds. What tells them from a
release is tested here: the test version, the script arguments, the shared
vllm-tpu step, the smoke test of the wheels on a TPU (smoke_test_wheels.sh,
wheel_smoke.py and run_benchmark_demo.sh), and which builds run it
(wheel_steps.sh). The scripts run with stand-ins for buildkite-agent, curl, uv
and vllm, so nothing is built, fetched or served.
"""

import contextlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILDKITE = _REPO_ROOT / ".buildkite"
_WHEEL_STEPS = str(_BUILDKITE / "scripts" / "wheel_steps.sh")
_TEST_VERSION = "0.0.0+g0123456789ab"

_SPEC = importlib.util.spec_from_file_location(
    "wheel_utils", _BUILDKITE / "scripts" / "wheel_utils.py")
assert _SPEC is not None and _SPEC.loader is not None
wheel_utils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wheel_utils)

# A buildkite-agent that keeps meta-data as files under $STUB_DIR/meta and logs
# each call with the directory it was made from.
_AGENT = """#!/bin/bash
echo "${PWD}: $*" >> "${STUB_DIR}/agent.log"
case "$1 $2" in
  "meta-data exists") [[ -f "${STUB_DIR}/meta/$3" ]] || exit 100 ;;
  "meta-data get")
    if [[ -f "${STUB_DIR}/meta/$3" ]]; then
      cat "${STUB_DIR}/meta/$3"
    elif [[ "${4:-}" == "--default" ]]; then
      printf '%s' "${5:-}"
    else
      exit 1
    fi
    ;;
  "meta-data set") printf '%s' "$4" > "${STUB_DIR}/meta/$3" ;;
  "artifact download") mkdir -p dist && touch dist/a.whl dist/b.whl ;;
  "annotate "*) cat > /dev/null ;;
esac
"""
# A curl that logs its arguments and answers 404, as PyPI does for a version it
# does not have.
_CURL = """#!/bin/bash
echo "$*" >> "${STUB_DIR}/curl.log"
printf 404
"""
# lib.sh, with stand-ins for its two functions that reach the network.
_FAKE_LIB = """
source "${STUB_REAL_LIB}"
install_uv() { echo "${STUB_DIR}/bin/uv"; }
resolve_vllm_tpu() {
  printf 'vllm-tpu==%s\\ntpu-inference==%s\\n' "$2" "$2" > "$3"
}
"""
# build_vllm_tpu_wheel.sh that records the version and the vLLM it was given.
_FAKE_BUILD = """
echo "version=$1 vllm=${VLLM_REF_OVERRIDE:-pin}" >> "${STUB_DIR}/build.log"
"""
# A uv whose `venv` makes a venv with a python that looks in the venv first and
# then in $STUB_DIR/image, where the CI image's own copies of the packages are,
# and nowhere else (-S): the Python that runs the tests may have tpu-inference
# installed, as the CI image's has.
# Its `pip install` puts in the venv what $STUB_INSTALL names: the two packages
# and their metadata ("full"), without tpu_inference ("no-core"), without its
# metadata ("no-metadata"), with another version of it ("old-core"), or without
# the vllm command ("no-cli").
_UV = """#!/bin/bash
echo "$*" >> "${STUB_DIR}/uv.log"
case "$1" in
  venv)
    venv="${!#}"
    mkdir -p "${venv}/bin" "${venv}/site"
    printf '#!/bin/bash\\nPYTHONPATH="%s/site:%s/image" exec "%s" -S "$@"\\n' \\
      "${venv}" "${STUB_DIR}" "${STUB_PYTHON}" > "${venv}/bin/python"
    chmod +x "${venv}/bin/python"
    ;;
  pip)
    version="${!#}"
    version="${version#vllm-tpu==}"
    while [[ "$#" -gt 0 && "$1" != "--python" ]]; do shift; done
    venv="${2%/bin/python}"
    site="${venv}/site"
    core_version="${version}"
    [[ "${STUB_INSTALL}" == "old-core" ]] && core_version=0.0.0+gffffffffffff
    mkdir -p "${site}/vllm" "${site}/vllm_tpu-${version}.dist-info"
    touch "${site}/vllm/__init__.py"
    printf 'Metadata-Version: 2.1\\nName: vllm-tpu\\nVersion: %s\\n' \\
      "${version}" > "${site}/vllm_tpu-${version}.dist-info/METADATA"
    if [[ "${STUB_INSTALL}" != "no-metadata" ]]; then
      mkdir -p "${site}/tpu_inference-${core_version}.dist-info"
      printf 'Metadata-Version: 2.1\\nName: tpu-inference\\nVersion: %s\\n' \\
        "${core_version}" \\
        > "${site}/tpu_inference-${core_version}.dist-info/METADATA"
    fi
    if [[ "${STUB_INSTALL}" != "no-core" ]]; then
      mkdir -p "${site}/tpu_inference"
      touch "${site}/tpu_inference/__init__.py"
    fi
    if [[ "${STUB_INSTALL}" != "no-cli" ]]; then
      printf '#!/bin/bash\\n' > "${venv}/bin/vllm"
      chmod +x "${venv}/bin/vllm"
    fi
    ;;
esac
"""
# run_benchmark_demo.sh that records how it was called and writes $STUB_RESULT
# as the result of the load.
_FAKE_DEMO = """
echo "result_dir=${RESULT_DIR} server_log=${SERVER_LOG}" \\
  "timeout=${STARTUP_TIMEOUT_S} pythonpath=${PYTHONPATH-unset}" \\
  "vllm=$(command -v vllm) cwd=${PWD}" >> "${STUB_DIR}/demo.log"
if [[ -n "${STUB_RESULT:-}" ]]; then
  echo "${STUB_RESULT}" > "${RESULT_DIR}/result.json"
fi
exit "${STUB_DEMO_EXIT:-0}"
"""
# A vllm whose `serve` logs its call, then stays up until it is stopped or, with
# $STUB_SERVER=dies, exits at once. Either way it leaves a file once it is up
# or gone, which the curl that asks for its health waits for; that curl then
# finds the server healthy or, with $STUB_HEALTH=down, not.
_VLLM = """#!/bin/bash
echo "$*" >> "${STUB_DIR}/vllm.log"
if [[ "$1" == "serve" ]]; then
  echo "server log line"
  if [[ "${STUB_SERVER:-up}" == "dies" ]]; then
    touch "${STUB_DIR}/server.gone"
    exit 1
  fi
  echo "$$" > "${STUB_DIR}/server.pid"
  exec sleep 60
fi
"""
_HEALTH_CURL = """#!/bin/bash
until [[ -e "${STUB_DIR}/server.pid" || -e "${STUB_DIR}/server.gone" ]]; do
  sleep 0.05
done
[[ "${STUB_HEALTH:-up}" == "up" ]] && exit 0
# Long enough for a server that left server.gone to have exited.
sleep 0.2
exit 22
"""
_ALL_DONE = '{"completed": 20, "num_prompts": 20}'


class _Lane:
    """A temporary directory with the stand-ins first on PATH.

    The scripts get PATH, HOME and TMPDIR of the test's own environment and
    nothing else: the tests run in a pod of a CI build, which has that build's
    variables.
    """

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.stub = tmp / "stub"
        (self.stub / "bin").mkdir(parents=True)
        (self.stub / "meta").mkdir()
        self.add_command("buildkite-agent", _AGENT)
        self.add_command("curl", _CURL)
        self.elsewhere = tmp / "elsewhere"
        self.elsewhere.mkdir()
        self.env = {
            k: os.environ[k]
            for k in ("HOME", "TMPDIR") if k in os.environ
        }
        self.env[
            "PATH"] = f"{self.stub / 'bin'}{os.pathsep}{os.environ['PATH']}"
        self.env["STUB_DIR"] = str(self.stub)
        self.env["STUB_REAL_LIB"] = str(_BUILDKITE / "release" / "lib.sh")

    def add_command(self, name, body):
        path = self.stub / "bin" / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def bash(self, *args, cwd=None, **env):
        return subprocess.run(["bash", *args],
                              cwd=cwd or self.elsewhere,
                              env={
                                  **self.env,
                                  **env
                              },
                              capture_output=True,
                              text=True,
                              check=False,
                              timeout=120)

    def set_meta(self, key, value):
        (self.stub / "meta" / key).write_text(value, encoding="utf-8")

    def meta(self, key):
        return (self.stub / "meta" / key).read_text(encoding="utf-8")

    def log(self, name):
        path = self.stub / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def tree(self, real, fake):
        """A directory with copies of the `real` files of .buildkite, and the
        `fake` ones (path to content) in place of the files they stand
        for."""
        root = self.tmp / "checkout"
        for rel in real:
            dest = root / ".buildkite" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(_BUILDKITE / rel, dest)
        for rel, body in fake.items():
            dest = root / ".buildkite" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
        return root

    def smoke(self, version=_TEST_VERSION, **env):
        """Run smoke_test_wheels.sh as the pod does: from a checkout that
        PYTHONPATH names, with the image's own vllm on PATH and its own
        copies of the two packages importable. uv and run_benchmark_demo.sh
        are stand-ins. Each run starts as a new pod does: nothing is left of
        an earlier one."""
        shutil.rmtree(self.tmp / "checkout", ignore_errors=True)
        for name in ("uv.log", "demo.log"):
            (self.stub / name).unlink(missing_ok=True)
        self.set_meta("release-version", version)
        self.add_command("uv", _UV)
        self.add_command("vllm", "#!/bin/bash\n")
        for package in ("vllm", "tpu_inference"):
            (self.stub / "image" / package).mkdir(parents=True, exist_ok=True)
            (self.stub / "image" / package / "__init__.py").touch()
        root = self.tree(
            ["release/smoke_test_wheels.sh", "release/wheel_smoke.py"], {
                "release/lib.sh": _FAKE_LIB,
                "scripts/run_benchmark_demo.sh": _FAKE_DEMO,
            })
        return self.bash(str(root / ".buildkite/release/smoke_test_wheels.sh"),
                         cwd=root,
                         **{
                             "PYTHONPATH": str(root),
                             "ARTIFACTS_DIR": "smoke_artifacts",
                             "STUB_PYTHON": sys.executable,
                             "STUB_INSTALL": "full",
                             **env,
                         })


@pytest.fixture
def lane(tmp_path):
    return _Lane(tmp_path)


def _steps(pipeline):
    """The steps of a pipeline file of .buildkite, by key."""
    doc = yaml.safe_load((_BUILDKITE / pipeline).read_text(encoding="utf-8"))
    steps = {}
    for step in doc["steps"]:
        for inner in step.get("steps", [step]):
            steps[inner["key"]] = inner
    return steps


def _smoke_startup_timeout():
    """STARTUP_TIMEOUT_S of smoke_test_wheels.sh, in seconds."""
    script = (_BUILDKITE /
              "release/smoke_test_wheels.sh").read_text(encoding="utf-8")
    found = re.search(r"(?m)^STARTUP_TIMEOUT_S=(\d+)$", script)
    assert found, "smoke_test_wheels.sh sets no STARTUP_TIMEOUT_S"
    return int(found.group(1))


def test_test_version_is_set_once_from_the_checkouts_commit(lane):
    if shutil.which("git") is None:
        pytest.skip("needs git")
    root = lane.tree(["release/lib.sh", "release/set_test_wheel_version.sh"],
                     {})
    git_env = {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull
    }

    def git(*args):
        return subprocess.run([
            "git", "-C",
            str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args
        ],
                              env={
                                  **lane.env,
                                  **git_env
                              },
                              capture_output=True,
                              text=True,
                              check=True).stdout.strip()

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "a commit")
    version = f"0.0.0+g{git('rev-parse', 'HEAD')[:12]}"
    script = str(root / ".buildkite/release/set_test_wheel_version.sh")

    # Run from another directory: the version is the script's checkout's.
    done = lane.bash(script)
    assert done.returncode == 0, done.stderr
    assert lane.meta("release-version") == version
    # Every later wheel step reads it through release_version, and the
    # vllm-tpu build takes it.
    lib = str(root / ".buildkite/release/lib.sh")
    read = lane.bash(
        "-c", 'source "$1" && release_version && '
        'is_test_wheel_version "$(release_version)"', "_", lib)
    assert (read.returncode, read.stdout.strip()) == (0, version)
    # A retried step finds its own version and passes.
    assert lane.bash(script).returncode == 0
    assert lane.meta("release-version") == version
    # A release's version (preflight.sh) is never replaced.
    lane.set_meta("release-version", "1.2.3")
    refused = lane.bash(script)
    assert refused.returncode != 0
    assert "release-version is already 1.2.3" in refused.stderr
    assert lane.meta("release-version") == "1.2.3"


def test_build_tpu_inference_wheel_checks_pypi_unless_told_not_to(lane):
    lane.set_meta("release-version", _TEST_VERSION)
    # A copy, so the script's checkout is a temporary directory.
    root = lane.tree(
        ["scripts/build_tpu_inference_wheel.sh", "release/lib.sh"], {})
    script = str(root / ".buildkite/scripts/build_tpu_inference_wheel.sh")
    # PYTHON=false stops the script where it would make its build venv, so
    # nothing is built and nothing is fetched.
    venv = "could not create a venv"

    skipped = lane.bash(script, "--skip-pypi-check", PYTHON="false")
    assert venv in skipped.stderr
    assert lane.log("curl.log") == ""

    # Without the argument the check runs, as in a release.
    checked = lane.bash(script, PYTHON="false")
    assert venv in checked.stderr
    assert f"/pypi/tpu-inference/{_TEST_VERSION}/json" in lane.log("curl.log")

    unknown = lane.bash(script, "--nope", PYTHON="false")
    assert unknown.returncode != 0
    assert "unknown argument '--nope'" in unknown.stderr


def test_build_vllm_tpu_wheel_takes_a_release_or_a_test_version(lane):
    # A copy with a vLLM pin of its own, so the script's checkout is a
    # temporary directory and no pin is looked up.
    root = lane.tree([
        "scripts/build_vllm_tpu_wheel.sh",
        "scripts/configs/pipeline_config.sh", "release/lib.sh"
    ], {"vllm_lkg.version": "0" * 40 + "\n"})
    script = str(root / ".buildkite/scripts/build_vllm_tpu_wheel.sh")
    refusal = "is not a release version PyPI accepts"
    # What the script says right after it takes the version. It then stops,
    # at the latest where it needs Python 3.12.
    taken = "WARNING: building vLLM some-ref (VLLM_REF_OVERRIDE)"
    env = {"VLLM_REF_OVERRIDE": "some-ref", "PYTHON": "false"}

    for version in ("0.31.0", "0.31.0rc1", _TEST_VERSION):
        done = lane.bash(script, version, **env)
        assert taken in done.stderr, version
        assert refusal not in done.stderr, version
    # Only the test version's form of local version is taken.
    for version in ("0.31", "0.31.0+local", "0.0.0+0123456789ab",
                    "1.0.0+g0123456789ab"):
        done = lane.bash(script, version, **env)
        assert done.returncode != 0
        assert refusal in done.stderr, version
        assert taken not in done.stderr, version


def test_check_wheels_annotates_under_the_given_context(lane):
    # What is under test is the argument and the annotation it names.
    lane.set_meta("release-version", _TEST_VERSION)
    root = lane.tree(["release/check_wheels.sh"],
                     {"release/lib.sh": _FAKE_LIB})
    script = str(root / ".buildkite/release/check_wheels.sh")

    assert lane.bash(script).returncode == 0
    assert "annotate --style info --context release-wheels" in lane.log(
        "agent.log")
    named = lane.bash(script, "--annotation-context", "test-wheels")
    assert named.returncode == 0, named.stderr
    assert "annotate --style info --context test-wheels" in lane.log(
        "agent.log")

    for args, error in (
        (("--annotation-context", ), "--annotation-context needs a name"),
        (("--nope", ), "unknown argument '--nope'"),
    ):
        refused = lane.bash(script, *args)
        assert refused.returncode != 0
        assert error in refused.stderr


def test_release_and_wheel_steps_build_vllm_tpu_with_one_script(lane):
    # The shared step: the build's version, vLLM at VLLM_REF_OVERRIDE if the
    # caller set one, and the artifacts uploaded from the repo root.
    root = lane.tree(
        ["release/lib.sh", "release/build_and_upload_vllm_tpu_wheel.sh"],
        {"scripts/build_vllm_tpu_wheel.sh": _FAKE_BUILD})
    lane.set_meta("release-version", "1.2.3")
    script = str(root /
                 ".buildkite/release/build_and_upload_vllm_tpu_wheel.sh")
    assert lane.bash(script).returncode == 0
    assert lane.bash(script, VLLM_REF_OVERRIDE="abc123").returncode == 0
    assert lane.log("build.log").splitlines() == [
        "version=1.2.3 vllm=pin", "version=1.2.3 vllm=abc123"
    ]
    uploads = [
        line for line in lane.log("agent.log").splitlines()
        if "artifact upload" in line
    ]
    assert uploads[:2] == [
        f"{root}: artifact upload dist/vllm_tpu-*.whl",
        f"{root}: artifact upload dist/vllm_tpu-*.tar.gz",
    ]

    # Both pipelines call it. The wheel steps alone name a vLLM: the one the
    # CI image is built from. The release builds the vllm_lkg.version pin.
    key = "build_vllm_tpu_wheel"
    release = "\n".join(_steps("release/pipeline.yml")[key]["commands"])
    wheel_steps = "\n".join(
        _steps("pipeline_build_wheels.yml")[key]["commands"])
    call = "bash .buildkite/release/build_and_upload_vllm_tpu_wheel.sh"
    assert call in release and call in wheel_steps
    assert "VLLM_REF_OVERRIDE" not in release
    assert ('VLLM_REF_OVERRIDE="$$(buildkite-agent meta-data get '
            'VLLM_COMMIT_HASH)"') in wheel_steps


def test_verify_built_wheel_takes_the_test_version():

    def verify(version):
        name = f"dist/tpu_inference-{version}-py3-none-any.whl"
        with contextlib.redirect_stdout(io.StringIO()):
            wheel_utils.verify_built_wheel(name, version)

    verify(_TEST_VERSION)
    # Why the test version has a "g": an all-digit local part loses its
    # leading zeros, so the wheel's version is no longer the one asked for.
    with pytest.raises(SystemExit):
        verify("0.0.0+000123456789")


def test_smoke_test_serves_the_wheels_from_a_new_venv(lane):
    done = lane.smoke(STUB_RESULT=_ALL_DONE)
    assert done.returncode == 0, done.stderr
    assert "result.json: 20 of 20 requests completed" in done.stdout
    # Once the checks pass, the log names the vllm that serves.
    assert re.search(
        r"(?m)^vllm serve runs from the venv's wheels: \S+/venv/bin/vllm$",
        done.stdout)

    # The wheels of the build, installed as the quickstart says.
    assert "artifact download dist/* ." in lane.log("agent.log")
    venv, install = (line.split() for line in lane.log("uv.log").splitlines())
    assert venv[:3] == ["venv", "--python", "3.12"]
    assert venv[3].endswith("/venv")

    def option(name):
        return install[install.index(name) + 1]

    assert install[:3] == ["pip", "install", "--no-config"]
    assert option("--index-url") == "https://pypi.org/simple"
    assert option("--python") == f"{venv[3]}/bin/python"
    assert option("--find-links").endswith("/dist")
    assert install[-1] == f"vllm-tpu=={_TEST_VERSION}"

    # The server runs outside the checkout, without the image's PYTHONPATH and
    # with the venv's vllm, and gets the smoke test's time to start. Its log
    # and result go where the pod uploads.
    root = str((lane.tmp / "checkout").resolve())
    (demo, ) = lane.log("demo.log").splitlines()
    demo = dict(item.split("=", 1) for item in demo.split())
    assert demo["result_dir"] == f"{root}/smoke_artifacts/wheel_smoke"
    assert demo["server_log"] == f"{demo['result_dir']}/vllm_serve.log"
    assert demo["pythonpath"] == "unset"
    assert demo["timeout"] == str(_smoke_startup_timeout())
    assert demo["vllm"] == f"{venv[3]}/bin/vllm"
    assert not demo["cwd"].startswith(root)


def test_smoke_test_fails_unless_every_request_completes(lane):
    for env, error in (
        ({
            "STUB_RESULT": '{"completed": 19, "num_prompts": 20}'
        }, "result.json: not every request completed"),
            # No request was sent, and a result without the two counts.
        ({
            "STUB_RESULT": '{"completed": 0, "num_prompts": 0}'
        }, "result.json: not every request completed"),
        ({
            "STUB_RESULT": "{}"
        }, "result.json: not every request completed"),
        ({}, "no result file"),
    ):
        failed = lane.smoke(**env)
        assert failed.returncode != 0
        assert error in failed.stderr

    # A failed run_benchmark_demo.sh fails the step with its exit code, before
    # any result is read.
    failed = lane.smoke(STUB_RESULT=_ALL_DONE, STUB_DEMO_EXIT="3")
    assert failed.returncode == 3
    assert "requests completed" not in failed.stdout


def test_smoke_test_serves_nothing_unless_the_venv_has_the_wheels(lane):
    for install, error in (
            # The only vllm on PATH is the image's.
        ("no-cli", f"vllm on PATH is '{lane.stub}/bin/vllm', not the venv's"),
            # The only tpu_inference is the image's.
        ("no-core", "tpu_inference is not installed in the venv "
         f"({(lane.stub / 'image').resolve()}/"),
        ("no-metadata", f"tpu-inference is None, not {_TEST_VERSION}."),
        ("old-core",
         f"tpu-inference is 0.0.0+gffffffffffff, not {_TEST_VERSION}."),
    ):
        failed = lane.smoke(STUB_INSTALL=install, STUB_RESULT=_ALL_DONE)
        assert failed.returncode != 0
        assert error in failed.stderr, install
        assert "Traceback" not in failed.stderr, install
        assert "runs from the venv's wheels" not in failed.stdout
        assert lane.log("demo.log") == ""

    # Wheels of a release version could come from PyPI: nothing is installed.
    failed = lane.smoke(version="1.2.3", STUB_RESULT=_ALL_DONE)
    assert failed.returncode != 0
    assert "'1.2.3' is not a test wheel version" in failed.stderr
    assert lane.log("uv.log") == ""


def test_wheel_smoke_usage_for_a_wrong_command_or_argument_count():
    for args in ((), ("nope", ), ("check_venv", "venv"), ("check_results", "a",
                                                          "b")):
        wrong = subprocess.run([
            sys.executable,
            str(_BUILDKITE / "release/wheel_smoke.py"), *args
        ],
                               capture_output=True,
                               text=True,
                               check=False)
        assert wrong.returncode != 0
        assert wrong.stderr.startswith("Usage: wheel_smoke.py ")


def test_benchmark_demo_keeps_the_result_and_needs_a_healthy_server(lane):
    lane.add_command("vllm", _VLLM)
    lane.add_command("curl", _HEALTH_CURL)
    script = str(_BUILDKITE / "scripts" / "run_benchmark_demo.sh")
    server_log = lane.tmp / "serve.log"

    def run(**env):
        for name in ("vllm.log", "server.pid", "server.gone"):
            (lane.stub / name).unlink(missing_ok=True)
        done = lane.bash(script, SERVER_LOG=str(server_log), **env)
        return done, lane.log("vllm.log").splitlines()

    def server_runs():
        try:
            os.kill(int(lane.log("server.pid")), 0)
        except ProcessLookupError:
            return False
        return True

    # As the dev pipeline runs it: the load's result is not kept.
    done, (serve, bench) = run()
    assert done.returncode == 0, done.stdout
    assert serve == ("serve Qwen/Qwen3-0.6B --port 8000 "
                     "--tensor-parallel-size 2 --max-model-len 1024")
    assert bench.startswith("bench serve --model Qwen/Qwen3-0.6B ")
    assert "--save-result" not in bench
    assert server_log.read_text(encoding="utf-8") == "server log line\n"
    assert not server_runs()

    # As the smoke test runs it.
    done, (_, bench) = run(RESULT_DIR="/results")
    assert done.returncode == 0, done.stdout
    assert bench.endswith(" --save-result --result-dir /results")

    # No load is sent to a server that is not healthy in time, or has died.
    done, calls = run(STUB_HEALTH="down", STARTUP_TIMEOUT_S="0")
    assert done.returncode == 1
    assert "Server is not healthy after 0s" in done.stdout
    assert len(calls) == 1 and not server_runs()
    done, calls = run(STUB_HEALTH="down",
                      STUB_SERVER="dies",
                      STARTUP_TIMEOUT_S="20")
    assert done.returncode == 1
    assert "Server process died" in done.stdout
    assert len(calls) == 1


def test_smoke_step_fits_the_files_around_it(lane):
    steps = _steps("pipeline_build_wheels.yml")
    core, combined, check, smoke = steps.values()
    # The first step sets the version the others read. The three hold no TPU
    # and run on every build with the file.
    assert core["commands"][0] == (
        "bash .buildkite/release/set_test_wheel_version.sh")
    assert [s.get("depends_on") for s in (core, combined, check)
            ] == [None, core["key"], combined["key"]]
    assert not any("if" in step for step in (core, combined, check))

    # The smoke test: after the check, and after the image its pod runs.
    assert smoke["depends_on"] == [check["key"], "build_docker_tpu7x"]
    assert "build_docker_tpu7x" in _steps("pipeline_build.yml")
    # One v7x chip of the kube fleet (kube_suites.sh has the shape).
    v7x = lane.bash(
        "-c", 'source "$1" && set_kube_jax_envs v7 && '
        'echo "${KUBE_SHAPE_SINGLE} ${TPU_VERSION}"', "_",
        str(_BUILDKITE / "scripts" / "kube_suites.sh"))
    env = smoke["env"]
    assert f'{env["SHAPE"]} {env["TPU_VERSION"]}' == v7x.stdout.strip()
    # The server gets its time to start within the run limit, and the launcher
    # stops the run before Buildkite stops the step, whose timeout also covers
    # the wait for the chip.
    startup = _smoke_startup_timeout()
    run_limit = int(env["TPU_MAX_RUNTIME_SECONDS"])
    assert startup < run_limit < smoke["timeout_in_minutes"] * 60


# Buildkite sets BUILDKITE_PULL_REQUEST to "false" on a build that is not a
# pull request's.
_KUBE = {"CI_FLEET": "kube", "BUILDKITE_PULL_REQUEST": "false"}
_MAIN = {**_KUBE, "BUILDKITE_BRANCH": "main"}
_RELEASE = {**_KUBE, "BUILDKITE_BRANCH": "releases/v0.35.0"}
_FEATURE = {**_KUBE, "BUILDKITE_BRANCH": "feature"}
_PULL_REQUEST = {"BUILDKITE_PULL_REQUEST": "42"}
_INTEGRATION = {**_FEATURE, "BUILDKITE_PIPELINE_SLUG": "tpu-vllm-integration"}


@pytest.mark.parametrize("env, runs", [
    pytest.param(_MAIN, True, id="main"),
    pytest.param(_RELEASE, True, id="release branch"),
    pytest.param(_INTEGRATION, True, id="integration pipeline, any branch"),
    pytest.param({
        **_FEATURE,
        **_PULL_REQUEST
    }, False, id="pull request"),
    pytest.param({
        **_MAIN,
        **_PULL_REQUEST
    },
                 False,
                 id="pull request from a branch named main"),
    pytest.param({
        **_RELEASE,
        **_PULL_REQUEST
    },
                 False,
                 id="pull request from a release branch"),
    pytest.param(
        {
            **_FEATURE, "NIGHTLY": "1"
        }, True, id="another branch with NIGHTLY=1"),
    pytest.param({
        **_FEATURE,
        **_PULL_REQUEST, "NIGHTLY": "1"
    },
                 True,
                 id="pull request with NIGHTLY=1"),
    pytest.param({
        **_FEATURE, "NIGHTLY": "1",
        "CI_FLEET": "bare"
    },
                 False,
                 id="another branch with NIGHTLY=1 on bare metal"),
    pytest.param(_FEATURE, False, id="another branch"),
    pytest.param({
        **_KUBE, "BUILDKITE_BRANCH": "releases/v0.35.0-test"
    },
                 False,
                 id="branch named like a release"),
    pytest.param({
        **_KUBE, "BUILDKITE_BRANCH": "releases/v0.035.0"
    },
                 False,
                 id="not a release branch for lib.sh"),
    pytest.param({
        **_MAIN, "CI_FLEET": "bare"
    }, False, id="main on bare metal"),
    pytest.param({
        **_INTEGRATION, "CI_FLEET": "bare"
    },
                 False,
                 id="integration pipeline on bare metal"),
    pytest.param(
        {"BUILDKITE_BRANCH": "main"}, False, id="main, fleet not chosen"),
    pytest.param({
        "CI_FLEET": "kube",
        "BUILDKITE_BRANCH": "main"
    },
                 True,
                 id="main, outside Buildkite"),
])
def test_smoke_test_runs_only_where_a_release_is_checked(lane, env, runs):
    rule = lane.bash("-c", 'source "$1" && runs_wheel_smoke_test', "_",
                     _WHEEL_STEPS, **env)
    assert rule.returncode == (0 if runs else 1), rule.stderr


def test_upload_tells_the_smoke_step_whether_to_run(lane):
    # The upload is a child process, as buildkite-agent is: it sees the
    # variable only if it is exported.
    upload = ("upload_with_priority() { bash -c "
              "'echo \"${RUN_WHEEL_SMOKE_TEST} $*\"' _ \"$@\"; }; "
              'source "$1" && upload_wheel_steps')
    for env, flag in ((_MAIN, 1), ({}, 0)):
        done = lane.bash("-c",
                         upload,
                         "_",
                         _WHEEL_STEPS,
                         JOB_PRIORITY="7",
                         **env)
        assert done.stdout.strip() == (
            f"{flag} .buildkite/pipeline_build_wheels.yml 7"), done.stderr
    # The step reads that variable, and stays out unless it is 1.
    smoke = _steps("pipeline_build_wheels.yml")["smoke_test_wheels"]
    assert smoke["if"] == '"${RUN_WHEEL_SMOKE_TEST:-0}" == "1"'
