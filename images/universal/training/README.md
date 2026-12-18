# Training Runtime Images


These images (CUDA, ROCm, and CPU) are provided exclusively as training runtime images and no longer include an interactive Jupyter workbench environment. **Workbench (Jupyter) support was removed in 3.7 EA** — these images no longer start a JupyterLab server and cannot be selected as workbench images in the dashboard. They are designed for FIPS compliance (best effort) and hermetic builds in downstream Konflux pipelines.

These images are structured to support **hermetic builds** in downstream Konflux/Tekton pipelines:

### Midstream vs Downstream

The same Dockerfile works for both builds using the `DOWNSTREAM` build argument:

```bash
# Midstream build (default) - installs system packages and sets env vars
podman build -t <tag> .

# Downstream build - skips midstream-only sections (base image has them)
podman build --build-arg DOWNSTREAM=true -t <tag> .
```

When `DOWNSTREAM=true`:
- DNF package installations are skipped (AIPCC base images include all required system packages)
- The native-library COPY stage is still used (the AIPCC base is its source)
- Environment variables are still set (safe, may be overridden by downstream base image)

**Midstream base images** (from `opendatahub-io/base-containers`) are CentOS Stream 9 based and use free OS repositories — no entitlement certificates are needed. They pre-install the accelerator toolchain (CUDA toolkit and nvcc, or the ROCm stack) but are leaner than the AIPCC downstream bases, so the Dockerfiles install the remaining runtime libraries via DNF and copy a small set of native libraries from the AIPCC base (see below).

**Downstream base images** (AIPCC channel bases) already include:
- CUDA/ROCm development tools and libraries
- RDMA/InfiniBand packages
- Triton-specific environment variables (`TRITON_PTXAS_PATH`, etc.)
- Properly configured `PATH`, `LD_LIBRARY_PATH`, `CPATH`

---

## Security and Trust Model

See the repository [SECURITY.md](../../../SECURITY.md) for the full policy. In summary:

- These images are execution environments: customers run their own code and choose which data, models, and artifacts that code operates on.
- Loading untrusted model checkpoints, serialized models, or configuration files is a customer trust decision, not a vulnerability in these images. We do not guarantee that artifacts a customer chooses to load are safe.
- We do address vulnerabilities in the software we ship and the dependencies we pre-install.

## Image and Runtime Naming Policy

Going forward, we provide **one ClusterTrainingRuntime and one runtime image per accelerator type** per runtime flavour (e.g. `-cpu`, `-cuda`, `-rocm` variants), rather than onboarding a new image/runtime per release or dependency version:

- Image and runtime names must never encode package or dependency versions. Names like `universal-training-cuda` are correct; names like `th-torch-cuda-py312` are legacy.
- Existing versioned image directories in this repository are legacy and remain only until they age out. Do not create new ones.
- Dependencies are updated in place to address CVEs; the image tag (not the name) identifies the release a customer is running.
- ClusterTrainingRuntimes are updated as part of a release upgrade: TrainJobs created after an upgrade use the new image automatically. To continue using an image from a previous release, customers may either create a custom ClusterTrainingRuntime or override the image per TrainJob via `spec.trainer.image`.
- The contents of each supported image are documented in the [supported configuration documentation](https://access.redhat.com/articles/rhoai-supported-configs-3.x).

---

## Image Flavors

| Flavor | Directory (legacy names) | Use Case |
|--------|-----------|----------|
| **CUDA** | `th-torch-cuda-py312/` | NVIDIA GPU training |
| **ROCm** | `th-torch-rocm-py312/` | AMD GPU training |
| **CPU** | `th-torch-cpu-py312/` | CPU-only training |

All flavors include:
- **Training Hub** with LoRA support
- **PyTorch**
- **Python 3.12**

### CUDA Image
- CUDA
- Flash Attention
- Mamba SSM, Causal Conv1d
- DeepSpeed, Liger Kernel
- CUDA-aware OpenMPI and UCX for multi-node MPI workloads
- NCCL for multi-GPU/multi-node training

### ROCm Image
- ROCm
- Flash Attention (ROCm build)
- DeepSpeed
- RCCL for multi-GPU/multi-node training

### CPU Image
- Optimized for CPU-only workloads
- NumPy, Numba optimizations
- No GPU-specific packages

---

## Runtime-Only Behavior

These images execute only the training command supplied by the workload:

```bash
# Runs the training command directly
podman run <image> torchrun --nproc_per_node=2 train.py

# No command → the container fails to start (this is by design):
# the images clear the base's S2I ENTRYPOINT/CMD, so no command means
# nothing to execute — the workload must supply the command.
```

The images set `ENTRYPOINT []` and `CMD []` to clear the midstream base's S2I defaults. A runtime spec that omits the command fails immediately instead of silently starting a workbench or an S2I usage script.

---

## CVE Fixes — Python dependency updates

The training images install Python packages from a **private AIPCC PyPI index** (not public PyPI). The midstream base's `pip.conf` points at public PyPI (and PyTorch wheel indexes), so the Dockerfiles suppress it (`PIP_CONFIG_FILE=/dev/null`) and pass the channel's `--index-url` explicitly on `pip install`. The `--index-url` line at the top of `requirements.txt` documents which channel the pins were resolved against:

| Flavor | AIPCC channel | torch |
|--------|---------------|-------|
| CUDA   | `cuda13.0-torch2.13-el9.8` | 2.13.0 (CUDA 13.0) |
| CPU    | `cpu-torch2.13-el9.8`      | 2.13.0 |
| ROCm   | `rocm7.14-torch2.12-el9.8` | 2.12.0 (ROCm 7.14) |

### Native libraries: DNF vs AIPCC-base COPY

The AIPCC channel wheels are built against RHEL's AI repos (`el9ai`), which carry native libraries that UBI9 / CentOS Stream 9 repos do not. The Dockerfiles follow one rule:

- **DNF** for everything c9s provides with the exact soname the wheels need: OpenBLAS variants (the `threads`/`serial64` variants live in **CRB** — `--enablerepo=crb`), `numactl`, `libgfortran`, `snappy`, `utf8proc`, `pmix`, `hwloc-libs`, `lcms2`, `openjpeg2`, and `openmpi` (the channel torch wheels link `libmpi.so.40` / `libmpi_cxx.so.40`).
- **COPY from the AIPCC base** for the `el9ai`-only set the wheels hard-link: `libthrift-0.24.0.so` and `libre2.so.9` (pyarrow), `libzmq.so.5` (pyzmq/vllm, CUDA), `libnccl.so.2` 2.30.x (the torch 2.13 CUDA wheel needs symbols like `ncclCommResume` that the midstream base's `libnccl` 2.28.3 lacks), `libhdf5.so.310` + `libsz.so.2` (h5py, ROCm), and `libjemalloc.so.2` (the RHELAI-2417 pyarrow TLS workaround, ROCm).

The soname matters, not just the package name: a c9s package with a different soname (e.g. an older hdf5) would install cleanly but still break imports. When adding a wheel that links new system libraries, check its `DT_NEEDED` entries (`readelf -d`) and verify the exact soname resolves in the built image.

### Determining the fix version

**Do NOT rely on the CVE description text to determine affected versions.** The description often mentions only the version where the vulnerability was discovered (e.g., "version 5.2.0"), but the actual affected range may be much wider.

Check the **Product Status** field in the official CVE record at `https://www.cve.org/CVERecord?id=<CVE-ID>`. This field states the authoritative affected version range (e.g., "affected before 5.5.0"). The fix version must be **at or above** the boundary stated in the product status — not just one patch above the version mentioned in the description.

### Scope discipline

Each CVE ticket targets a **single container image** identified by the image name in the ticket summary (e.g., `rhoai/odh-training-cuda124-torch25-py311-rhel9`). When fixing a CVE:

- **Only modify files in the image directory that matches the ticket's target image.** Do not touch other image directories, even if they have the same vulnerability — those are tracked by separate tickets.
- Map the image name to its directory: `odh-th*` maps to `images/universal/training/`.
- If the image name does not map to any existing directory, flag it — do not modify unrelated directories as a substitute.

### Updating the dependency

When fixing a CVE that requires bumping a Python dependency version:

1. **Do NOT assume the upstream fix version is available.** The private index may not mirror every version from public PyPI.
2. **Query the index to find available versions.** Read the `--index-url` from the top of the affected image's `requirements.txt`, then fetch `{index-url}/{package}/` to find which versions are available. Use version-aware sorting when listing — a plain string sort puts `2026.9.4` after `2026.10.19` and hides newer builds.
3. **If the package is a direct dependency** listed in `pyproject.toml`, update the version constraint there and **regenerate `requirements.txt`** using `uv pip compile` with the channel index URL (see [Regenerate Requirements](#regenerate-requirements) below). **Important:** after regenerating, verify `requirements.txt` contains exactly one `--index-url=<AIPCC_INDEX_URL>` line — depending on the variant's `[tool.uv.pip] emit-index-url` setting, uv may emit the line itself or omit it (the cuda variant omits it; restore the line manually if absent, and de-duplicate if it emitted one). This line documents which channel the pins were resolved against; the Dockerfile's `pip install` passes it explicitly (with `PIP_CONFIG_FILE=/dev/null` suppressing the midstream base's public-PyPI `pip.conf`), so the header and the build stay in sync.
4. **If the package is a transitive dependency** (only in `requirements.txt`, not in `pyproject.toml`), update the pinned version directly in `requirements.txt` using the exact pin format (`package==x.y.z`).
5. **Use compatible release constraints** when adding or updating constraints in `pyproject.toml`. Use `~=X.Y.Z` (equivalent to `>=X.Y.Z,<X.(Y+1).0`) to pin to the current minor series (e.g., `~=3.14.0`). Unbounded `>=X.Y.Z` allows silent upgrades on lock refresh that may introduce new vulnerabilities.

---

## How to Update

Both scenarios require coordination with:
- **AIPCC team** - to get the new index with required packages
- **Notebooks team** - to get the new base image built on top of AIPCC base
- **Training Hub** - dependencies defined in `training-hub` must be available in the AIPCC index

### Training Hub Alignment

The `training-hub` package has its own `pyproject.toml` with dependencies. These dependencies **must be available** in the AIPCC index used by the images. When updating:

1. Check `training-hub`'s dependencies and their version constraints
2. Ensure all transitive dependencies are available in the target AIPCC index
3. If `training-hub` requires a package not in AIPCC, request it from the AIPCC team before updating the images
4. Version constraints in the image's `pyproject.toml` should be compatible with what `training-hub` expects

### Scenario 1: Minor Dependency Update

Update to dependencies **other than** CUDA, ROCm, PyTorch, or Training Hub.

**Same folder, updated files:**

1. Check `training-hub`'s dependencies - ensure new versions are compatible
2. Coordinate with AIPCC team for the new index containing updated packages
3. Coordinate with Notebooks team for the new base image
4. Update `Dockerfile` - change base image reference
5. Update `pyproject.toml` - adjust version constraints as needed
6. Regenerate `requirements.txt` (then verify the `--index-url` header line — see CVE fixes above):
   ```bash
   uv pip compile \
     --index-url=<AIPCC_CHANNEL_INDEX_URL> \
     --python-platform=linux \
     --python-version=<PYTHON_VERSION> \
     -o requirements.txt \
     pyproject.toml
   ```
7. If a dependency is not available in AIPCC, request it from the AIPCC team
8. Build and test

### Scenario 2: Major Version Bump (CUDA / ROCm / PyTorch / Training Hub)

**No new folder.** Per the [naming policy](#image-and-runtime-naming-policy), each accelerator variant has a single image directory that is updated in place -- we do not create a new directory for a new CUDA, ROCm, PyTorch, Training Hub, or Python version, and we do not onboard a new image per release.

1. Check `training-hub`'s dependencies - ensure all are available in the target AIPCC index
2. Coordinate with AIPCC team for the new index with updated major packages
3. Coordinate with Notebooks team for the new base image
4. Update the existing image directory in place:
   - `Dockerfile` - update base image, package versions
   - `pyproject.toml` - update dependencies to match `training-hub` requirements
   - Native-library list (DNF packages and AIPCC-base COPYs) if the wheels'
     linked sonames changed — see [Native libraries](#native-libraries-dnf-vs-aipcc-base-copy)
5. Regenerate `requirements.txt` with new AIPCC index
6. Build and test

**Note:** This policy is not being back-ported. The existing versioned image
directories (e.g. `th-torch-cuda-py312/`) are legacy -- they keep their current
names and continue to receive dependency updates while they are listed in the
[supported configuration documentation](https://access.redhat.com/articles/rhoai-supported-configs-3.x).
Retirement of an image is announced in the release notes of the release where
it is no longer included. Do not rename legacy directories or create new
directories following the old convention.

---

## Build Commands

### Local Build (Midstream)

The midstream base images (UBI9 / CentOS Stream 9) use free OS repositories —
no entitlement certificates are needed. The CPU and CUDA images build OpenMPI
from a **vendored `openmpi-4.1.6.tar.gz` committed to this repository** (the
upstream CDN blocks downloads from build containers, and Konflux builds from
a bare git checkout — an untracked tarball would break every automated
build). Each Dockerfile verifies the tarball against its pinned
`OPENMPI_SHA256` at build time:

```bash
cd <image-directory>
podman build -t <tag> .
```

### Downstream Build (Konflux)

```bash
cd <image-directory>
podman build --build-arg DOWNSTREAM=true --build-arg BASE_IMAGE=<aipcc-base-image> -t <tag> .
```

### Regenerate Requirements

```bash
cd <image-directory>
uv pip compile \
  --index-url=<AIPCC_CHANNEL_INDEX_URL> \
  --python-platform=linux \
  --python-version=<PYTHON_VERSION> \
  -o requirements.txt \
  pyproject.toml
# then verify exactly one --index-url line at the top (documents the channel; see CVE fixes above)
```

**When the channel itself changes** (not just a package bump), the channel URL lives in **three places** and all must be updated together:

1. `requirements.txt` — the `--index-url` header (regenerated by the command above)
2. `Dockerfile` — the explicit `--index-url` passed to `pip install`
3. `pyproject.toml` — the `[tool.uv] index-url` setting uv resolves against

`make verify-universal-requirements` cross-checks the first two and fails the build on a mismatch; the `pyproject.toml` setting has no automated check, so verify it manually.

### Verify Universal Requirements

From the repository root:

```bash
UV_SYSTEM_CERTS=true make verify-universal-requirements
```

The AIPCC PyPI index may be reachable through different endpoints depending on the network. Some environments present a certificate chain rooted in an internal CA that is available in the platform trust store but not in `uv`'s default bundled CA set. In that case, `uv` can report `UnknownIssuer`. `UV_SYSTEM_CERTS=true` tells `uv` to use the platform certificate store instead. Environments that reach the index through a publicly trusted endpoint do not need this setting. Set the same variable when running `uv pip compile` locally if it reports the same TLS error.

---

## Environment Variables (Midstream)

For CUDA images, the following environment variables are set for Triton JIT compilation:

```dockerfile
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH} \
    CPATH=/usr/local/cuda/include:${CPATH} \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    TRITON_CUOBJDUMP_PATH=/usr/local/cuda/bin/cuobjdump \
    TRITON_NVDISASM_PATH=/usr/local/cuda/bin/nvdisasm
```

For ROCm images:

```dockerfile
ENV ROCM_HOME=/opt/rocm/core \
    HIP_PATH=/opt/rocm/core \
    PATH=/opt/rocm/core/bin:/opt/rocm/core/hip/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/rocm/core/lib:/opt/rocm/core/lib64:${LD_LIBRARY_PATH}
```

**Note:** These environment variables are set in both midstream and downstream builds (they're safe defaults). AIPCC base images may override these with optimized values.

---

## File Structure

```
<image-directory>/
├── Dockerfile              # Multi-stage build with DOWNSTREAM arg for conditional sections
├── pyproject.toml          # Python dependencies (what we add on top of base)
├── requirements.txt        # Locked dependency pins (from the AIPCC channel; --index-url header)
├── LICENSE.md              # License file
├── openmpi-4.1.6.tar.gz    # (CPU/CUDA) vendored OpenMPI source, checksum-verified at build time
├── openshift-uid-exec.sh   # (CUDA) MPI launcher wrapper for arbitrary OpenShift UIDs
├── mpiuser-sshd.conf       # (CUDA) sshd config for MPI multi-node launches
```

The former `entrypoint-universal.sh`, `cuda.repo` and `mellanox.repo` files
were removed: the images are runtime-only (`ENTRYPOINT []` / `CMD []`), and
the midstream bases ship the accelerator toolchain, so no extra DNF repo
files are needed.
