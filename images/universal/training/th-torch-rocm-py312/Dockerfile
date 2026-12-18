# ROCm Training Runtime Image Dockerfile
#
# FIPS-friendly Features:
# - Build tools are isolated in intermediate stage
# - Final image contains only runtime dependencies
# - Uses pip install (additive) to preserve base image packages
#
# Build Modes:
# - Midstream (default): DOWNSTREAM=false - installs system packages and sets env vars
# - Downstream: DOWNSTREAM=true - skips midstream-only sections (base image has them)

################################################################################
# Build Arguments
################################################################################
# Midstream base image from opendatahub-io/base-containers, pinned by
# date-based tag + digest. The base's pip.conf defaults to public PyPI +
# PyTorch ROCm wheels; the --index-url line in requirements.txt redirects
# pip to the AIPCC content channel for this image's pinned dependencies.
ARG BASE_IMAGE=quay.io/opendatahub/odh-midstream-rocm-base-7-14:1.20261215.0@sha256:110fc911705d0ccf6e9110a2e7fb05f560a799b43853d96a10fa8143545d524d
ARG PYTHON_VERSION=3.12
ARG DOWNSTREAM=false

################################################################################
# Build Stage - Install Python Dependencies
################################################################################
FROM ${BASE_IMAGE} AS builder

USER 0
WORKDIR /tmp/deps

# Copy requirements files
COPY --chown=1001:0 pyproject.toml requirements.txt ./

# Switch to user 1001 for pip installations
USER 1001
WORKDIR /opt/app-root/src

# Install pinned dependencies. The midstream base's pip.conf points at
# public PyPI; the --index-url line in requirements.txt overrides it to
# pull from the AIPCC content channel.
# PIP_CONFIG_FILE=/dev/null suppresses the base image's pip.conf, which
# adds public PyPI / PyTorch wheel indexes as extra-index-url. Without this,
# pip could resolve packages from those indexes instead of the AIPCC channel.
RUN PIP_CONFIG_FILE=/dev/null pip install --no-cache-dir --no-deps \
    --index-url=https://packages.redhat.com/api/pypi/public-rhai/rocm7.14-torch2.12-el9.8/simple/ \
    -r /tmp/deps/requirements.txt

# Fix permissions for OpenShift
ARG PYTHON_VERSION
USER 0
RUN chmod -R g+w /opt/app-root/lib/python${PYTHON_VERSION}/site-packages \
 && fix-permissions /opt/app-root -P

# Clean up
RUN rm -rf /tmp/deps

################################################################################
# Final Stage - FIPS-friendly Runtime
################################################################################
# Copy native libraries from the AIPCC base that the channel wheels link
# against but c9s repos do not provide: thrift and re2 (pyarrow), libhdf5
# (h5py), and libjemalloc (the RHELAI-2417 pyarrow TLS workaround above).
FROM quay.io/aipcc/base-images/rocm7.14-torch2.12-el9.8:rocm7.14-torch2.12-1797306650@sha256:2bd6cd75af7be67cbf646a3374e230050f65f1e905430e393e97cdc76fcd0d79 AS thrift-source

FROM ${BASE_IMAGE} AS final

LABEL name="th-torch-rocm-py312" \
      summary="ROCm 7.14 Python 3.12 Training Hub 12 PyTorch 2.12.0 image on UBI9" \
      description="ROCm training image - runtime ML stack on UBI9" \
      io.k8s.display-name="ROCm Python 3.12 Training Runtime Image" \
      io.k8s.description="ROCm training image: runtime by default."

USER 0
WORKDIR /opt/app-root/src

################################################################################
# MIDSTREAM ONLY: Environment variables and system packages
# Controlled by ARG DOWNSTREAM (default: false)
# - DOWNSTREAM=false (midstream): Installs ROCm dev tools, RDMA packages, sets env vars
# - DOWNSTREAM=true: Skips this section (AIPCC base image has everything pre-configured)
################################################################################
ARG DOWNSTREAM

# ROCm 7.14 environment variables
# ROCM_HOME=/opt/rocm/core per ROCm 7.14 layout (backward compat symlinks at /opt/rocm/)
ENV ROCM_HOME=/opt/rocm/core \
    HIP_PATH=/opt/rocm/core \
    PATH=/opt/rocm/core/bin:/opt/rocm/core/hip/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/rocm/core/lib:/opt/rocm/core/lib64:${LD_LIBRARY_PATH}

# PyArrow TLS workaround (RHELAI-2417). libjemalloc.so.2 is copied from the
# AIPCC base below - c9s repos do not ship jemalloc.
ENV LD_PRELOAD=/usr/lib64/libjemalloc.so.2

# The channel torch wheel links libmpi.so.40 / libmpi_cxx.so.40, provided by
# the openmpi package installed below (4.1.6 from c9s AppStream). Without
# this entry, `import torch` fails with "libmpi_cxx.so.40: cannot open
# shared object file". No MPI launcher is exposed — the ROCm image is not
# used for MPI workloads.
ENV LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:${LD_LIBRARY_PATH}

# System packages (MIDSTREAM ONLY - skipped when DOWNSTREAM=true)
# ROCm packages are provided by the base image. openmpi provides the
# libmpi.so.40 / libmpi_cxx.so.40 sonames the channel torch wheel links
# against. CRB provides the threads/serial64 OpenBLAS variants; snappy,
# utf8proc and thrift/re2 satisfy pyarrow's native dependencies from the
# AIPCC channel.
RUN if [ "${DOWNSTREAM}" != "true" ]; then \
    echo "MIDSTREAM BUILD: Installing system packages..." && \
    dnf install -y --setopt=install_weak_deps=False --enablerepo=crb \
        perl \
        mesa-libGL \
        skopeo \
        openmpi \
        openblas-openmp \
        openblas-threads \
        openblas-serial \
        openblas-openmp64 \
        openblas-threads64 \
        openblas-serial64 \
        numactl \
        numactl-libs \
        libgfortran \
        libquadmath \
        libgomp \
        libevent \
        libibverbs-utils \
        infiniband-diags \
        libibumad \
        librdmacm \
        librdmacm-utils \
        rdma-core \
        hwloc-libs \
        pmix \
        protobuf \
        snappy \
        utf8proc \
        lcms2 \
        openjpeg2 && \
    dnf clean all && rm -rf /var/cache/dnf/* && \
    # Backward compat symlinks for /opt/rocm
    ln -sfn /opt/rocm/core/include /opt/rocm/include && \
    ln -sfn /opt/rocm/core/lib /opt/rocm/lib && \
    ln -sfn /opt/rocm/core/bin /opt/rocm/bin && \
    ln -sfn /opt/rocm/core/share /opt/rocm/share; \
else \
    echo "DOWNSTREAM BUILD: Skipping system packages (provided by base image)"; \
fi
################################################################################
# END MIDSTREAM ONLY
################################################################################

# Copy Python site-packages and CLI entry points from builder stage
ARG PYTHON_VERSION
COPY --from=builder /opt/app-root/lib/python${PYTHON_VERSION}/site-packages /opt/app-root/lib/python${PYTHON_VERSION}/site-packages
COPY --from=builder /opt/app-root/bin /opt/app-root/bin

# Copy native libraries from the AIPCC base (see note above)
COPY --from=thrift-source /usr/lib64/libthrift-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libthriftnb-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libthriftz-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libre2.so.9 /usr/lib64/
COPY --from=thrift-source /usr/lib64/libjemalloc.so.2 /usr/lib64/
# h5py links the hdf5 1.14 sonames; c9s does not ship hdf5 or szip
# (libsz.so.2 is a hard NEEDED entry of libhdf5).
COPY --from=thrift-source /usr/lib64/libhdf5.so.310 /usr/lib64/
COPY --from=thrift-source /usr/lib64/libhdf5_hl.so.310 /usr/lib64/
COPY --from=thrift-source /usr/lib64/libsz.so.2 /usr/lib64/

# Drop uv inherited from the midstream base (embedded emSign CAs,
# RHAI-23454 / CVE-2026-114406).
RUN rm -f /opt/app-root/bin/uv

# Copy license file
COPY LICENSE.md /licenses/rocm-license.md

# Copy entrypoint

# Fix permissions for OpenShift (final stage)
RUN fix-permissions /opt/app-root -P \
 && chmod -R g+w /opt/app-root/lib/python${PYTHON_VERSION}/site-packages

# Runtime workaround for the AMD SMI / legacy ROCm SMI rsmi_init symbol collision.
# Load AMD SMI before Torch's dependencies so torchrun GPU auto-detection works.
RUN test -r "${ROCM_HOME}/lib/libamd_smi.so.26"
ENV LD_PRELOAD="${LD_PRELOAD}:${ROCM_HOME}/lib/libamd_smi.so.26"

# Replace compromised vendored roots with the clean system trust bundle
# (RHAI-50506 / CVE-2026-114406 eMudhra).
RUN set -eu; \
    system_bundle=/etc/pki/tls/certs/ca-bundle.crt; \
    for bundle in \
        /opt/app-root/lib/python${PYTHON_VERSION}/site-packages/pip/_vendor/certifi/cacert.pem \
        /opt/app-root/lib/python${PYTHON_VERSION}/site-packages/certifi/cacert.pem; do \
        cp "$system_bundle" "$bundle"; \
        [ "$(sha256sum < "$system_bundle")" = "$(sha256sum < "$bundle")" ]; \
    done

USER 1001
WORKDIR /opt/app-root/src

# Clear the base image's S2I entrypoint/CMD — this is a runtime-only image.
ENTRYPOINT []
CMD []

