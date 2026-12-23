# TH CPU Training Runtime Image Dockerfile (torch 2.13.0)
#
# FIPS-friendly Features:
# - Build tools are isolated in intermediate stage
# - Final image contains only runtime dependencies
# - Uses pip install (additive) to preserve base image packages
#
# Build Modes:
# - Midstream (default): DOWNSTREAM=false - installs system packages
# - Downstream: DOWNSTREAM=true - skips midstream-only sections (base image has them)

################################################################################
# Build Arguments
################################################################################
# Midstream base image from opendatahub-io/base-containers, pinned by
# date-based tag + digest. The base's pip.conf defaults to public PyPI +
# PyTorch CPU wheels; the --index-url line in requirements.txt redirects
# pip to the AIPCC content channel for this image's pinned dependencies.
ARG BASE_IMAGE=quay.io/opendatahub/odh-midstream-python-base-3-12:1.20261215.0@sha256:4889c4797b6e66c2222bf3b194dda33bc58eb9f84259e3ac4773f301e33f9a7d
ARG PYTHON_VERSION=3.12
ARG DOWNSTREAM=false
ARG OPENMPI_VERSION=4.1.6
ARG OPENMPI_SHA256=44da277b8cdc234e71c62473305a09d63f4dcca292ca40335aab7c4bf0e6a566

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
    --index-url=https://packages.redhat.com/api/pypi/public-rhai/cpu-torch2.13-el9.8/simple/ \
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
# Copy thrift from the AIPCC base (not available in UBI9 repos; pyarrow
# from the AIPCC channel links against this specific version)
FROM quay.io/aipcc/base-images/cpu-torch2.13-el9.8:cpu-torch2.13-1797045641@sha256:9200130e4e30418ff85813898c4d2610b06cea7b23c48c70512118dc8ccc90c9 AS thrift-source

FROM ${BASE_IMAGE} AS final

LABEL name="th-torch-cpu-py312" \
      summary="CPU Python 3.12 Training Hub 12 PyTorch 2.13.0 image on UBI9" \
      description="CPU training image - runtime ML stack on UBI9" \
      io.k8s.display-name="CPU Python 3.12 Training Runtime Image" \
      io.k8s.description="CPU training image: runtime by default."

USER 0
WORKDIR /opt/app-root/src

################################################################################
# MIDSTREAM ONLY: System packages
# Controlled by ARG DOWNSTREAM (default: false)
# - DOWNSTREAM=false (midstream): Installs system packages
# - DOWNSTREAM=true: Skips this section (AIPCC base image has everything pre-configured)
################################################################################
ARG DOWNSTREAM

RUN if [ "${DOWNSTREAM}" != "true" ]; then \
    echo "MIDSTREAM BUILD: Installing system packages..." && \
    dnf install -y --setopt=install_weak_deps=False \
        perl \
        mesa-libGL \
        skopeo \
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
        utf8proc \
        lcms2 \
        openjpeg2 && \
    dnf clean all && rm -rf /var/cache/dnf/*; \
else \
    echo "DOWNSTREAM BUILD: Skipping system packages (provided by base image)"; \
fi
################################################################################
# END MIDSTREAM ONLY
################################################################################

# Copy Python site-packages and CLI entry points from builder stage
# This excludes any build artifacts (FIPS friendly)
ARG PYTHON_VERSION
COPY --from=builder /opt/app-root/lib/python${PYTHON_VERSION}/site-packages /opt/app-root/lib/python${PYTHON_VERSION}/site-packages
COPY --from=builder /opt/app-root/bin /opt/app-root/bin

# polyfile-weave registers cv2.typing stubs that trigger import cv2 during
# pkgutil scanning in multiprocessing.spawn, which fails on UBI9
RUN pip uninstall --yes polyfile-weave

# OpenMPI is not in UBI9 repos; build it from source (same pattern as the
# CUDA variant, minus the CUDA flags). Installed to /usr/lib64/openmpi.
# The tarball is pre-downloaded (COPY) because the S3 CDN blocks downloads
# from inside buildah build containers.
COPY openmpi-4.1.6.tar.gz /tmp/openmpi.tar.gz
ARG OPENMPI_VERSION
ARG OPENMPI_SHA256
RUN dnf install -y --setopt=install_weak_deps=False \
        gcc \
        gcc-c++ \
        make \
        perl \
        tar \
        gzip \
        libevent-devel \
        zlib-devel \
 && echo "${OPENMPI_SHA256}  /tmp/openmpi.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/openmpi.tar.gz -C /tmp \
 && cd "/tmp/openmpi-${OPENMPI_VERSION}" \
 && ./configure --prefix=/usr/lib64/openmpi \
        --with-libevent=external \
        --enable-mpi1-compatibility \
 && make -j"$(nproc)" install \
 && rm -rf /tmp/openmpi.tar.gz "/tmp/openmpi-${OPENMPI_VERSION}" \
 && /usr/lib64/openmpi/bin/mpirun --version | grep -F "mpirun (Open MPI) ${OPENMPI_VERSION}"

# Copy thrift libraries from the AIPCC base (pyarrow dependency)
COPY --from=thrift-source /usr/lib64/libthrift-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libthriftnb-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libthriftz-0.24.0.so /usr/lib64/
COPY --from=thrift-source /usr/lib64/libre2.so.9 /usr/lib64/
COPY --from=thrift-source /usr/lib64/libsnappy.so.1 /usr/lib64/

# SSH server for MPI remote launch
RUN dnf install -y --setopt=install_weak_deps=False openssh-server && dnf clean all \
 && mkdir -p /var/run/sshd /home/mpiuser/.openmpi

COPY mpiuser-sshd.conf /home/mpiuser/.sshd_config

# The wrapper handles arbitrary OpenShift UIDs before launching MPI.
COPY --chmod=0755 openshift-uid-exec.sh /usr/local/bin/openshift-uid-exec.sh
RUN ln -sfn openshift-uid-exec.sh /usr/local/bin/mpirun \
 && ln -sfn openshift-uid-exec.sh /usr/local/bin/mpiexec \
 && ln -sfn openshift-uid-exec.sh /usr/local/bin/uid_entrypoint.sh \
 && ln -sfn /usr/lib64/openmpi/bin/orted /usr/bin/orted \
 && ln -sfn /usr/lib64/openmpi/bin/mpiexec /usr/bin/mpiexec \
 && if [ ! -e /usr/local/bin/python ]; then \
      printf '#!/bin/sh\nexec /opt/app-root/bin/python "$@"\n' > /usr/local/bin/python \
      && chmod 0755 /usr/local/bin/python; \
    fi \
 && grep -qxF 'LD_LIBRARY_PATH=/usr/lib64/openmpi/lib' /etc/environment \
    || echo 'LD_LIBRARY_PATH=/usr/lib64/openmpi/lib' >> /etc/environment \
 && chgrp -R 0 /home/mpiuser && chmod -R g=u /home/mpiuser \
 && chmod g=u /etc/passwd

ENV MPI_HOME=/usr/lib64/openmpi \
    PATH=/usr/local/bin:/usr/lib64/openmpi/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:${LD_LIBRARY_PATH}

# Drop uv inherited from the midstream base (embedded emSign CAs,
# RHAI-23454 / CVE-2026-114406).
RUN rm -f /opt/app-root/bin/uv /opt/app-root/bin/uvx

# Copy license file
COPY LICENSE.md /licenses/cpu-license.md

# Copy entrypoint

# Fix permissions for OpenShift (final stage)
RUN fix-permissions /opt/app-root -P \
 && chmod -R g+w /opt/app-root/lib/python${PYTHON_VERSION}/site-packages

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
