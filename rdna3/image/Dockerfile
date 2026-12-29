# DeepSeek-V4.1-Flash-1214 on eight gfx1100 cards. Build with rdna3/image/build.sh, which prepares the context (app/, bundle/).
# Everything fetched here is pinned: the base by digest, Ubuntu by snapshot date, AMD's packages by version, wheels by SHA-256.
FROM ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f AS base
ENV DEBIAN_FRONTEND=noninteractive
# The base has no CA certificates and the snapshot server is https only, so the first install cannot check the server's
# certificate. apt still checks the archive's signature against the keyring in the base.
RUN set -eu; \
    for s in jammy jammy-updates jammy-security; do \
        echo "deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/20261216T000000Z $s main universe"; \
    done > /etc/apt/sources.list; \
    apt-get -o Acquire::https::Verify-Peer=false update; \
    apt-get -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates; \
    rm -rf /var/lib/apt/lists/*

FROM base AS wheels
COPY app/rdna3/image/requirements.lock /requirements.lock
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && python3 -m pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: --target /site -r /requirements.lock

FROM base
ADD --checksum=sha256:2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b --chmod=644 \
    https://repo.radeon.com/rocm/rocm.gpg.key /etc/apt/keyrings/rocm.asc
RUN set -eu; \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/7.1 jammy main" > /etc/apt/sources.list.d/rocm.list; \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/graphics/7.1/ubuntu jammy main" >> /etc/apt/sources.list.d/rocm.list; \
    r=70100-20~22.04; g=70100-2238427.22.04; \
    apt-get update; \
    apt-get install -y --no-install-recommends python3 \
        hipblas=3.1.0.$r hip-runtime-amd=7.1.25424.$r rocblas=5.1.0.$r rocsolver=3.31.0.$r hipblaslt=1.1.0.$r \
        rocm-core=7.1.0.$r hsa-rocr=1.18.0.$r rocminfo=1.0.0.$r comgr=3.0.0.$r rocprofiler-register=0.6.0.$r \
        roctracer=4.1.70100.$r \
        amdgpu-core=1:7.1.$g libdrm-amdgpu-common=1.0.0.$g libdrm2-amdgpu=1:2.4.125.$g libdrm-amdgpu-amdgpu1=1:2.4.125.$g; \
    rm -rf /var/lib/apt/lists/*
COPY --from=wheels /site /opt/dsv41/site
COPY app /opt/dsv41/app
COPY bundle /opt/dsv41/bundle
ENV PYTHONPATH=/opt/dsv41/site PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# no GPU needed: the bundle's files, its libraries, the ROCm version and the gfx1100 kernel files; then the server's imports
RUN python3 /opt/dsv41/bundle/bundle.py check /opt/dsv41/bundle && python3 /opt/dsv41/app/serve/server.py --help > /dev/null
WORKDIR /opt/dsv41/app
EXPOSE 8080
ENTRYPOINT ["python3", "/opt/dsv41/app/rdna3/image/entrypoint.py"]
CMD ["serve"]
