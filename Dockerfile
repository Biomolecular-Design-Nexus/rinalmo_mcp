FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): MCP server, job scripts (RINALMO_PYTHON defaults to /app/env/bin/python)
# and the RiNALMo model stack. CUDA torch wheels bundle their own runtime; run with --gpus all.
RUN mamba create -y -p /app/env python=3.11 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
RUN /app/env/bin/pip install --no-cache-dir \
      numpy==1.26.4 fastmcp==2.14.1 mcp==1.25.0 pydantic-settings==2.12.0 loguru==0.7.3 \
      ml_collections==1.1.0 gdown==5.2.0 pandas==2.3.3 scikit-learn==1.3.1 einops==0.8.1 \
      biopython==1.81 scipy

# Official RiNALMo source (imported from /app/repo/RiNALMo by scripts/lib/model_utils.py), pinned commit.
# flash-attn is not installed: model_utils stubs it and uses the standard-attention backend.
ARG RINALMO_COMMIT=2c2c5c14a5ae609d8c560a5d9ca32e51e0288955
RUN for i in 1 2 3; do git clone https://github.com/lbcb-sci/RiNALMo /app/repo/RiNALMo && break || sleep 5; done \
    && git -C /app/repo/RiNALMo checkout ${RINALMO_COMMIT} \
    && rm -rf /app/repo/RiNALMo/.git

# Weights from the official Zenodo record 15043668 (md5 from the Zenodo API), one layer each.
# Base model goes where model_utils looks: $RINALMO_MODEL_CACHE_DIR/giga-v1.pt.
ARG Z=https://zenodo.org/records/15043668/files
RUN mkdir -p /opt/rinalmo/pretrained && wget -q --tries=3 -O /opt/rinalmo/pretrained/giga-v1.pt "${Z}/rinalmo_giga_pretrained.pt?download=1" \
    && echo "ae92ea0ce7ae3c0d54cf5f62c4ec9767  /opt/rinalmo/pretrained/giga-v1.pt" | md5sum -c -
RUN mkdir -p /opt/rinalmo/weights && f=rinalmo_giga_ss_bprna_ft.pt && wget -q --tries=3 -O /opt/rinalmo/weights/$f "${Z}/$f?download=1" \
    && echo "3688b049ac282fa2088fcd80854e34dd  /opt/rinalmo/weights/$f" | md5sum -c -
RUN f=rinalmo_giga_ncrna_class_0_noise_ft.pt && wget -q --tries=3 -O /opt/rinalmo/weights/$f "${Z}/$f?download=1" \
    && echo "bfe0dd80373cb4e78bde2e8e3c6b1416  /opt/rinalmo/weights/$f" | md5sum -c -
RUN f=rinalmo_giga_splice_donor_ft.pt && wget -q --tries=3 -O /opt/rinalmo/weights/$f "${Z}/$f?download=1" \
    && echo "0fbe6d020e6b3aa75e7292eec29c0df8  /opt/rinalmo/weights/$f" | md5sum -c -
RUN f=rinalmo_giga_splice_acceptor_ft.pt && wget -q --tries=3 -O /opt/rinalmo/weights/$f "${Z}/$f?download=1" \
    && echo "b8524da63e9a751b8c68ea32b077405a  /opt/rinalmo/weights/$f" | md5sum -c -
RUN f=rinalmo_giga_mrl_ft.pt && wget -q --tries=3 -O /opt/rinalmo/weights/$f "${Z}/$f?download=1" \
    && echo "4587c61c79bbf700fa78229740d35ce0  /opt/rinalmo/weights/$f" | md5sum -c -

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

# RINALMO_ALLOWED_ROOTS=/ : the container only sees the image plus the mounted $PWD, so the
# path-containment check is widened to accept any mounted input path. Override with -e if needed.
ENV RINALMO_MODEL_CACHE_DIR=/opt/rinalmo/pretrained \
    RINALMO_ALLOWED_ROOTS=/ \
    RINALMO_SS_CHECKPOINT=/opt/rinalmo/weights/rinalmo_giga_ss_bprna_ft.pt \
    RINALMO_NCRNA_CHECKPOINT=/opt/rinalmo/weights/rinalmo_giga_ncrna_class_0_noise_ft.pt \
    RINALMO_SPLICE_DONOR_CHECKPOINT=/opt/rinalmo/weights/rinalmo_giga_splice_donor_ft.pt \
    RINALMO_SPLICE_ACCEPTOR_CHECKPOINT=/opt/rinalmo/weights/rinalmo_giga_splice_acceptor_ft.pt \
    RINALMO_RIBOSOME_LOADING_CHECKPOINT=/opt/rinalmo/weights/rinalmo_giga_mrl_ft.pt \
    HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
