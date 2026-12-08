# syntax=docker/dockerfile:1
# RoboQuiz / RoboDojo simulator image (Ubuntu 22.04 + CUDA 12.8 + Isaac Sim 5.1)
# Build from the repository root:
#   docker build -f simulator/Dockerfile -t roboquiz-sim:cuda12.8 .

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:/root/miniconda3/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH} \
    OMNI_KIT_ACCEPT_EULA=YES \
    ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y \
    TERM=xterm-256color \
    PIP_USER=0 \
    PYTHONNOUSERSITE=1 \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"

ARG UBUNTU_MIRROR=""
ARG PIP_INDEX_URL="https://pypi.org/simple"
ARG MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
ARG CONDA_CHANNEL_MIRROR=""
ENV PIP_INDEX_URL=${PIP_INDEX_URL}

RUN if [ -n "${UBUNTU_MIRROR}" ]; then \
        sed -i "s@http://archive.ubuntu.com/ubuntu@http://${UBUNTU_MIRROR}/ubuntu@g; s@http://security.ubuntu.com/ubuntu@http://${UBUNTU_MIRROR}/ubuntu@g" /etc/apt/sources.list 2>/dev/null || true; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config git git-lfs wget curl ca-certificates \
        ffmpeg netcat-openbsd libgl1 libglu1-mesa libglib2.0-0 libx11-6 libxext6 \
        libxrender1 libsm6 libice6 libxrandr2 libxi6 libxcursor1 libxinerama1 \
        libegl1 libvulkan1 vulkan-tools mesa-utils libxt6 \
    && git lfs install && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /usr/share/glvnd/egl_vendor.d /usr/share/vulkan/icd.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.242"}}' > /usr/share/vulkan/icd.d/nvidia_icd.json

WORKDIR /workspace/RoboQuiz/simulator

RUN wget -q "${MINICONDA_URL}" -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /root/miniconda3 && rm -f /tmp/miniconda.sh && \
    conda config --set always_yes yes && \
    if [ -n "${CONDA_CHANNEL_MIRROR}" ]; then \
        conda config --add default_channels "${CONDA_CHANNEL_MIRROR}/pkgs/main" && \
        conda config --add default_channels "${CONDA_CHANNEL_MIRROR}/pkgs/r"; \
    fi && \
    conda create -n RoboDojo python=3.11 -y && conda clean -afy

SHELL ["conda", "run", "--no-capture-output", "-n", "RoboDojo", "/bin/bash", "-c"]

COPY simulator/scripts/requirements.txt /workspace/RoboQuiz/simulator/scripts/requirements.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r scripts/requirements.txt && \
    python -m pip install "numpy==1.26.0" "typing_extensions==4.12.2" "filelock==3.13.1" && \
    python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128 && \
    python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

RUN mkdir -p third_party && \
    git init -q third_party/IsaacLab && git -C third_party/IsaacLab remote add origin https://github.com/ucwxb/IsaacLab.git && \
    git -C third_party/IsaacLab fetch --no-tags --depth=1 origin afca7b09d60d8beb9c1cb28b43066499940b969b && \
    git -C third_party/IsaacLab checkout --detach afca7b09d60d8beb9c1cb28b43066499940b969b && \
    (cd third_party/IsaacLab && ./isaaclab.sh --install none) && \
    git init -q third_party/curobo && git -C third_party/curobo remote add origin https://github.com/ucwxb/curobo.git && \
    git -C third_party/curobo fetch --no-tags --depth=1 origin d17b54ce32cba095c0b000c4c58777075d11de0e && \
    git -C third_party/curobo checkout --detach d17b54ce32cba095c0b000c4c58777075d11de0e && \
    (cd third_party/curobo && python -m pip install -e ".[cu12]" --no-build-isolation) && \
    python -m pip install "numpy==1.26.0" "packaging==23.0" "typing_extensions==4.12.2" "filelock==3.13.1" "websockets==12.0" "scipy==1.15.3" "warp-lang==1.11.0" && \
    find /workspace/RoboQuiz/simulator/third_party -name .git -prune -exec rm -rf {} + 2>/dev/null || true

COPY . /workspace/RoboQuiz/
ENV VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
    PYTHONPATH=/workspace/RoboQuiz/simulator:/workspace/RoboQuiz:/workspace/RoboQuiz/baselines/policies/common

COPY simulator/docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
