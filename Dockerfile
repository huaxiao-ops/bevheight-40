FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.8 python3-pip python3.8-dev git ninja-build libglib2.0-0 libsm6 libxrender-dev libxext6 unzip libgl1 \
    && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/bin/python3.8 /usr/bin/python

WORKDIR /workspace

RUN python -m pip install --upgrade "pip<=24.0" -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install torch==2.0.0+cu118 torchvision==0.15.0+cu118 torchaudio==2.0.0+cu118 \
    -f https://download.pytorch.org/whl/cu118/torch_stable.html -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install mmdet==3.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install matplotlib==3.5.3 --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install llvmlite==0.31.0 nuscenes-devkit==1.1.9 pandas==1.3.5 scikit-image==0.19.3 torchmetrics==0.6.0 trimesh==3.9.3 -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install "Pillow<10.0.0" -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY mmdetection3d-1.2.0.zip .
RUN pip uninstall -y numpy && pip install numpy==1.19.5 -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    unzip mmdetection3d-1.2.0.zip && \
    cd mmdetection3d-1.2.0 && \
    sed -i 's/open3d==0.16.0/open3d>=0.10.0/g' requirements/runtime.txt && \
    pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY pypcd-master.zip .
RUN unzip pypcd-master.zip && \
    cd pypcd-master && \
    python setup.py install

RUN pip install pytorch-lightning==1.5.10 -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip uninstall -y numpy && pip install numpy==1.19.5 -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY . /workspace/BEVHeight
WORKDIR /workspace/BEVHeight
RUN python setup.py develop

CMD ["/bin/bash"]