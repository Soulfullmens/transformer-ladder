#!/bin/sh
# Print the nvcc flags that find NCCL: the system copy if there is one, otherwise the pip wheel (nvidia-nccl-cu12)
# that PyTorch installs on Kaggle and Colab. The wheel ships only libnccl.so.2, so link it through a symlink in bin/.
for d in /usr/include /usr/local/cuda/include /usr/local/include; do
    if [ -f "$d/nccl.h" ]; then echo "-lnccl"; exit 0; fi
done
p=$(python3 -c "import nvidia.nccl as m; print(list(m.__path__)[0])" 2>/dev/null)
if [ -n "$p" ] && [ -f "$p/include/nccl.h" ]; then
    mkdir -p bin/nccl
    ln -sf "$(ls "$p"/lib/libnccl.so* | head -1)" bin/nccl/libnccl.so
    echo "-I$p/include -L$(pwd)/bin/nccl -lnccl -Xlinker -rpath=$p/lib"
    exit 0
fi
echo "-lnccl"
