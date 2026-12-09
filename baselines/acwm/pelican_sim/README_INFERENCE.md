# Pelican-Sim MV13 推理

本目录是 Pelican-Sim 的公盘推理入口，包含代码、Python 环境、VAE、文本编码器和 `iter_000228000/model_ema_bf16.pt`。在 Linux x86-64 及兼容 CUDA 12.8 的 NVIDIA GPU 环境运行。归档来源为公盘的 `UniEmbodied-Bench/ckp/Pelican-Sim-Infer-mv.tar`。

```bash
cd ${ROBOQUIZ_DATA_ROOT:-./data}
./run_inference.sh --check
OUT_DIR=/your/output/directory NPROC=1 ./run_inference.sh
```

`run_inference.sh` 指向 `run_infer_robodojo_mv.sh`。若容器把公盘挂载为 `/datasets`，从该挂载下的同一目录启动即可。省略 `OUT_DIR` 时，输出写入运行节点的临时目录。使用自己的样例时，通过 `SAMPLE_DIR` 传入由包内 `scripts/prepare_robodojo.py --multiview` 准备的样例目录。

新版默认使用 13 帧原生窗口、三相机、12.5 Hz 和 Joint28 动作。已有单卡验证覆盖 129 帧随包样例。evaluation24_v3 全量评分需要完成 Joint28、相机几何、时间和 GT 隔离的接入。已有 Pelican-Sim A/B 分数对应此前的视频批次。权重、源码校验和验证范围见 `MANIFEST.json`。

