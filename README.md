# Ray Data 异构批量推理实验

用 ResNet-50 和 CIFAR-10 比较串行、全量预处理后推理、分块流水线三种执行方式。实验关注 CPU 预处理与 GPU 推理能否重叠、增加显卡能缩短多少时间，以及批大小如何影响显存。

[在线阅读实验报告](REPORT.md)　[PDF](reports/midterm.pdf)　[可编辑 Word](reports/midterm.docx)　[参与协作](CONTRIBUTING.md)

## 实验发现

在共享 RTX A6000 上，每组使用相同的 5,000 张图，运行 3 次。下表取中位数，每卡批大小上限为 32，预处理任务并发上限为 4。

| 对照 | 阶段式 A1（张/秒） | 流水线 A2（张/秒） | 吞吐变化 |
|---|---:|---:|---:|
| 每次新建 Actor，单卡 | 454.0 | 475.7 | +4.8% |
| 每次新建 Actor，双卡 | 495.8 | 581.5 | +17.3% |
| 常驻 Actor，单卡 | 753.7 | 971.9 | +29.0% |

双卡主实验的 CPU 预处理在首次 GPU 推理前已经结束。常驻单卡对照测到了约 0.705 秒的预处理与推理调用重叠。常驻组也改变了数据交接方式，只在同行内比较。机器有其他 GPU 作业，结果不能代表独占设备性能。

![执行阶段时间线](results/main/figures/timeline.png)

## 不用 GPU 核对结果

仓库提供 [39 次主实验指标](results/main/metrics.csv)、[6 次常驻指标](results/warm/metrics.csv)、[3 次功能验证](results/pilot/metrics.csv)和 [FP32 分歧样本复核](results/main/audit.csv)。下面的测试只依赖 Python 标准库，可核对运行数、吞吐量计算、各组中位数和范围。

```bash
git clone https://github.com/linlin336/ray-data-batch-inference.git
cd ray-data-batch-inference
python -m unittest discover -s tests -v
```

## 在 Linux 上复现

使用 Python 3.10、支持 CUDA 12.4 的 NVIDIA 驱动和至少一张有权使用的 GPU。完整的 1/2/3 卡对比及绘图需要三张同型号 GPU。预留 4 GiB Ray 对象存储，建议 /dev/shm 至少 5 GiB，安装依赖后另留至少 2 GiB 工作空间。绘制中文图表可安装 Noto Sans CJK 字体。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

# 填写可用的物理 GPU 编号，每次复跑更换结果前缀
bash run.sh 0,1,2 trial01
```

单卡可用 `bash run.sh 0 single01`，此时只跑单卡可用的配置。若使用容器或作业调度系统，请先确认可见设备与 NVML 物理编号的映射。单卡和双卡运行仍生成 CSV 汇总。

只想验证环境时可先执行 100 张图的功能测试。

```bash
python prepare.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python bench.py check01 --smoke --n 100 --reps 1
python analyze.py results/check01
```

### 运行产物

- `prepare.py` 下载 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 和 [TorchVision ResNet-50 V2 权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)，在解析前校验 SHA-256。数据与权重遵循各自来源的使用条件。
- `bench.py` 和 `operators.py` 实现三种执行模式，`monitor.py` 采集 GPU、进程内存和对象存储指标。`warm.py` 进行常驻单卡对照。
- `run.sh` 在 `results/trial01_pilot`、`results/trial01_main` 和 `results/trial01_warm` 下输出逐图预测、监控数据、统计结果。完整三卡图表在 `results/trial01_main/figures/`。
- `analyze.py`、`audit.py` 和 `plot.py` 分别完成统计、跨配置预测复核和绘图。公开版保留逐次汇总，省略机器标识、进程和逐图原始日志。重新绘图请使用自己复跑产生的目录。

```bash
python analyze.py results/trial01_main results/trial01_warm
python plot.py results/trial01_main results/trial01_warm
```

## 测量方法

参考 [The Streaming Batch Model](https://arxiv.org/abs/2501.12407v1) 和 [Ray Data 执行机制](https://docs.ray.io/en/latest/data/internals.html)。本项目复现其中的异构批量推理机制。下一阶段关注常驻多卡、CPU 密集型输入和反压实验，欢迎通过 Issue 提出复现结果或提交 Pull Request。
