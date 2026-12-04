# 第三章　行人过街意图理解

建议在 Linux CUDA 环境运行。安装本章 requirements.txt，另备 Qwen3-VL 权重。两套实验各自包含同名模块，请分别进入对应目录运行。

## PSI

从 core.py 阅读视觉语言主干、时序编码和预测头。reason_bank.py 处理理由标签。prepare.py 和 cache.py 准备样本清单与特征，evaluate.py 负责评估。all_configs.json 是多组实验的配置表，训练时传入其中一项。

```bash
cd psi
python -c 'import json; print(json.dumps(json.load(open("all_configs.json"))["gru_f4_gate_r0_c0_s17"]))' > /tmp/psi_example.json
python train.py --root "$PSI_ROOT" --model "$QWEN" --config /tmp/psi_example.json --out "$RUN/psi"
```

PSI_ROOT 需含 manifest.jsonl、对应帧数的缓存及关联输入。训练前会校验清单与缓存是否匹配。

## PIE

model_opt.py 定义视觉输入和辅助分支。prepare_opt.py 从窗口清单和标注构造训练所需信息。训练、选模、校准与测试使用不同分区。eval_opt.py 读取锁定的实验配置。example.json 用于演示参数格式，未指定为论文最佳设置。

```bash
cd pie
python train_opt.py --root "$PIE_ROOT" --data "$PIE_INPUT" --model "$QWEN" --psi "$PSI_RUN" --config example.json --out "$RUN/pie" --probe
```

PIE_ROOT/data 需含分区、归一化统计及辅助目标。PSI_RUN 需含兼容的 best_adapter 权重。完成小规模检查后，去掉 --probe 并换用新的输出目录。
