# 中文评论情感分类

在 ChnSentiCorp 上比较字符 TF-IDF＋逻辑回归、TextCNN 与 BiLSTM。三种方法使用同一组清洗和分层后的训练、验证、测试样本，预测整条中文评论为负面（0）或正面（1）。

## 参考结果

固定种子为 42。训练、验证和测试集分别有 7,896、987 和 987 条评论。神经网络按验证集宏平均 F1 选择权重，在冻结模型后进行最终测试。

| 模型 | 验证宏平均 F1 | 测试准确率 | 测试宏平均 F1 | 测试错分 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF＋逻辑回归 | 0.8933 | 87.44% | 0.8737 | 124 |
| TextCNN | 0.8810 | 87.54% | 0.8741 | 123 |
| BiLSTM | 0.8603 | 84.09% | 0.8392 | 157 |

测试前按验证指标选出逻辑回归。最终测试中 TextCNN 多判对 1 条。逻辑回归读取全文，两个神经网络最多读取前 256 个字符，因此表格比较的是三套完整分类流程。详见[完整指标](reference-results/test_summary.tsv)、[混淆矩阵](reference-results/confusion_matrices.png)和[训练曲线](reference-results/learning_curves.png)。

## 环境

已验证环境为 Windows、Python 3.10.22、PyTorch 2.5.1+cu121、scikit-learn 1.7.2，以及 NVIDIA RTX 3060 Laptop GPU（6 GB）。当前实现的神经网络训练与测试需要兼容 CUDA 12.1 的 NVIDIA GPU。逻辑回归在 CPU 上运行。

在解压后的项目根目录使用 PowerShell：

```powershell
conda create -n sentiment-course python=3.10 pip -y
conda activate sentiment-course
python -m pip install -r requirements-final.txt
python verify_environment.py
```

## 数据准备

原始数据来自 [seamew/ChnSentiCorp](https://huggingface.co/datasets/seamew/ChnSentiCorp)，固定提交为 `5fad0d07523f9c5fc76b8babaca9ab6fdeb6af2d`。在项目根目录执行下载脚本：

```powershell
./download_data.ps1
```

脚本会下载固定版本的 Arrow 文件，并写入 `data/raw/source.json`。需要手工查看下载过程时，可以使用下面的等价命令：

```powershell
$ErrorActionPreference = 'Stop'
$repository = 'seamew/ChnSentiCorp'
$revision = '5fad0d07523f9c5fc76b8babaca9ab6fdeb6af2d'
$datasetUrl = "https://huggingface.co/datasets/$repository"
New-Item -ItemType Directory -Path './data/raw' -Force | Out-Null
foreach ($name in @('dataset_info.json', 'chn_senti_corp-train.arrow', 'chn_senti_corp-validation.arrow', 'chn_senti_corp-test.arrow')) {
    Invoke-WebRequest -Uri "$datasetUrl/resolve/$revision/$name" -OutFile "./data/raw/$name"
}
@{repository=$repository; revision=$revision; source=$datasetUrl; downloaded_at=(Get-Date -Format o)} |
    ConvertTo-Json | Set-Content -Path './data/raw/source.json' -Encoding utf8
```

已有该版本的本地文件时，可以把三个 Arrow 文件、`dataset_info.json` 与 `source.json` 复制到 `data/raw/`。脚本直接读取 Arrow。清洗先去除首尾空白，再删除标签冲突组，最后去除同标签重复记录。12,000 条原始记录中保留 9,870 条。清洗脚本会输出划分和文件哈希。

## 运行

按下列顺序执行。BiLSTM 使用 TextCNN 训练阶段导出的字符词表。

```powershell
python inspect_dataset.py
python prepare_data.py
python train_baseline.py
python train_textcnn.py
python train_bilstm.py
python evaluate_final.py
python report_final.py
```

在 Windows PowerShell 中也可以一次执行完整流程：

```powershell
./run_experiment.ps1
```

新运行的模型位于 `models/`，验证日志和最终测试报告位于 `reports/`。以 `reports/final/test_metrics.json` 和 `test_summary.tsv` 为准。运行脚本可能覆盖对应训练产物，从头复现请使用新的项目副本。报告脚本中的错例点评针对原冻结实验，新实验应根据实际预测重新分析。不同软硬件上的训练数值可能波动。

## 公开仓库

在 GitHub 创建自己的空仓库，然后在解压后的项目根目录运行以下命令。将最后第二条命令中的地址替换为该仓库的 HTTPS 地址。

```text
git init -b main
git add .
git commit -m "Add sentiment classification experiments"
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

课程论文正文应填写可公开访问的实际仓库链接。这个源码包包含实验脚本、依赖、汇总指标和图表。原始数据、训练模型和完整运行日志默认被 `.gitignore` 排除，避免把大文件直接提交到 GitHub。按照上面的下载和运行步骤，可以在本地重新生成这些目录。

## 许可证

本项目使用 MIT License，详见 `LICENSE`。

