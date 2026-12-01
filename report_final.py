"""仅从已经保存的最终预测和训练记录生成图表与报告，不重新训练或测试。"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tmp" / "matplotlib"))

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

OUT = ROOT / "reports" / "final"
FIGURES = OUT / "figures"
SPECS = [("baseline", "TF-IDF＋逻辑回归"), ("textcnn", "TextCNN"), ("bilstm", "BiLSTM")]


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def save_figure(fig, stem):
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot(metrics):
    FIGURES.mkdir(parents=True, exist_ok=True)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.unicode_minus": False,
                         "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), layout="constrained")
    x = np.arange(3)
    for ax, key, title in zip(axes, ["accuracy", "macro_f1"], ["准确率", "宏平均 F1"]):
        validation = [metrics["models"][k][f"validation_{key}"] for k, _ in SPECS]
        test = [metrics["models"][k][key] for k, _ in SPECS]
        for offset, values, color, name in [(-0.18, validation, "#9fb8d3", "验证集"),
                                           (0.18, test, "#235b84", "测试集")]:
            bars = ax.bar(x + offset, values, 0.34, color=color, label=name, zorder=3)
            ax.bar_label(bars, labels=[f"{v:.2%}" if key == "accuracy" else f"{v:.4f}" for v in values], fontsize=10, padding=4)
        ax.set(xticks=x, xticklabels=[name for _, name in SPECS], ylim=(0, 1.04), title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0)) if key == "accuracy" else None
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(loc="lower left", frameon=False)
    fig.suptitle("同一数据划分下的三模型表现｜验证集 987 条 · 测试集 987 条", fontsize=15)
    save_figure(fig, "model_comparison")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), layout="constrained")
    vmax = max(max(max(row) for row in metrics["models"][key]["confusion_matrix"]) for key, _ in SPECS)
    for ax, (key, name) in zip(axes, SPECS):
        cm = np.array(metrics["models"][key]["confusion_matrix"])
        image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]}\n{cm[i,j] / cm[i].sum():.1%}", ha="center", va="center",
                        fontsize=13, color="white" if cm[i,j] > vmax * 0.5 else "#20374d")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["负面 0", "正面 1"],
               yticklabels=["负面 0", "正面 1"], xlabel="预测标签", ylabel="真实标签",
               title=f"{name}\n准确率 {metrics['models'][key]['accuracy']:.2%}")
    fig.colorbar(image, ax=axes, shrink=0.8, label="样本条数（统一色阶）")
    fig.suptitle("测试集混淆矩阵｜格内为条数与真实类别内比例", fontsize=15)
    save_figure(fig, "confusion_matrices")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), layout="constrained")
    for column, (key, name) in enumerate(SPECS[1:]):
        history = read_tsv(ROOT / "reports" / key / "history.tsv")
        metric = json.loads((ROOT / "reports" / key / "metrics.json").read_text(encoding="utf-8"))
        epochs = [int(r["epoch"]) for r in history]
        best = metric["best_epoch"]
        ax = axes[0, column]
        ax.plot(epochs, [float(r["train_loss"]) for r in history], "o-", label="训练损失（训练模式）", color="#235b84")
        ax.plot(epochs, [float(r["validation_loss"]) for r in history], "s-", label="验证损失（评价模式）", color="#d98c38")
        ax.set(title=name, xlabel="轮次", ylabel="交叉熵损失", ylim=(0, None))
        ax.legend(fontsize=9, frameon=False)
        ax = axes[1, column]
        ax.plot(epochs, [float(r["validation_macro_f1"]) for r in history], "o-", color="#277f74")
        ax.scatter([best], [metric["validation"]["macro_f1"]], marker="*", s=170, color="#d98c38", zorder=4)
        ax.set(xlabel="轮次", ylabel="验证宏平均 F1", ylim=(0, 1))
        for row in range(2):
            axes[row, column].axvline(best, linestyle="--", color="#6b7280", alpha=0.7, label=f"最佳第 {best} 轮")
            axes[row, column].xaxis.set_major_locator(MaxNLocator(integer=True))
            axes[row, column].grid(alpha=0.15)
        axes[1, column].legend(frameon=False)
    fig.suptitle("神经网络训练过程｜最佳轮次按验证宏平均 F1 选择", fontsize=15)
    save_figure(fig, "learning_curves")


def write_reports(metrics):
    manifest = json.loads((OUT / "frozen_manifest.json").read_text(encoding="utf-8"))
    rows = read_tsv(OUT / "test_predictions_all.tsv")
    models = metrics["models"]
    patterns = metrics["error_patterns_order_baseline_textcnn_bilstm"]
    comparison = ["# 最终测试评价报告", "", "固定已有模型、参数、预处理和 0.5 概率阈值，对保留的 987 条测试样本统一评价。没有重新训练或根据测试结果调参。", "",
                  f"冻结清单时间（上海）：{manifest['frozen_at_shanghai']}。冻结内容包括模型、代码和数据 SHA256、完整参数、神经网络最佳轮次。清单在测试预测前写入。",
                  "此前按验证宏平均 F1 选择的首选是逻辑回归；该预先选择保留，不按这次测试结果改选。", "",
                  "## 数据与方法", "", "测试集：负面 455、正面 532，共 987 条；训练 7,896、验证 987。数据来自合并去重、去冲突后构造的自定义划分，不能直接与原始 ChnSentiCorp 划分的文献成绩比较。",
                  "逻辑回归使用全文字符 TF-IDF；两个神经网络使用训练集字符词表和前 256 字符。预处理按各模型训练时的既定方式执行。",
                  "TextCNN 使用第 9 轮、BiLSTM 使用第 8 轮模型；两个神经网络均随机初始化嵌入，没有预训练词向量。最终推断中关闭 dropout。", "",
                  "## 最终指标", "", "| 模型 | 测试准确率 | 宏平均 F1 | 正面精确率 | 正面召回率 | 正面 F1 | ROC-AUC | 错分条数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, name in SPECS:
        m = models[key]
        comparison.append(f"| {name} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {m['positive_precision']:.4f} | {m['positive_recall']:.4f} | {m['positive_f1']:.4f} | {m['roc_auc']:.4f} | {m['error_count']} |")
    comparison += ["", "宏平均 F1 是分别计算负面和正面 F1 后取等权平均，不是只报告正面 F1。各类别完整精确率/召回率/F1 见 test_metrics.json。", "",
                   "![验证与测试表现](figures/model_comparison.png)", "", "![测试混淆矩阵](figures/confusion_matrices.png)", "",
                   "## 如何解释结果", "", "测试集上 TextCNN 正确 864 条、逻辑回归正确 863 条、BiLSTM 正确 830 条。TextCNN 比逻辑回归少错 1 条，准确率相差约 0.10 个百分点，宏平均 F1 相差约 0.00034。",
                   f"逐条对比：TextCNN 纠正了逻辑回归的 {patterns.get('100',0) + patterns.get('101',0)} 条错误；逻辑回归也纠正了 TextCNN 的 {patterns.get('010',0) + patterns.get('011',0)} 条错误。净差只有 1 条。",
                   "本次只能表述为两者在这一固定划分上表现接近，不能宣称 TextCNN 具有稳定优势；目前只有单一划分和单一随机种子，未做多次重复或显著性检验。",
                   "BiLSTM 在本设置下较低。神经网络训练与验证表现存在差距，训练曲线提示过拟合；数据规模、随机字符嵌入、模型配置和截断都可能影响结果，但本次没有消融实验，不能确定具体原因。",
                   "比较的是三套具体流程，不能将所有差异仅归因于网络结构。逻辑回归与神经网络的训练设备、输入及计时范围不同，不作严格速度排名。", "",
                   "![训练曲线](figures/learning_curves.png)", "", "## 错误概况", "",
                   f"三模型全部判断正确 {patterns.get('000',0)} 条，全部错分 {patterns.get('111',0)} 条；至少一个模型错分 {987 - patterns.get('000',0)} 条。模型间预测存在分歧 {987 - patterns.get('000',0) - patterns.get('111',0)} 条。",
                   "具体案例见 [错分案例分析](错分案例分析.md)；所有原文、标注和逐模型概率见 test_predictions_all.tsv。", "",
                   "## 文件与复现", "", "- 冻结证据：frozen_manifest.json。", "- 完整指标：test_metrics.json；表格：test_summary.tsv。",
                   "- 逐条预测：test_predictions_all.tsv；逐模型错误：test_errors_baseline.tsv、test_errors_textcnn.tsv、test_errors_bilstm.tsv。",
                   "- 图：figures/ 下的 300 DPI PNG 与 SVG（矢量字形，可导出使用）。图表使用保存的指标和历史，不进行新训练或测试。", "",
                   "在 Anaconda Prompt 中，从项目根目录执行：", "", "```bat", 'cd /d "%~dp0"', 'conda activate ".\\.conda-env"',
                   "python evaluate_final.py", "python report_final.py", "```", "",
                   "已有最终结果时，evaluate_final.py 只核查冻结内容并读取已有结果，不再次覆盖最终测试结果。report_final.py 从保存结果重建图表和报告。模型或数据改变会触发冻结校验失败，应另建实验，不覆盖本次记录。", "",
                   "参考：[scikit-learn 分类指标](https://scikit-learn.org/stable/modules/model_evaluation.html)，[Matplotlib](https://matplotlib.org/stable/)。"]
    (OUT / "最终测试评价报告.md").write_text("\n".join(comparison) + "\n", encoding="utf-8")

    notes = {
        "001": "商品说明缺失、降价后的懊恼构成负面反馈，末尾的‘认了’并不表示满意。BiLSTM 可能未充分捕捉这种间接不满；这是案例解释，不是已验证的内部机制。",
        "010": "‘压力’‘心寒’等负面表达描述社会现象，末尾却明确肯定书的作用。评价对象和局部情绪不同，TextCNN 的错分可能与总体评价对象识别不足有关。",
        "011": "评论主要投诉浴室和大堂，并明确说下次不去；同时包含‘便宜’‘方便’等优点。两种神经网络均错分，体现混合评价下总体倾向判断的困难。本条未截断。",
        "100": "‘降了100’‘慢些’是局部负面，‘不过无所谓’以及客服耐心的表扬使整体倾向为正。逻辑回归错分，两种神经网络正确；不能只根据关键词断定原因。",
        "101": "这是一段主要用英文表达的推荐，含 excellent、recommend、very nice。TextCNN 正确，另两模型错分，说明该中英混合样本存在模型差异；单个案例不能证明普遍的多语言能力。",
        "110": "装修、便宜等肯定与噪声、排风设备、骚扰电话等投诉混合。两种神经网络都只接收前 256 字符，但 BiLSTM 正确、TextCNN 错误，因此不能将错误仅归因于截断；全文逻辑回归也错分。",
        "111": "‘散热问题突出’和‘做工还需加强’是较含蓄的负面意见，没有强烈的‘差’等评价词，三模型均错分。可能涉及隐含情感或局部词义误判，保留原标注，不据此改标签。"}
    cases = ["# 测试集错分案例分析", "", "案例来自已固定模型的最终预测，不用来改模型或标签。每种非零错误模式取测试文件顺序中的第一条，覆盖各模型的成功与失败，不将这些例子当作错误类型发生率。",
             "错误模式的顺序为逻辑回归／TextCNN／BiLSTM，1 表示与数据标注不一致，0 表示一致。后面的解释是事后阅读文本提出的可能说明，不是因果验证。", "",
             "| 错误模式 | 样本数 |", "|---|---:|"]
    for pattern, count in sorted(patterns.items()):
        cases.append(f"| {pattern} | {count} |")
    selected = []
    for pattern in sorted(notes):
        row = next(r for r in rows if r["error_pattern_baseline_textcnn_bilstm"] == pattern)
        index = int(row["test_row_index"])
        label = int(row["label"])
        selected.append(index)
        predictions = "；".join(f"{name}：{'正面' if int(row[key + '_prediction']) else '负面'}" for key, name in SPECS)
        cases += ["", f"## 样本 {index}｜模式 {pattern}", "",
                  f"测试行号从 0 开始。原标注：{'正面 1' if label else '负面 0'}；小写化后字符数：{row['character_length_lowercase']}；神经网络是否截断：{'是' if row['neural_input_truncated'] == 'True' else '否'}。", "",
                  predictions, "", "> " + row["text"].replace("\n", "\n> ").replace("<", "&lt;").replace(">", "&gt;"), "",
                  "观察与可能解释：" + notes[pattern]]
    cases += ["", "## 阅读这些案例时的边界", "", "正负面标签沿用数据集标注，未做人工重新标注。近似重复、反讽、混合观点和标签本身的歧义仍可能存在。以上七例仅用于说明现象，不能替代全量统计或证明具体机制。",
              "测试错误分析完成后，不再将这些样本作为反复调参目标；后续若开发改进模型，应使用新的独立评价方案。"]
    (OUT / "错分案例分析.md").write_text("\n".join(cases) + "\n", encoding="utf-8")
    (OUT / "selected_case_indices.json").write_text(json.dumps(selected), encoding="utf-8")


def main():
    metrics = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    plot(metrics)
    write_reports(metrics)
    print("Saved 3 figure sets (PNG/SVG), final report and 7 error cases; no new inference.")


if __name__ == "__main__":
    main()
