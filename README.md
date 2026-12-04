# 情绪放映室 CINEMOOD · 中文电影评论情感分析系统

基于深度学习的中文评论情感分析系统，内置 **9 个模型**（Bi-LSTM / Attention / BERT），采用电影放映室主题的 Streamlit 界面。输入任意中文评论，自动判断情感极性与置信度；注意力模型还能逐词高亮「模型在看哪些词」，并以情感仪表盘、票根结果卡等形式可视化。

## 功能特性

- **9 个已训练模型**：二分类 5 个、五级分类 4 个，覆盖 Bi-LSTM、注意力机制、BERT（chinese-roberta-wwm-ext）
- **逐词注意力高亮**：注意力模型对每个词的权重着色，直观展示决策依据
- **电影主题可视化**：开场打板倒计时、票根结果卡、情感仪表盘（gauge）、放映光束与漂浮颗粒、历史海报墙
- **批量分析**：一次粘贴多条评论，自动出环形图、置信度散点与筛选表
- **高度可定制外观**：明暗模式、5 套预设主题、4 个取色器自由配色，以及字号、字体、圆角、阴影、动效、颗粒密度等调节项
- **实验仪表盘**：各模型真实训练 / 评测指标可追溯

## 项目结构

```
cjd/
├── app/
│   ├── app.py              # Streamlit 主程序（界面与交互）
│   └── app_backup.py       # 早期版本备份
├── src/
│   ├── predict.py          # 推理封装（9 模型统一接口）
│   └── ...
├── data/
│   ├── raw/                # 停用词等原始资源
│   └── processed/          # 词表（vocab*.json）
├── models/
│   └── bert-base/          # BERT 基础模型（权重需自行下载，见下）
├── outputs/                # 训练权重（体积大，不入库）
├── .streamlit/config.toml  # Streamlit 主题与运行配置
├── requirements_runtime.txt
├── install.bat / run.bat   # Windows 一键安装 / 启动
└── 使用说明.txt
```

## 环境要求

- **Python 3.10 ~ 3.13**（请勿使用 3.14+，torch 2.7.1 暂无对应版本）
- 首次安装需联网下载依赖（约 900MB，含 BERT 运行库）

## 安装与运行

### 方式一：Windows 一键脚本

```bat
install.bat    :: 首次运行，自动创建虚拟环境并安装依赖（仅需一次）
run.bat        :: 之后每次启动，浏览器自动打开 http://localhost:8501
```

### 方式二：手动

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements_runtime.txt
streamlit run app/app.py
```

## BERT 基础模型下载

仓库只保留了 `models/bert-base/` 下的 `config.json`、`tokenizer` 与 `vocab.txt`，**权重文件 `pytorch_model.bin`（约 392MB）需自行下载**，模型为 [`hfl/chinese-roberta-wwm-ext`](https://huggingface.co/hfl/chinese-roberta-wwm-ext)。

下载后将 `pytorch_model.bin` 放入 `models/bert-base/` 目录即可。也可用 `huggingface-cli`：

```bash
# 官方源
huggingface-cli download hfl/chinese-roberta-wwm-ext --local-dir models/bert-base
# 国内网络可使用镜像
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download hfl/chinese-roberta-wwm-ext --local-dir models/bert-base
```

> 不使用 BERT 时，Bi-LSTM / 注意力模型无需该权重即可运行。

## 模型清单与性能

训练与评测均真实可复现。在 30000 条全新影评外部基准上：二分类跨域最高准确率 **89.3%**（混域 BERT），五级精确命中最高 **53.0%**（BERT）。

| 模式 | 模型 | 说明 |
|---|---|---|
| 二分类 | bilstm | 经典 Bi-LSTM + 腾讯词向量微调 |
| 二分类 | attn | 注意力版，支持关键词高亮（演示推荐） |
| 二分类 | mixdom_bilstm | 混域强化版，跨题材最稳的轻量模型 |
| 二分类 | bert_roberta_wwm | BERT，精度更高 |
| 二分类 | bert_roberta_wwm_mixdom | BERT 混域版，全场最强（89.3%） |
| 五级 | 5c_bilstm / 5c_attn / 5c300k_bilstm | 五级经典 / 注意力 / 30 万数据版 |
| 五级 | bert_roberta_wwm_5c | 五级 BERT，最强 |

## 说明

- `.venv/`、`outputs/`、`models/bert-base/pytorch_model.bin` 等大文件已通过 `.gitignore` 排除，可分别通过依赖安装、重新训练或模型下载重建。
- 纯 CPU 运行 BERT 单条约需 3~8 秒，Bi-LSTM 系模型秒出结果。
