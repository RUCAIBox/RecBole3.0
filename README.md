![RecBole Logo](assets/logo.png)

--------------------------------------------------------------------------------
# RecBole (伯乐) 3.0
*“世有伯乐，然后有千里马。千里马常有，而伯乐不常有。”——韩愈《马说》*

[![Home](https://img.shields.io/badge/Home-RecBole-red)](https://github.com/RUCAIBox/RecBole)
[![arXiv](https://img.shields.io/badge/arXiv-RecBole-%23B21B1B)](https://arxiv.org/abs/2206.07351)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RUCAIBox/RecBole3.0/blob/main/examples/recbole3_demo.ipynb)

[RecBole 1.0] | [RecBole 2.0] | [HomePage] | [Datasets] | [Paper]

[RecBole 1.0]: https://github.com/RUCAIBox/RecBole
[RecBole 2.0]: https://github.com/RUCAIBox/RecBole2.0
[HomePage]: https://recbole.io/
[Datasets]: https://github.com/RUCAIBox/RecDatasets
[Paper]: https://arxiv.org/abs/2206.07351

**Docs**:
[Getting Started](docs/getting-started.md) |
[Models](docs/models/README.md) |
[Architecture](docs/architecture.md) |
[Develop](docs/developing.md) |
[Examples](examples/README.md)

To support the emerging recommendation paradigms, we develop **RecBole3.0**, an LLM-inspired recommendation library covering representative up-to-date approaches.

## 1) Highlights

* **Flexible Architecture for Systematic Co-design**: 
We introduce a flexible architecture that decouples data, model, and optimization into self-contained units, facilitating both development and usage while adapting to emerging recommendation paradigms.
* **Comprehensive Model Support for Emerging Paradigms**:
RecBole3.0 currently supports representative models across 5 emerging paradigms, establishing a unified and reproducible benchmarking environment for fair comparisons.
* **Configurable Pipelines for Reproducible Experimentation**: 
RecBole3.0 enables flexible composition of datasets, models, trainers, and evaluators through configuration for consistent and reproducible experimentation across recommendation paradigms.

## 2) Quick Start

```bash
git clone https://github.com/RUCAIBox/RecBole3.0.git
cd RecBole3.0
pip install -e ".[huggingface,hstu]"

# Single-GPU execution
python -m recbole3.run dataset=amazon2023_retrieval model=hstu \
  dataset.download_source=huggingface dataset.category=Musical_Instruments \
  trainer.max_epochs=100 trainer.batch_size=128 runtime.device=cuda:0

# Multi-GPU execution
accelerate launch --num_processes 4 -m recbole3.run \
  dataset=amazon2023_retrieval model=hstu \
  dataset.download_source=huggingface runtime.device=auto
```

See [Getting Started](docs/getting-started.md) for optional dependency extras and dataset options, or try the interactive [Colab Demo](https://colab.research.google.com/github/RUCAIBox/RecBole3.0/blob/main/examples/recbole3_demo.ipynb).

## 3) Implemented Models

Our library includes algorithms covering five major categories:

* **Generative Recommendation**: TIGER, LETTER, LC-Rec, ETEGRec, RPG, MiniOneRec, and CARE.
* **Scaling-based Recommendation**: RankMixer, HSTU, and LSRM.
* **Latent Reasoning Recommendation**: ReaRec, LARES, CARE, and ManCAR.
* **LLM-based Recommendation**: LLMRank, LLM4RS, LlamaRec, LC-Rec, MiniOneRec, E4SRec, BIGRec, and R²ec.
* **Agent-based Recommendation**: AgentCF, AgentCF++, and STARec.

## 4) The Team

RecBole3.0 is developed and maintained by members from [RUCAIBox](http://aibox.ruc.edu.cn/). The main developers are Enze Liu ([@BishopLiu](https://github.com/BishopLiu)), Yuxin Chen ([@Eren0722](https://github.com/Eren0722)), Zhuoxuan Li ([@ZhuoxuanLi-CS](https://github.com/ZhuoxuanLi-CS)), Dongze Wu ([@Joyful-bh](https://github.com/Joyful-bh)), Jiale Xu ([@JialeXu627](https://github.com/JialeXu627)), Xiaolei Wang ([@wxl1999](https://github.com/wxl1999)), Bowen Zheng ([@zhengbw0324](https://github.com/zhengbw0324)), Bingqian Li ([@Fotiligner](https://github.com/Fotiligner)), Kesha Ou ([@TayTroye](https://github.com/TayTroye)), and Chenghao Wu ([@wuchenghao0215](https://github.com/wuchenghao0215)).

## 5) Experimental Results

### Datasets (Amazon 2023)

| Split | Dataset | Config / Preset | #Users | #Items | #Inter. | Sparsity |
| ----- | ------- | --------------- | -----: | -----: | ------: | -------: |
| LOO (5-core) | Instruments | `dataset=amazon2023_retrieval` (`Musical_Instruments`) | 57,439 | 24,587 | 511,836 | 99.964% |
| LOO (5-core) | Scientific | `dataset=amazon2023_retrieval` (`Industrial_and_Scientific`) | 50,985 | 25,848 | 412,947 | 99.969% |
| TS (8:1:1) | Instruments | `+experiment=amazon2023_ts_instruments` | 15,656 | 10,320 | 50,029 | 99.969% |
| TS (8:1:1) | Games | `+experiment=amazon2023_ts_games` | 29,230 | 10,144 | 92,732 | 99.969% |

### Evaluation Settings

```yaml
runtime:
  seed: 42
dataset:
  name: amazon2023_retrieval
  kcore: 5core
  # LOO: default split (leave_one_out, per_user: true)
  # TS:  +experiment=amazon2023_ts_instruments | amazon2023_ts_games
  #      (start_date / end_date, clean_catalog: true, split: ratio 8:1:1, per_user: false)
model:
  history_max_length: 20
  num_beams: 20
trainer:
  eval:
    protocol: full
    exclude_history: false
```

### 5-Core Leave-One-Out (LOO)

<table>
  <thead>
    <tr>
      <th rowspan="2">Type</th>
      <th rowspan="2">Model</th>
      <th colspan="4">Instruments</th>
      <th colspan="4">Scientific</th>
    </tr>
    <tr>
      <th>R@5</th><th>R@10</th><th>N@5</th><th>N@10</th>
      <th>R@5</th><th>R@10</th><th>N@5</th><th>N@10</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">Scaling</td><td>LSRM</td><td>0.0326</td><td>0.0529</td><td>0.0190</td><td>0.0255</td><td>0.0240</td><td>0.0391</td><td>0.0142</td><td>0.0191</td></tr>
    <tr><td>HSTU</td><td>0.0377</td><td>0.0614</td><td>0.0224</td><td>0.0300</td><td>0.0288</td><td>0.0466</td><td>0.0165</td><td>0.0222</td></tr>
    <tr><td>HSTU-Large</td><td><b>0.0410</b></td><td><b>0.0659</b></td><td>0.0253</td><td>0.0333</td><td><b>0.0325</b></td><td><b>0.0509</b></td><td>0.0196</td><td>0.0256</td></tr>
    <tr><td rowspan="5">GR</td><td>TIGER</td><td>0.0360</td><td>0.0562</td><td>0.0236</td><td>0.0301</td><td>0.0271</td><td>0.0435</td><td>0.0177</td><td>0.0229</td></tr>
    <tr><td>LETTER</td><td>0.0354</td><td>0.0552</td><td>0.0230</td><td>0.0294</td><td>0.0261</td><td>0.0405</td><td>0.0170</td><td>0.0216</td></tr>
    <tr><td>ETEGRec</td><td>0.0389</td><td>0.0608</td><td>0.0256</td><td>0.0326</td><td>0.0289</td><td>0.0457</td><td>0.0183</td><td>0.0237</td></tr>
    <tr><td>RPG</td><td>0.0369</td><td>0.0547</td><td>0.0244</td><td>0.0301</td><td>0.0257</td><td>0.0384</td><td>0.0174</td><td>0.0215</td></tr>
    <tr><td>CARE</td><td>0.0388</td><td>0.0592</td><td>0.0256</td><td>0.0322</td><td>0.0295</td><td>0.0456</td><td>0.0194</td><td>0.0245</td></tr>
    <tr><td rowspan="3">LR</td><td>ReaRec</td><td>0.0345</td><td>0.0546</td><td>0.0219</td><td>0.0284</td><td>0.0237</td><td>0.0390</td><td>0.0153</td><td>0.0202</td></tr>
    <tr><td>LARES</td><td>0.0388</td><td>0.0610</td><td>0.0246</td><td>0.0318</td><td>0.0296</td><td>0.0466</td><td>0.0182</td><td>0.0236</td></tr>
    <tr><td>ManCAR</td><td>0.0359</td><td>0.0555</td><td>0.0228</td><td>0.0291</td><td>0.0252</td><td>0.0391</td><td>0.0160</td><td>0.0204</td></tr>
    <tr><td rowspan="3">LLM</td><td>LC-Rec</td><td>0.0329</td><td>0.0518</td><td>0.0216</td><td>0.0276</td><td>0.0259</td><td>0.0401</td><td>0.0175</td><td>0.0220</td></tr>
    <tr><td>E4SRec</td><td>0.0333</td><td>0.0529</td><td>0.0210</td><td>0.0273</td><td>0.0242</td><td>0.0372</td><td>0.0156</td><td>0.0197</td></tr>
    <tr><td>LlamaRec</td><td>0.0407</td><td>0.0611</td><td><b>0.0269</b></td><td><b>0.0335</b></td><td>0.0324</td><td>0.0454</td><td><b>0.0225</b></td><td><b>0.0267</b></td></tr>
  </tbody>
</table>

### 8:1:1 Temporal Split (TS)

<table>
  <thead>
    <tr>
      <th rowspan="2">Type</th>
      <th rowspan="2">Model</th>
      <th colspan="4">Instruments</th>
      <th colspan="4">Games</th>
    </tr>
    <tr>
      <th>R@5</th><th>R@10</th><th>N@5</th><th>N@10</th>
      <th>R@5</th><th>R@10</th><th>N@5</th><th>N@10</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">Scaling</td><td>LSRM</td><td>0.0108</td><td>0.0169</td><td>0.0077</td><td>0.0097</td><td>0.0261</td><td>0.0390</td><td>0.0171</td><td>0.0212</td></tr>
    <tr><td>HSTU</td><td>0.0134</td><td>0.0175</td><td>0.0095</td><td>0.0108</td><td>0.0220</td><td>0.0342</td><td>0.0147</td><td>0.0186</td></tr>
    <tr><td>HSTU-Large</td><td>0.0154</td><td>0.0253</td><td>0.0106</td><td>0.0138</td><td>0.0271</td><td>0.0397</td><td>0.0184</td><td>0.0225</td></tr>
    <tr><td rowspan="3">GR</td><td>TIGER</td><td>0.0151</td><td>0.0279</td><td>0.0103</td><td>0.0143</td><td>0.0211</td><td>0.0335</td><td>0.0137</td><td>0.0178</td></tr>
    <tr><td>LETTER</td><td>0.0157</td><td>0.0247</td><td>0.0099</td><td>0.0128</td><td>0.0191</td><td>0.0316</td><td>0.0128</td><td>0.0168</td></tr>
    <tr><td>RPG</td><td>0.0122</td><td>0.0230</td><td>0.0085</td><td>0.0120</td><td>0.0217</td><td>0.0324</td><td>0.0142</td><td>0.0176</td></tr>
    <tr><td rowspan="3">LR</td><td>ReaRec</td><td>0.0125</td><td>0.0192</td><td>0.0082</td><td>0.0103</td><td>0.0194</td><td>0.0301</td><td>0.0126</td><td>0.0160</td></tr>
    <tr><td>LARES</td><td>0.0160</td><td>0.0253</td><td>0.0114</td><td>0.0143</td><td>0.0279</td><td>0.0395</td><td>0.0192</td><td>0.0229</td></tr>
    <tr><td>ManCAR</td><td>0.0134</td><td>0.0221</td><td>0.0085</td><td>0.0114</td><td>0.0241</td><td>0.0329</td><td>0.0158</td><td>0.0186</td></tr>
    <tr><td rowspan="6">LLM</td><td>E4SRec</td><td>0.0058</td><td>0.0096</td><td>0.0033</td><td>0.0045</td><td>0.0098</td><td>0.0143</td><td>0.0062</td><td>0.0077</td></tr>
    <tr><td>BIGRec</td><td>0.0044</td><td>0.0093</td><td>0.0024</td><td>0.0040</td><td>0.0063</td><td>0.0102</td><td>0.0034</td><td>0.0047</td></tr>
    <tr><td>LC-Rec</td><td>0.0163</td><td>0.0281</td><td>0.0103</td><td>0.0141</td><td>0.0232</td><td>0.0352</td><td>0.0153</td><td>0.0192</td></tr>
    <tr><td>LlamaRec</td><td>0.0128</td><td>0.0192</td><td>0.0095</td><td>0.0115</td><td>0.0301</td><td>0.0417</td><td><b>0.0198</b></td><td>0.0235</td></tr>
    <tr><td>MiniOneRec</td><td>0.0180</td><td>0.0285</td><td>0.0107</td><td>0.0140</td><td>0.0200</td><td>0.0335</td><td>0.0135</td><td>0.0179</td></tr>
    <tr><td>R²ec</td><td><b>0.0198</b></td><td><b>0.0358</b></td><td><b>0.0127</b></td><td><b>0.0178</b></td><td><b>0.0312</b></td><td><b>0.0578</b></td><td><b>0.0198</b></td><td><b>0.0283</b></td></tr>
  </tbody>
</table>

## RecBole Family Projects
The following table summarizes the open-source contributions of RecBole family projects on GitHub.


| **Projects**                                                 | **Stars**                                                    | **Forks**                                                    | **Issues**                                                   | **Pull requests**                                            |
| :----------------------------------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| [**RecBole**](https://github.com/RUCAIBox/RecBole)           | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole?style=social&logo=ReverbNation&logoColor=yellow)](https://github.com/RUCAIBox/RecBole/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole?style=social&logo=github)](https://github.com/RUCAIBox/RecBole/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole?style=social&logo=git)](https://github.com/RUCAIBox/RecBole/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole?style=social&logo=githubactions)](https://github.com/RUCAIBox/RecBole/pulls) |
| [**RecBole2.0**](https://github.com/RUCAIBox/RecBole2.0)     | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole2.0?style=social&logo=ReverbNation&logoColor=yellow)](https://github.com/RUCAIBox/RecBole2.0/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole2.0?style=social&logo=github)](https://github.com/RUCAIBox/RecBole2.0/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole2.0?style=social&logo=git)](https://github.com/RUCAIBox/RecBole2.0/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole2.0?style=social&logo=githubactions)](https://github.com/RUCAIBox/RecBole2.0/pulls) |
| [**RecBole3.0**](https://github.com/RUCAIBox/RecBole3.0)     | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole3.0?style=social&logo=ReverbNation&logoColor=yellow)](https://github.com/RUCAIBox/RecBole3.0/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole3.0?style=social&logo=github)](https://github.com/RUCAIBox/RecBole3.0/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole3.0?style=social&logo=git)](https://github.com/RUCAIBox/RecBole3.0/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole3.0?style=social&logo=githubactions)](https://github.com/RUCAIBox/RecBole3.0/pulls) |
| [**RecSysDatasets**](https://github.com/RUCAIBox/RecSysDatasets) | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecSysDatasets?style=social&logo=ReverbNation&logoColor=yellow)](https://github.com/RUCAIBox/RecSysDatasets/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecSysDatasets?style=social&logo=github)](https://github.com/RUCAIBox/RecSysDatasets/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecSysDatasets?style=social&logo=git)](https://github.com/RUCAIBox/RecSysDatasets/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecSysDatasets?style=social&logo=githubactions)](https://github.com/RUCAIBox/RecSysDatasets/pulls) |


## Cite
If you find RecBole useful for your research or development, please cite the following papers: [RecBole](https://arxiv.org/abs/2011.01731), [RecBole2.0](https://arxiv.org/abs/2206.07351), and RecBole3.0 (coming soon).

```bibtex
@inproceedings{recbole,
  author    = {Wayne Xin Zhao and Shanlei Mu and Yupeng Hou and Zihan Lin and Yushuo Chen and Xingyu Pan and Kaiyuan Li and Yujie Lu and Hui Wang and Changxin Tian and Yingqian Min and Zhichao Feng and Xinyan Fan and Xu Chen and Pengfei Wang and Wendi Ji and Yaliang Li and Xiaoling Wang and Ji{-}Rong Wen},
  title     = {RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms},
  booktitle = {{CIKM}},
  pages     = {4653--4664},
  publisher = {{ACM}},
  year      = {2021}
}

@inproceedings{recbole2.0,
  author    = {Wayne Xin Zhao and Yupeng Hou and Xingyu Pan and Chen Yang and Zeyu Zhang and Zihan Lin and Jingsen Zhang and Shuqing Bian and Jiakai Tang and Wenqi Sun and Yushuo Chen and Lanling Xu and Gaowei Zhang and Zhen Tian and Changxin Tian and Shanlei Mu and Xinyan Fan and Xu Chen and Ji{-}Rong Wen},
  title     = {RecBole 2.0: Towards a More Up-to-Date Recommendation Library},
  booktitle = {{CIKM}},
  pages     = {4722--4726},
  publisher = {{ACM}},
  year      = {2022}
}
```

## Acknowledgements

RecBole3.0 is built upon the collective efforts of the recommender systems research community. We sincerely thank the authors of all integrated algorithms for their pioneering research and open-source implementations, which inspired and informed our implementations in this library. Paper citations and upstream reference links are documented in the respective [model guides](docs/models/README.md). We also thank all contributors who help improve RecBole3.0.
