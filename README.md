<div align="center">

<a href="https://recbole.io/">
  <img src="assets/logo.png" alt="RecBole Logo" width="460" />
</a>

<h1>RecBole (伯乐) 3.0</h1>

<p>
  <strong>Towards an LLM-Inspired Recommendation Library</strong><br />
  <em>“世有伯乐，然后有千里马。千里马常有，而伯乐不常有。” —— 韩愈《马说》</em>
</p>

<p>
  <a href="https://recbole.io/">
    <img src="https://img.shields.io/badge/Home-RecBole-E94B26?style=flat-square&logo=homeassistant&logoColor=white" alt="Home" />
  </a>
  <a href="https://github.com/RUCAIBox/RecBole3.0/releases">
    <img src="https://img.shields.io/github/v/release/RUCAIBox/RecBole3.0?style=flat-square&color=0EA5E9&logo=github&logoColor=white" alt="Release" />
  </a>
  <a href="https://arxiv.org/abs/2206.07351">
    <img src="https://img.shields.io/badge/arXiv-RecBole-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv" />
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.1+" />
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10B981?style=flat-square" alt="License: MIT" />
  </a>
  <a href="https://colab.research.google.com/github/RUCAIBox/RecBole3.0/blob/main/examples/recbole3_demo.ipynb">
    <img src="https://img.shields.io/badge/Colab-Live%20Demo-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Open In Colab" />
  </a>
</p>

<p>
  <a href="https://github.com/RUCAIBox/RecBole">RecBole 1.0</a> &nbsp;·&nbsp;
  <a href="https://github.com/RUCAIBox/RecBole2.0">RecBole 2.0</a> &nbsp;·&nbsp;
  <a href="https://recbole.io/">HomePage</a> &nbsp;·&nbsp;
  <a href="https://github.com/RUCAIBox/RecDatasets">Datasets</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2206.07351">Paper</a>
</p>

<p>
  <a href="docs/getting-started.md">🚀 <b>Getting Started</b></a> &nbsp;|&nbsp;
  <a href="docs/models/README.md">🧩 <b>Models</b></a> &nbsp;|&nbsp;
  <a href="docs/architecture.md">🏗️ <b>Architecture</b></a> &nbsp;|&nbsp;
  <a href="docs/developing.md">🛠️ <b>Develop</b></a> &nbsp;|&nbsp;
  <a href="examples/README.md">📓 <b>Examples</b></a>
</p>

</div>

---

To support emerging recommendation paradigms, we develop **RecBole 3.0**, an LLM-inspired recommendation library covering representative up-to-date approaches with a unified, fair, and reproducible benchmarking pipeline.

> [!TIP]
> **New to RecBole 3.0?** Launch the interactive [**Colab Live Demo**](https://colab.research.google.com/github/RUCAIBox/RecBole3.0/blob/main/examples/recbole3_demo.ipynb) directly in your browser, or browse all per-model guides in [**docs/models/**](docs/models/README.md).

---

## ✨ Highlights

- **Flexible Architecture for Systematic Co-design**  
  We introduce a flexible architecture that decouples data, model, and optimization into self-contained units, facilitating both development and usage while adapting to emerging recommendation paradigms.

- **Comprehensive Model Support for Emerging Paradigms**  
  RecBole3.0 currently supports representative models across 5 emerging paradigms, establishing a unified and reproducible benchmarking environment for fair comparisons.

- **Configurable Pipelines for Reproducible Experimentation**  
  RecBole3.0 enables flexible composition of datasets, models, trainers, and evaluators through configuration for consistent and reproducible experimentation across recommendation paradigms.

---

## 🚀 Quick Start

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

> [!NOTE]
> See [**Getting Started**](docs/getting-started.md) for optional dependency extras, dataset presets, and multi-GPU recipes, or run the [**Colab Live Demo**](https://colab.research.google.com/github/RUCAIBox/RecBole3.0/blob/main/examples/recbole3_demo.ipynb) with zero local setup.

---

## 🧩 Implemented Models

RecBole 3.0 covers representative algorithms across **five major paradigms**. Click any model below to open its dedicated configuration & reproduction guide:

| Paradigm | Core Models |
| :------- | :---------- |
| ![GR](https://img.shields.io/badge/GR-FBD5C8?style=flat-square) | [TIGER](docs/models/generative/tiger.md) · [LETTER](docs/models/generative/letter.md) · [LC-Rec](docs/models/generative/lcrec.md) · [ETEGRec](docs/models/generative/etegrec.md) · [RPG](docs/models/generative/rpg.md) · [MiniOneRec](docs/models/generative/minionerec.md) · [CARE](docs/models/generative/care.md) |
| ![Scaling](https://img.shields.io/badge/Scaling--based-CBE3FE?style=flat-square) | [RankMixer](docs/models/scaling/rankmixer.md) · [HSTU](docs/models/scaling/hstu.md) · [LSRM](docs/models/scaling/lsrm.md) |
| ![Latent Reasoning](https://img.shields.io/badge/Latent%20Reasoning-E2D9FD?style=flat-square) | [ReaRec](docs/models/reasoning/rearec.md) · [LARES](docs/models/reasoning/lares.md) · [CARE](docs/models/generative/care.md) · [ManCAR](docs/models/reasoning/mancar.md) |
| ![LLM-based](https://img.shields.io/badge/LLM--based-C2F0E8?style=flat-square) | [LLMRank](docs/models/llm/llmrank.md) · [LLM4RS](docs/models/llm/llm4rs.md) · [LlamaRec](docs/models/llm/llamarec.md) · [LC-Rec](docs/models/generative/lcrec.md) · [MiniOneRec](docs/models/generative/minionerec.md) · [E4SRec](docs/models/llm/e4srec.md) · [BIGRec](docs/models/llm/bigrec.md) · [R²ec](docs/models/llm/r2ec.md) |
| ![Agent-based](https://img.shields.io/badge/Agent--based-FDE7B2?style=flat-square) | [AgentCF](docs/models/agent/agentcf.md) · [AgentCF++](docs/models/agent/agentcfpp.md) · [STARec](docs/models/agent/starec.md) |

---

## 📊 Experimental Results

### Benchmarks & Datasets (Amazon 2023)

| Split Protocol | Dataset | Config / Preset | #Users | #Items | #Inter. | Sparsity |
| :------------- | :------ | :-------------- | -----: | -----: | ------: | -------: |
| ![LOO](https://img.shields.io/badge/LOO%205--core-CBE3FE?style=flat-square) | **Instruments** | `dataset=amazon2023_retrieval` (`Musical_Instruments`) | 57,439 | 24,587 | 511,836 | 99.964% |
| ![LOO](https://img.shields.io/badge/LOO%205--core-CBE3FE?style=flat-square) | **Scientific** | `dataset=amazon2023_retrieval` (`Industrial_and_Scientific`) | 50,985 | 25,848 | 412,947 | 99.969% |
| ![TS](https://img.shields.io/badge/TS%208%3A1%3A1-C2F0E8?style=flat-square) | **Instruments** | `+experiment=amazon2023_ts_instruments` | 15,656 | 10,320 | 50,029 | 99.969% |
| ![TS](https://img.shields.io/badge/TS%208%3A1%3A1-C2F0E8?style=flat-square) | **Games** | `+experiment=amazon2023_ts_games` | 29,230 | 10,144 | 92,732 | 99.969% |

<details>
<summary><b>Shared Evaluation Settings (YAML)</b></summary>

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

</details>

### 5-Core Leave-One-Out (LOO)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="center">Paradigm</th>
      <th rowspan="2" align="left">Model</th>
      <th colspan="4" align="center">🎸 Instruments</th>
      <th colspan="4" align="center">🔬 Scientific</th>
    </tr>
    <tr>
      <th align="right">R@5</th><th align="right">R@10</th><th align="right">N@5</th><th align="right">N@10</th>
      <th align="right">R@5</th><th align="right">R@10</th><th align="right">N@5</th><th align="right">N@10</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/Scaling-CBE3FE?style=flat-square" alt="Scaling" /></td><td>LSRM</td><td align="right">0.0326</td><td align="right">0.0529</td><td align="right">0.0190</td><td align="right">0.0255</td><td align="right">0.0240</td><td align="right">0.0391</td><td align="right">0.0142</td><td align="right">0.0191</td></tr>
    <tr><td>HSTU</td><td align="right">0.0377</td><td align="right">0.0614</td><td align="right">0.0224</td><td align="right">0.0300</td><td align="right">0.0288</td><td align="right">0.0466</td><td align="right">0.0165</td><td align="right">0.0222</td></tr>
    <tr><td>HSTU-Large</td><td align="right"><b>0.0410</b></td><td align="right"><b>0.0659</b></td><td align="right">0.0253</td><td align="right">0.0333</td><td align="right"><b>0.0325</b></td><td align="right"><b>0.0509</b></td><td align="right">0.0196</td><td align="right">0.0256</td></tr>
    <tr><td rowspan="5" align="center"><img src="https://img.shields.io/badge/GR-FBD5C8?style=flat-square" alt="GR" /></td><td>TIGER</td><td align="right">0.0360</td><td align="right">0.0562</td><td align="right">0.0236</td><td align="right">0.0301</td><td align="right">0.0271</td><td align="right">0.0435</td><td align="right">0.0177</td><td align="right">0.0229</td></tr>
    <tr><td>LETTER</td><td align="right">0.0354</td><td align="right">0.0552</td><td align="right">0.0230</td><td align="right">0.0294</td><td align="right">0.0261</td><td align="right">0.0405</td><td align="right">0.0170</td><td align="right">0.0216</td></tr>
    <tr><td>ETEGRec</td><td align="right">0.0389</td><td align="right">0.0608</td><td align="right">0.0256</td><td align="right">0.0326</td><td align="right">0.0289</td><td align="right">0.0457</td><td align="right">0.0183</td><td align="right">0.0237</td></tr>
    <tr><td>RPG</td><td align="right">0.0369</td><td align="right">0.0547</td><td align="right">0.0244</td><td align="right">0.0301</td><td align="right">0.0257</td><td align="right">0.0384</td><td align="right">0.0174</td><td align="right">0.0215</td></tr>
    <tr><td>CARE</td><td align="right">0.0388</td><td align="right">0.0592</td><td align="right">0.0256</td><td align="right">0.0322</td><td align="right">0.0295</td><td align="right">0.0456</td><td align="right">0.0194</td><td align="right">0.0245</td></tr>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/LR-E2D9FD?style=flat-square" alt="LR" /></td><td>ReaRec</td><td align="right">0.0345</td><td align="right">0.0546</td><td align="right">0.0219</td><td align="right">0.0284</td><td align="right">0.0237</td><td align="right">0.0390</td><td align="right">0.0153</td><td align="right">0.0202</td></tr>
    <tr><td>LARES</td><td align="right">0.0388</td><td align="right">0.0610</td><td align="right">0.0246</td><td align="right">0.0318</td><td align="right">0.0296</td><td align="right">0.0466</td><td align="right">0.0182</td><td align="right">0.0236</td></tr>
    <tr><td>ManCAR</td><td align="right">0.0359</td><td align="right">0.0555</td><td align="right">0.0228</td><td align="right">0.0291</td><td align="right">0.0252</td><td align="right">0.0391</td><td align="right">0.0160</td><td align="right">0.0204</td></tr>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/LLM-C2F0E8?style=flat-square" alt="LLM" /></td><td>LC-Rec</td><td align="right">0.0329</td><td align="right">0.0518</td><td align="right">0.0216</td><td align="right">0.0276</td><td align="right">0.0259</td><td align="right">0.0401</td><td align="right">0.0175</td><td align="right">0.0220</td></tr>
    <tr><td>E4SRec</td><td align="right">0.0333</td><td align="right">0.0529</td><td align="right">0.0210</td><td align="right">0.0273</td><td align="right">0.0242</td><td align="right">0.0372</td><td align="right">0.0156</td><td align="right">0.0197</td></tr>
    <tr><td>LlamaRec</td><td align="right">0.0407</td><td align="right">0.0611</td><td align="right"><b>0.0269</b></td><td align="right"><b>0.0335</b></td><td align="right">0.0324</td><td align="right">0.0454</td><td align="right"><b>0.0225</b></td><td align="right"><b>0.0267</b></td></tr>
  </tbody>
</table>

### 8:1:1 Temporal Split (TS)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="center">Paradigm</th>
      <th rowspan="2" align="left">Model</th>
      <th colspan="4" align="center">🎸 Instruments</th>
      <th colspan="4" align="center">🎮 Games</th>
    </tr>
    <tr>
      <th align="right">R@5</th><th align="right">R@10</th><th align="right">N@5</th><th align="right">N@10</th>
      <th align="right">R@5</th><th align="right">R@10</th><th align="right">N@5</th><th align="right">N@10</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/Scaling-CBE3FE?style=flat-square" alt="Scaling" /></td><td>LSRM</td><td align="right">0.0108</td><td align="right">0.0169</td><td align="right">0.0077</td><td align="right">0.0097</td><td align="right">0.0261</td><td align="right">0.0390</td><td align="right">0.0171</td><td align="right">0.0212</td></tr>
    <tr><td>HSTU</td><td align="right">0.0134</td><td align="right">0.0175</td><td align="right">0.0095</td><td align="right">0.0108</td><td align="right">0.0220</td><td align="right">0.0342</td><td align="right">0.0147</td><td align="right">0.0186</td></tr>
    <tr><td>HSTU-Large</td><td align="right">0.0154</td><td align="right">0.0253</td><td align="right">0.0106</td><td align="right">0.0138</td><td align="right">0.0271</td><td align="right">0.0397</td><td align="right">0.0184</td><td align="right">0.0225</td></tr>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/GR-FBD5C8?style=flat-square" alt="GR" /></td><td>TIGER</td><td align="right">0.0151</td><td align="right">0.0279</td><td align="right">0.0103</td><td align="right">0.0143</td><td align="right">0.0211</td><td align="right">0.0335</td><td align="right">0.0137</td><td align="right">0.0178</td></tr>
    <tr><td>LETTER</td><td align="right">0.0157</td><td align="right">0.0247</td><td align="right">0.0099</td><td align="right">0.0128</td><td align="right">0.0191</td><td align="right">0.0316</td><td align="right">0.0128</td><td align="right">0.0168</td></tr>
    <tr><td>RPG</td><td align="right">0.0122</td><td align="right">0.0230</td><td align="right">0.0085</td><td align="right">0.0120</td><td align="right">0.0217</td><td align="right">0.0324</td><td align="right">0.0142</td><td align="right">0.0176</td></tr>
    <tr><td rowspan="3" align="center"><img src="https://img.shields.io/badge/LR-E2D9FD?style=flat-square" alt="LR" /></td><td>ReaRec</td><td align="right">0.0125</td><td align="right">0.0192</td><td align="right">0.0082</td><td align="right">0.0103</td><td align="right">0.0194</td><td align="right">0.0301</td><td align="right">0.0126</td><td align="right">0.0160</td></tr>
    <tr><td>LARES</td><td align="right">0.0160</td><td align="right">0.0253</td><td align="right">0.0114</td><td align="right">0.0143</td><td align="right">0.0279</td><td align="right">0.0395</td><td align="right">0.0192</td><td align="right">0.0229</td></tr>
    <tr><td>ManCAR</td><td align="right">0.0134</td><td align="right">0.0221</td><td align="right">0.0085</td><td align="right">0.0114</td><td align="right">0.0241</td><td align="right">0.0329</td><td align="right">0.0158</td><td align="right">0.0186</td></tr>
    <tr><td rowspan="6" align="center"><img src="https://img.shields.io/badge/LLM-C2F0E8?style=flat-square" alt="LLM" /></td><td>E4SRec</td><td align="right">0.0058</td><td align="right">0.0096</td><td align="right">0.0033</td><td align="right">0.0045</td><td align="right">0.0098</td><td align="right">0.0143</td><td align="right">0.0062</td><td align="right">0.0077</td></tr>
    <tr><td>BIGRec</td><td align="right">0.0044</td><td align="right">0.0093</td><td align="right">0.0024</td><td align="right">0.0040</td><td align="right">0.0063</td><td align="right">0.0102</td><td align="right">0.0034</td><td align="right">0.0047</td></tr>
    <tr><td>LC-Rec</td><td align="right">0.0163</td><td align="right">0.0281</td><td align="right">0.0103</td><td align="right">0.0141</td><td align="right">0.0232</td><td align="right">0.0352</td><td align="right">0.0153</td><td align="right">0.0192</td></tr>
    <tr><td>LlamaRec</td><td align="right">0.0128</td><td align="right">0.0192</td><td align="right">0.0095</td><td align="right">0.0115</td><td align="right">0.0301</td><td align="right">0.0417</td><td align="right"><b>0.0198</b></td><td align="right">0.0235</td></tr>
    <tr><td>MiniOneRec</td><td align="right">0.0180</td><td align="right">0.0285</td><td align="right">0.0107</td><td align="right">0.0140</td><td align="right">0.0200</td><td align="right">0.0335</td><td align="right">0.0135</td><td align="right">0.0179</td></tr>
    <tr><td>R²ec</td><td align="right"><b>0.0198</b></td><td align="right"><b>0.0358</b></td><td align="right"><b>0.0127</b></td><td align="right"><b>0.0178</b></td><td align="right"><b>0.0312</b></td><td align="right"><b>0.0578</b></td><td align="right"><b>0.0198</b></td><td align="right"><b>0.0283</b></td></tr>
  </tbody>
</table>

---

## 👥 The Team

RecBole 3.0 is developed and maintained by members from [**RUCAIBox**](http://aibox.ruc.edu.cn/):

<div align="center">
<table>
  <tr>
    <td align="center" width="140">
      <a href="https://github.com/BishopLiu">
        <img src="https://github.com/BishopLiu.png?size=100" width="56" alt="Enze Liu" /><br />
        <sub><b>Enze Liu</b></sub>
      </a><br />
      <sub><code>@BishopLiu</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/Eren0722">
        <img src="https://github.com/Eren0722.png?size=100" width="56" alt="Yuxin Chen" /><br />
        <sub><b>Yuxin Chen</b></sub>
      </a><br />
      <sub><code>@Eren0722</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/ZhuoxuanLi-CS">
        <img src="https://github.com/ZhuoxuanLi-CS.png?size=100" width="56" alt="Zhuoxuan Li" /><br />
        <sub><b>Zhuoxuan Li</b></sub>
      </a><br />
      <sub><code>@ZhuoxuanLi-CS</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/Joyful-bh">
        <img src="https://github.com/Joyful-bh.png?size=100" width="56" alt="Dongze Wu" /><br />
        <sub><b>Dongze Wu</b></sub>
      </a><br />
      <sub><code>@Joyful-bh</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/JialeXu627">
        <img src="https://github.com/JialeXu627.png?size=100" width="56" alt="Jiale Xu" /><br />
        <sub><b>Jiale Xu</b></sub>
      </a><br />
      <sub><code>@JialeXu627</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="140">
      <a href="https://github.com/wxl1999">
        <img src="https://github.com/wxl1999.png?size=100" width="56" alt="Xiaolei Wang" /><br />
        <sub><b>Xiaolei Wang</b></sub>
      </a><br />
      <sub><code>@wxl1999</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/zhengbw0324">
        <img src="https://github.com/zhengbw0324.png?size=100" width="56" alt="Bowen Zheng" /><br />
        <sub><b>Bowen Zheng</b></sub>
      </a><br />
      <sub><code>@zhengbw0324</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/Fotiligner">
        <img src="https://github.com/Fotiligner.png?size=100" width="56" alt="Bingqian Li" /><br />
        <sub><b>Bingqian Li</b></sub>
      </a><br />
      <sub><code>@Fotiligner</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/TayTroye">
        <img src="https://github.com/TayTroye.png?size=100" width="56" alt="Kesha Ou" /><br />
        <sub><b>Kesha Ou</b></sub>
      </a><br />
      <sub><code>@TayTroye</code></sub>
    </td>
    <td align="center" width="140">
      <a href="https://github.com/wuchenghao0215">
        <img src="https://github.com/wuchenghao0215.png?size=100" width="56" alt="Chenghao Wu" /><br />
        <sub><b>Chenghao Wu</b></sub>
      </a><br />
      <sub><code>@wuchenghao0215</code></sub>
    </td>
  </tr>
</table>
</div>

---

## 🌐 RecBole Family Projects

| Project | Stars | Forks | Closed Issues | Merged PRs |
| :------ | :---: | :---: | :-----------: | :--------: |
| [**RecBole**](https://github.com/RUCAIBox/RecBole) | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole?style=flat-square&logo=github&color=F59E0B)](https://github.com/RUCAIBox/RecBole/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole?style=flat-square&logo=git&color=3B82F6)](https://github.com/RUCAIBox/RecBole/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole?style=flat-square&color=10B981)](https://github.com/RUCAIBox/RecBole/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole?style=flat-square&color=8B5CF6)](https://github.com/RUCAIBox/RecBole/pulls) |
| [**RecBole 2.0**](https://github.com/RUCAIBox/RecBole2.0) | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole2.0?style=flat-square&logo=github&color=F59E0B)](https://github.com/RUCAIBox/RecBole2.0/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole2.0?style=flat-square&logo=git&color=3B82F6)](https://github.com/RUCAIBox/RecBole2.0/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole2.0?style=flat-square&color=10B981)](https://github.com/RUCAIBox/RecBole2.0/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole2.0?style=flat-square&color=8B5CF6)](https://github.com/RUCAIBox/RecBole2.0/pulls) |
| [**RecBole 3.0**](https://github.com/RUCAIBox/RecBole3.0) | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecBole3.0?style=flat-square&logo=github&color=E94B26)](https://github.com/RUCAIBox/RecBole3.0/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecBole3.0?style=flat-square&logo=git&color=3B82F6)](https://github.com/RUCAIBox/RecBole3.0/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecBole3.0?style=flat-square&color=10B981)](https://github.com/RUCAIBox/RecBole3.0/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecBole3.0?style=flat-square&color=8B5CF6)](https://github.com/RUCAIBox/RecBole3.0/pulls) |
| [**RecSysDatasets**](https://github.com/RUCAIBox/RecSysDatasets) | [![Stars](https://img.shields.io/github/stars/RUCAIBox/RecSysDatasets?style=flat-square&logo=github&color=F59E0B)](https://github.com/RUCAIBox/RecSysDatasets/stargazers) | [![Forks](https://img.shields.io/github/forks/RUCAIBox/RecSysDatasets?style=flat-square&logo=git&color=3B82F6)](https://github.com/RUCAIBox/RecSysDatasets/network/members) | [![Issues](https://img.shields.io/github/issues-closed/RUCAIBox/RecSysDatasets?style=flat-square&color=10B981)](https://github.com/RUCAIBox/RecSysDatasets/issues) | [![Pull requests](https://img.shields.io/github/issues-pr-closed/RUCAIBox/RecSysDatasets?style=flat-square&color=8B5CF6)](https://github.com/RUCAIBox/RecSysDatasets/pulls) |

---

## 📖 Citation

If you find RecBole useful for your research or development, please cite the following papers: [**RecBole**](https://arxiv.org/abs/2011.01731), [**RecBole 2.0**](https://arxiv.org/abs/2206.07351), and **RecBole 3.0** *(coming soon)*.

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

---

## 🙏 Acknowledgements

RecBole 3.0 is built upon the collective efforts of the recommender systems research community. We sincerely thank the authors of all integrated algorithms for their pioneering research and open-source implementations, which inspired and informed our implementations in this library. Paper citations and upstream reference links are documented in the respective [**model guides**](docs/models/README.md). We also thank all contributors who help improve RecBole 3.0.

<div align="center">
  <sub>Built with ❤️ by <a href="http://aibox.ruc.edu.cn/">RUCAIBox</a></sub>
</div>
