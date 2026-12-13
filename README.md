<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:ffd1dc,100:ff69b4&height=200&section=header&text=BlossomGPT%20🌸&fontSize=56&fontColor=ffffff&animation=fadeIn" alt="BlossomGPT banner"/>
</p>

<p align="center">
  <b>a tiny GPT, grown from scratch, one tensor at a time 💗</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-from%20scratch-ff69b4?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch from scratch"/>
  <img src="https://img.shields.io/badge/GPU-RTX%203000%20Ada-ffb6c1?style=for-the-badge&logo=nvidia&logoColor=white" alt="RTX 3000 Ada"/>
  <img src="https://img.shields.io/badge/status-blooming%20🌷-f8a5c2?style=for-the-badge" alt="status: blooming"/>
</p>

---

## 🌸 what is this?

**BlossomGPT** is a GPT-style language model that I'm building **completely by hand** in PyTorch: no `transformers` library and no shortcuts. I'm following Sebastian Raschka's *Build a Large Language Model (From Scratch)*, then **making it bigger** with more data, more layers and more fun.

The goal is to really understand how LLMs work inside: tokenizers, attention, Q/K/V, the whole thing 🧠💕

---

## 🎀 features

- 🔤 **ChatGPT-4 style tokenizer writtne from scratch and dataloader**: text → tokens → batches
- 👀 **self-attention from scratch**: `scaled_dot_product_attention(Q, K, V, mask)` written by hand
- 🧩 **multi-head attention + transformer blocks**: LayerNorm, GELU MLP, residuals
- 🌷 **full GPT model**: token and positional embeddings, stacked blocks, output head
- 🏋️ **pretraining loop**: AdamW, warmup + cosine LR, gradient clipping, bf16
- 💾 **checkpointing**, so a sleepy laptop never loses progress
- 📝 **text generation**: temperature and top-k sampling

---

## 🌷 progress

Following the book chapter by chapter 💌

- [ ] 🩷 Appendix A: PyTorch warm-up
- [ ] 🩷 Ch 2: working with text data
- [ ] 🩷 Ch 3: coding attention mechanisms
- [ ] 🩷 Ch 4: implementing the GPT model
- [ ] 🩷 Ch 5: pretraining on unlabeled data
- [ ] 🩷 Appendix D: bells and whistles for the training loop
- [ ] 🌸 **Make it bigger:** train on TinyStories
- [ ] 🌸 **Make it faster:** swap in `F.scaled_dot_product_attention` and check it matches mine
- [ ] 🌸 Ch 6–7: fine-tuning (classification and instructions)

---

## 💗 model sizes

| size | `emb_dim` | `n_layers` | `n_heads` | params | vibe |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 🌱 seedling | 384 | 6 | 6 | ~20–30M | quick experiments |
| 🌷 bud | 512 | 8 | 8 | ~40–60M | the sweet spot |
| 🌸 bloom | 768 | 12 | 12 | ~124M | GPT-2 small energy |

---

## 🖥️ my setup

| | |
|---|---|
| 💻 GPU | NVIDIA RTX 3000 Ada Laptop (8 GB VRAM) |
| 🧠 RAM | 64 GB |
| 🐍 framework | PyTorch (bf16 autocast) |
| 📚 data | TinyStories 📖 |

---

## 🚀 getting started

```bash
# clone the garden 🌱
git clone https://github.com/<your-username>/BlossomGPT.git
cd BlossomGPT

# install the essentials
pip install -r requirements.txt

# check the GPU is awake 💤 → ⚡
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 🏋️ train

```bash
python train.py --config configs/bud.yaml
```

### ✍️ generate

```bash
python generate.py --checkpoint checkpoints/latest.pt --prompt "Once upon a time"
```

---

## 📝 sample outputs

> *coming soon… the model is still blooming 🌷*

<!--
Paste your favourite generations here! e.g.
**prompt:** Once upon a time
**BlossomGPT:** ...
-->

---

## 📈 training log

> *loss curves will go here once training starts 💕*

| run | size | data | steps | val loss | notes |
|---|---|---|---|---|---|
| 001 | 🌱 seedling | — | — | — | first bloom! |

---

## 🧠 things I've learned

- **Q, K, V**: query = what I'm looking for, key = what I offer, value = what I pass along 🔍
- **Scaling by √dₖ** keeps softmax from getting too spiky
- **Causal masks** stop the model peeking at the future 🙈
- *…more as I go!*

---

## 💌 acknowledgements

- 📚 **Sebastian Raschka**, *[Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch)*, the main guide for this project
- 🎥 **Andrej Karpathy**, *[Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)*
- 🖼️ **Jay Alammar**, *[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)*
- 📖 **TinyStories** dataset by Ronen Eldan and Yuanzhi Li

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:ff69b4,100:ffd1dc&height=120&section=footer" alt="footer wave"/>
</p>

<p align="center">
  made with 💗, PyTorch and a lot of <code>print(x.shape)</code>
</p>
