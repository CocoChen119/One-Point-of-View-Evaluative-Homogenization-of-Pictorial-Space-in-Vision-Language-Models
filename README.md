# One Point of View

**Evaluative Homogenization of Pictorial Space in Vision–Language Models**

[Paper (arXiv:2612.15029)](https://arxiv.org/abs/2612.15029) ·
[Website](https://cocochen119.github.io/One-Point-of-View-Evaluative-Homogenization-of-Pictorial-Space-in-Vision-Language-Models/) ·
Qianpu Chen & Derya Soydaner · LIACS, Leiden University

This repository releases the **PictoSpace** dataset (QC-cleaned works), paired evaluation set, project website, paper figures, and supporting code.

## Abstract (short)

Cultural homogenization in AI concerns not only what models generate, but also the standards by which they evaluate cultural expressions. PictoSpace labels artworks by **projection independently of cultural tradition**, enabling matched pairs, rendering interventions, and geometric controls. Across nine VLMs, Western works are judged more spatially accurate in **85%** of responses even when both use linear perspective; removing rendering can reverse the preference for Japanese linear prints (**89% → 45%**). We call this **evaluative homogenization**.

## Repository layout

```
data/
  works.csv          # 300 works (core + extended) after museum-metadata QC
  pairs.csv          # pairs whose both sides are in works.csv
  images/original/   # JPEG exports (≤1600px)
  README.md
figures/             # paper figures
site/                # project website (static)
src/pictospace/      # dataset / analysis utilities
configs/             # label rules & taxonomy
```

## Dataset

| Split | Count |
|------|------:|
| Works (final) | **300** |
| Designs | 288 |
| Artists | 145 |
| Regions (excl. unknown) | 16 |
| East Asian · linear / non-linear | 78 / 70 |
| Western · linear / non-linear | 73 / 58 |
| Other · non-linear (+ mixed EA) | 18 (+ 3 mixed) |

Excluded items (photographs, sculpture, ceramics, mirrors, seed-label mismatches, etc.) are **not** included.

## Website

Live (GitHub Pages): https://cocochen119.github.io/One-Point-of-View-Evaluative-Homogenization-of-Pictorial-Space-in-Vision-Language-Models/

Source is `site/`; pushes to `main` that touch `site/` deploy automatically via Actions.

```bash
cd site && python3 -m http.server 8765
```

## Citation

```bibtex
@article{chen2026onepoint,
  title   = {One Point of View: Evaluative Homogenization of Pictorial Space in Vision--Language Models},
  author  = {Chen, Qianpu and Soydaner, Derya},
  year    = {2026},
  eprint  = {2612.15029},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url     = {https://arxiv.org/abs/2612.15029}
}
```

## License

- **Code:** MIT (unless noted otherwise in file headers).
- **Images:** public-domain / museum open-access works; retain source URLs in `works.csv`. Follow each museum’s terms for redistribution.
