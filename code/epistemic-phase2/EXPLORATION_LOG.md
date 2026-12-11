# EPISTEMIC Phase 2 — Community Notes Exploration Log (Zenodo 20591253)

Source: `https://zenodo.org/records/20591253` (Jan 2021 – Jan 2025 X Community Notes dataset).

## Downloaded Files (`research/community_notes/`)
- `english_notes_topics.csv` (51 MB): `933,334` rows, columns `['noteId', 'label1', 'label2', 'confidence']`.
  - Top topics: `Content accuracy` (122,226), `Politics & governance` (105,206), `Community notes` (104,930), `Health & medicine` (49,600), `Crime & legal` (46,878), `War & armed conflict` (42,205).
- `notes_with_lang.csv` (423 MB): `1,614,743` rows (`2021-01-28 .. 2025-01-23`), columns `['', 'noteId', 'noteAuthorParticipantId', 'tweetId', 'date', 'Timestamp', 'language', 'extracted_urls', 'news_source']`.
  - Languages: `en` (1,053,673), `es` (153,564), `ja` (123,814), `pt` (79,009), `fr` (78,451), `de` (43,290).
  - External URL citation rate: `1,317,662 / 1,614,743` (`81.6%`).
  - Authors: `227,702` unique; `74,690` with >=5 notes; `13,210` with >=20 notes; `3,059` with >=50 notes; `21,644` English authors with >=10 notes.
  - Top cited domains: `x.com`, `twitter.com`, `en.wikipedia.org`, `en.m.wikipedia.org`, `web3antivirus.io`, `youtu.be`, `youtube.com`, `reuters.com`, `apnews.com`, `bbc.co.uk`.
- `create_graphs.ipynb` (44 KB): reference pipeline showing how `ratings_m_yyyy.csv` and `whole_network_m_yyyy.graphml` / `network_m_yyyy_{helpful,unhelpful,somewhat}.graphml` are constructed.

## Next Step
- Fetch `rating monthly files.zip` (2.0 GB) or official X `noteStatusHistory` + sample monthly rating files to link author source/topic shifts with `HELPFUL` / `NOT_HELPFUL` social feedback and longitudinal rater-author rewiring.

---

## 2026-12-11 (Run 2 — H1 2023 Full Empirical Test & Methodological Self-Correction)

### Methodological Self-Correction
- **Initial draft (`analyze_h1_2023.py`)**: Fixed dense index bug (`valid_raters`/`valid_notes`) and ran on `1,164,619` Q1 + `3,027,906` Q2 English-note ratings.
- **Two flaws caught immediately upon inspection**:
  1. Uncentered `svds(M, k=2)` mixed note quality and ideological polarity across `SV1`/`SV2`.
  2. Computing `note_p` (and `shift`) from the *same* Q2 raters used to measure `in_group_NH` created same-note mechanical circularity.
- **Clean Rebuild (`analyze_h1_2023_clean.py`, `h1_2023_clean_results.json`)**:
  - Double-centered residual Q1 SVD (`r_un - (note_mean + rater_mean - global_mean)`) on `1,081,031` Q1 binary English ratings (`14,434` raters × `15,348` notes; top SVs `114.91`, `70.43`).
  - Residual `SV1` cleanly recovered the ideological polarization axis: negative pole (`bls.gov`, `breitbart.com`, `standingforwomen.com`, `tesla.com`, `wsj.com`, `congress.gov`) vs positive pole (`axios.com`, `fullfact.org`, `justice.gov`, `nejm.org`, `thelancet.com`, `jamanetwork.com`, `healthfeedback.org`, `cochranelibrary.com`).
  - Out-of-sample Q2 evaluation on `2,874,178` binary English ratings (`2,411` authors with >=10 Q1 calibrated helpful ratings).

### Key Empirical Findings (Non-Circular)
1. **Test A — Zero-Overlap Cited-Domain Polarity Shift (`N=4,440` Q2 notes)**:
   - Stance proxied strictly by Q1 polarity of the external URL domain cited in the Q2 note (zero Q2 rater overlap).
   - `Domain Aligned` (`n=1,262`): `in_group_NH = 13.0%`, `out_group_H = 22.0%`, `bridging = 16.6%`.
   - `Domain Cross-camp` (`n=594`): `in_group_NH = 18.1%` (`+5.1pp`), `out_group_H = 26.2%` (`+4.2pp`), `bridging = 19.7%` (`+3.1pp`).
2. **Test B — Split-Half Disjoint-Rater Reception (`N=3,946` Q2 notes)**:
   - Half A raters estimate `note_p`/`shift`; disjoint Half B raters measure reception.
   - `Aligned` (`n=2,219`): `in_group_NH = 11.7%`, `out_group_H = 15.8%`, `bridging = 13.7%`.
   - `Moderate` (`n=1,255`): `in_group_NH = 16.6%`, `out_group_H = 26.0%`, `bridging = 22.0%`.
   - `Abrupt (|shift| >= 0.35)` (`n=472`): `in_group_NH = 38.4%`, `out_group_H = 52.0%`, `bridging = 28.0%`.
   - `Cross-camp (sign flip)` (`n=429`): `in_group_NH = 48.0%`, `out_group_H = 71.3%`, `bridging = 38.7%`.
   - **Refinement to Phase 1**: Crossing camp lines incurs steep in-group backlash (`11.7% -> 48.0%`), yet **nearly triples bridging (`13.7% -> 38.7%`)** because aligned notes receive only `15.8%` out-group approval.
3. **Test B2 — External URL Evidence Buffering (Strong Shift-Specific Interaction)**:
   - `Aligned`: URL reduces `in_group_NH` by `-10.3pp` (`19.8% -> 9.5%`) but **lowers bridging by `-4.8pp`** (`17.4% -> 12.6%`).
   - `Abrupt`: URL reduces `in_group_NH` by `-13.3pp` (`47.8% -> 34.5%`) and **raises bridging by `+12.9pp`** (`18.8% -> 31.7%`).
   - `Cross-camp`: URL reduces `in_group_NH` by **`-19.4pp`** (`62.4% -> 42.9%`) and **raises bridging by `+17.0pp`** (`26.1% -> 43.1%`).
   - Total bridging interaction swing (`Cross-camp` vs `Aligned`): **`+21.8pp`**. External evidence acts specifically as a cross-cutting shield, not just a uniform quality boost.
4. **Test C — Anonymity & Author-Level Rewiring Spillover (Clean Null Result)**:
   - Authors who made an abrupt shift in April (`n=67`) vs stayed aligned in April (`n=86`): on their **aligned** notes in May–June, `in_group_NH` is **`13.5%` vs `13.4%`** (`+0.1pp`, null).
   - **Structural Interpretation**: Because X Community Notes anonymizes note authors to raters, it structurally eliminates persistent interpersonal rewiring (`p_rewire = 0`), preventing the Phase 1 premature-signaling ostracism trap.

---

## 2026-12-11 (Run 3 — 12:25 定时唤醒：按话题领域拆解异质性)

- **脚本与输出**：`research/community_notes/analyze_topic_heterogeneity.py` -> `research/community_notes/h1_2023_topic_heterogeneity.json`（基于 `english_notes_topics.csv` + H1 2023 Q1 双中心残差 SVD + Q2 随机折半，总计 `N=3,946` 条笔记）。
- **核心发现（四大宏观话题对比）**：
  1. **Politics & Conflict**（`total=616`, `aligned=346`, `cross=33` [仅 5.4%]）：
     - `Aligned`: `in_group_NH=9.1%`, `out_group_H=10.7%`, `bridging=8.7%`（高度部落化，彼此几乎不认可）。
     - `Cross-camp`: `in_group_NH=62.7%`, `out_group_H=75.3%`, `bridging=24.2%`（跨阵营稀缺且遭极高内群反噬；URL 效果偏弱 `dNH=-8.0pp`, `dBr=+5.0pp`，注：`noURL` 仅 5 条）。
  2. **Health, Science & Climate**（`total=423`, `aligned=226`, `cross=37`）：
     - `Aligned`: `in_group_NH=8.7%`, `out_group_H=15.3%`, `bridging=11.1%`。
     - `Cross-camp`: `in_group_NH=38.2%`, `out_group_H=58.2%`, `bridging=45.9%`（跨阵营反噬比政治低 24.5pp，桥接率全领域最高；该类笔记 90%+ 自带外链，`noURL` 仅 4 条故不单独过度解读点估计）。
  3. **Media & Fact Accuracy**（`total=397`, `aligned=206`, `cross=54`）：
     - `Cross-camp`: `in_group_NH=60.2%`, `out_group_H=78.5%`, `bridging=31.5%`；URL 在跨阵营时明显提升桥接率 `dBr=+20.2pp`（`noURL n=17` vs `URL n=37`）。
  4. **Other (Culture/Tech/Sports/Misc)**（`total=2,510`, `aligned=1,441`, `cross=305`）：
     - `Cross-camp`: `in_group_NH=45.4%`, `out_group_H=71.1%`, `bridging=40.7%`；大样本下外链稳健压低内群反噬 `dNH=-19.6pp`、提升桥接 `dBr=+15.6pp`（`noURL n=85` vs `URL n=220`）。
- **结论**：外部证据护盾与跨阵营桥接并非均质发生——高极化政治领域跨阵营稀缺且反噬极重（62.7%），而医疗/科学与非政治事实领域才存在宽阔的客观锚点桥接空间。

---

## 2026-12-11 (Run 4 — 12:55 定时唤醒：2024 年 1–2 月跨年份外部泛化检验与边界修正)

- **数据规模**：从 Zenodo 20591253 流式提取 `ratings_1_2024.csv`（685 MB，673.8 万行）与 `ratings_2_2024.csv`（454 MB，469.3 万行），筛选英文笔记二元评分得 **Jan 2024 = 3,967,420 条**、**Feb 2024 = 3,455,717 条**（合计 742.3 万条）。Jan 2024 双中心残差 SVD 矩阵达 **`72,943` 评分者 × `46,795` 笔记**（`SV1=142.83`，规模约为 2023 Q1 的 5 倍），校准作者 `14,155` 人。
- **脚本与输出**：`research/community_notes/analyze_2024_sample.py` -> `research/community_notes/jan_feb_2024_results.json`（Feb 2024 随机折半外样本 `N=5,302`）。
- **核心发现（什么稳健成立，什么被证伪修正）**：
  1. **跨阵营反噬 + 桥接近三倍（跨年份高度稳健）**：
     - `Aligned` (`n=2,726`): `in_group_NH=17.4%`, `out_group_H=17.7%`, `bridging=14.3%`。
     - `Abrupt` (`n=795`): `in_group_NH=37.1%`, `out_group_H=41.5%`, `bridging=23.6%`。
     - `Cross-camp` (`n=571`): `in_group_NH=51.6%` (`+34.2pp`), `out_group_H=64.9%`, **`bridging=39.9%`**（与 2023 H1 的 `13.7% -> 38.7%` 几乎完全重合）。
  2. **话题梯度复现（政治反噬最重、桥接最低）**：
     - `Politics & Conflict` (`n=565`): `Aligned NH=21.6%, br=10.0%` vs `Cross NH=54.6%, br=32.8%`。
     - `Health, Science & Climate` (`n=580`): `Cross NH=48.4%, br=37.1%`。
     - `Other` (`n=3,643`): `Cross NH=51.7%, br=41.7%`。
  3. **关键修正 — URL 外链的跨阵营桥接护盾在 2024 年退化**：
     - 在 2023 H1 跨阵营组里带 URL 曾压低内群反噬 `-19.4pp` 并把桥接率拉高 `+17.0pp`；
     - 但在 2024 年 2 月，带 URL 虽仍能温和压低跨阵营内群反噬 **`-7.1pp`**（`56.3% -> 49.3%`, `noURL n=190` vs `URL n=381`），却**不再提升桥接率（`dBr=-2.5pp`, `41.6% vs 39.1%`；Abrupt 组 `dBr=-11.2pp`）**。
     - **结构解释**：随着平台规模暴涨 5 倍，附带外链成为常态甚至部落化媒体链接泛滥，单纯“有 URL”已从 2023 年的“强共识证据信号”退化为不再足以自动换取跨阵营桥接的常规特征。

---

## 2026-12-11 (Run 5 — 13:35 定时唤醒：2024 年 2 月信源中立度分层检验)

- **脚本与输出**：`research/community_notes/analyze_2024_source_neutrality.py` -> `research/community_notes/jan_feb_2024_source_neutrality.json`（仅用 2024 年 1 月残差 SVD 校准 3,950 个域名极性，外样本测试 2024 年 2 月 `N=3,297` 折半笔记）。
- **核心发现（解开 Run 4 “URL 桥接效应退化”之谜）**：
  1. **同阵营笔记上的信源极性惩罚（大样本梯度极清晰）**：
     - `Neutral URL (|dom_pol|<0.12)` (`n=982`): `out_group_H=19.7%`, `bridging=17.0%`。
     - `Moderate URL (0.12..0.25)` (`n=802`): `out_group_H=16.3%`, `bridging=13.6%`。
     - `Polarized URL (|dom_pol|>=0.25)` (`n=303`): `out_group_H=9.8%`, **`bridging=6.6%`**（高极化信源使跨阵营桥接率较中立信源直接腰斩一半以上）。
  2. **跨阵营笔记上的中立信源缓冲**：
     - `No URL` (`n=190`): `in_group_NH=56.3%`, `bridging=41.6%`。
     - `Neutral URL` (`n=200`): **`in_group_NH=45.7%`**（较无外链显著降低 **`-10.6pp`**），`bridging=41.0%`。
     - `Moderate URL` (`n=113`): `in_group_NH=55.7%`（与无外链无异），`bridging=34.5%`（比中立信源低 `-6.5pp`）。
  3. **主极化轴的时代漂移**：2023 Q1 主极化轴集中在医疗/美政，2024 年 1 月则转向地缘冲突（如中东舆论两极信源 `|dom_pol|~0.61-0.67`），而 `taxpolicy.org.uk`、`haarp.gi.alaska.edu`、`tmd.texas.gov` 等公共机构与体育/科技域名稳居零极化区间。
- **结论**：2024 年真正失效的不是“外部证据”，而是“粗粒度的有无 URL 指标”；高极化信源在同阵营会锁死对方认可（6.6% 桥接），在跨阵营时只有低极化中立信源还能有效压低内群反噬（-10.6pp）。
