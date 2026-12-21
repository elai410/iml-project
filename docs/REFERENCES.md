# References

Work the project builds on or compares with. `docs/RELATED_WORK.md` (21 December 2026) places the
results in this literature; the papers it lists have checked DOIs, and those marked there as not read
in full need checking before any detail is relied on. For the entries below without that check,
confirm the authors, title, venue and the specific claim against the paper itself, and record what you
checked.

| Work | Why it matters here | Status |
| --- | --- | --- |
| Guilhot, Blayney and Dong (2026), arXiv:2612.12889 | diagnoses depth-generalization failures on nested arithmetic as failures to find operands; reports a standard model far below an oracle parse at depths 5 to 8; uses postfix and tree-shape test sets | DOI checked; read through a summary of the full text (21 Dec); see `docs/RELATED_WORK.md` |
| Csordás, Irie and Schmidhuber (2022), "The Neural Data Router" (ICLR 2022) | looped Transformer with nearest-match (geometric) attention and a copy gate; the `--family geometric` baseline follows it | verify before citing |
| Ruoss et al. (2023), "Randomized Positional Encodings Boost Length Generalization of Transformers" (ACL 2023) | random increasing positions in training; the `--rand_pos` arm | verify before citing |
| Raffel et al. (2020), "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (JMLR) | the bucketed relative position bias used for token offsets | verify before citing |
| Ito, Puri, Campbell and Ram (2026), arXiv:2608.31067 | tiny universal transformer that counts parenthesis depth and routes with masked hard attention; trained on depths 1 and 2, exact to depth 30 on Boolean, mod-10 arithmetic and ListOps; the closest match to the E5/E7 design | DOI checked; read through a summary of the full text |
| Kaszás, Roy and Murray (2026), arXiv:2612.16736 | proves that soft (expected-value) stack actions accumulate variance, so retrieval fails on longer inputs even when the most likely actions are correct; the closest match to the hidden-error test | DOI checked; read in excerpts of its CC BY full text |
| Veličković et al. (2024), arXiv:2410.01104, ICML 2025 | proves that softmax attention disperses as inputs grow | DOI checked; read through a summary of the full text |
| Rodionov and Prokhorenkova (2024), arXiv:2402.11628, ICML 2025 | discrete states and hard attention give exact size generalization on graph algorithms; soft attention weight on the correct pointer decays with size | DOI checked; read through a summary of the full text |
| Schoenholz et al. (2016), arXiv:1611.01232 | forward signal propagation in deep random networks and its tie to vanishing and exploding gradients | DOI checked; read through a summary of the full text |
| Evans and Schulman (1999), doi:10.1109/18.796377 | information decays through noisy gates; depth lower bounds for noisy circuits | DOI checked; abstract only |
| Helen's earlier STT and HSTT work | the recurrent state (STT) and pointer stack with hard inference (HSTT) that her designs may use | Helen has the citation |

Add entries as they are read, with the claim each one supports.
