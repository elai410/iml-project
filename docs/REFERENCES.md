# References

Work the project builds on or compares with. Nothing here has been checked against the source in
this repository; before citing, confirm the authors, title, venue and the specific claim against the
paper itself, and record what you checked.

| Work | Why it matters here | Status |
| --- | --- | --- |
| Guilhot, Blayney and Dong (2026), arXiv:2612.12889 | diagnoses depth-generalization failures on nested arithmetic as failures to find operands; reports a standard model far below an oracle parse at depths 5 to 8; uses postfix and tree-shape test sets | cited in the protocol note; verify before citing |
| Csordás, Irie and Schmidhuber (2022), "The Neural Data Router" (ICLR 2022) | looped Transformer with nearest-match (geometric) attention and a copy gate; the `--family geometric` baseline follows it | verify before citing |
| Ruoss et al. (2023), "Randomized Positional Encodings Boost Length Generalization of Transformers" (ACL 2023) | random increasing positions in training; the `--rand_pos` arm | verify before citing |
| Raffel et al. (2020), "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (JMLR) | the bucketed relative position bias used for token offsets | verify before citing |
| Helen's earlier STT and HSTT work | the recurrent state (STT) and pointer stack with hard inference (HSTT) that her designs may use | Helen has the citation |

Add entries as they are read, with the claim each one supports.
