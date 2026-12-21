# Related work and where our results sit

Written on 21 December 2026 to place the project's results in the literature. Every DOI below was
checked. A paper marked "(not read in full)" is cited from its abstract or from another paper's
description of it: check it before relying on any detail. Section 7 says how this bears on describing
the results.

## 1. Length versus depth

Most work on length generalization in arithmetic is about longer numbers: adding or multiplying
operands with more digits than in training. There, the fix is mostly in the position encoding.
[Jelassi et al. 2023](https://doi.org/10.48550/arXiv.2306.15400) (not read in full) report that
relative position embeddings let a model trained on 5-digit additions add 15-digit numbers, but not
multiply them. Position coupling ([Cho et al. 2024](https://doi.org/10.48550/arXiv.2405.20671), not
read in full) and Abacus embeddings ([McLeish et al. 2024](https://doi.org/10.48550/arXiv.2405.17399),
not read in full) build the alignment of digits into the positions.

Our task varies nesting depth instead. A deeper expression is not only longer: each operator has to
find its two operands in a tree larger than any seen in training. On formal-language benchmarks,
standard sequence models fail to extrapolate on many such structured tasks
([Delétang et al. 2022](https://doi.org/10.48550/arXiv.2207.02098), not read in full).

## 2. Learned soft models fail past the training depth, and finding operands is the bottleneck

[Guilhot, Blayney and Dong 2026](https://doi.org/10.48550/arXiv.2612.12889) train looped Transformers
(about 0.53M parameters, RoPE) on postfix arithmetic trees over Z11 with +, - and x, at depths 1 to 4,
and test them up to depth 8. The models fit the training range but average 0.23 at depths 5 to 8
(chance 0.09). A model given access to the true operands stays near 1.00, and masking a trained
model's attention to the true operand positions at test time recovers part of the gap. At depth 8,
78% of the wrong operators on complete trees fail to reach their operands, against under 1% that
compute wrongly. The authors conclude that more computation steps are not enough: a model must also
learn to locate operands in a way that holds beyond the training range. The softmax baselines of
[Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067) likewise fall toward chance just past
their training depths.

E1 reaches the same conclusion with a different architecture and notation (fully parenthesized infix
expressions, mod 7). Every learned arm is near chance at depths 12 and 16 (11.5 to 17.7% on Test E,
chance 14.3%), while ORACLE, given the parse, answers 99.6 to 100% there. Execution was not the
bottleneck; routing was.

## 3. What works: structure plus discrete steps

[Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067) build a universal transformer that
evaluates fully parenthesized expressions by repeated circuit reduction. Its positional encoding counts
parenthesis depth, and its attention is masked and hard (binary routing, no softmax). Trained from
random initialization on depths 1 and 2 only, the learned models (924 parameters for arithmetic) score
1.000 at every tested depth from 3 to 30, with 100 problems per depth, on Boolean expressions, mod-10
arithmetic and ListOps. The authors name two limits: inputs must be fully parenthesized, so the model
counts brackets instead of inferring structure, and exactness relies on discrete components.

For graph algorithms, [Rodionov and Prokhorenkova 2024](https://doi.org/10.48550/arXiv.2402.11628)
(ICML 2025) get the same kind of result with discrete states and hard attention: trained on graphs of
at most 16 nodes, their models are perfect on graphs of up to 1,600 nodes, and because states and
transitions are finite, a trained model can be checked case by case.

Our exploration (E5, confirmed by the preregistered replication E7) is a learned instance of this
recipe. The model is given the bracket count, learns a routing rule over relative nesting levels and a
table per operator, and once its routing and tables are made discrete it is exact far past its
training depths and passes a cell-by-cell rule check. It agrees with Ito et al.; it does not go beyond
them.

## 4. Why soft models fail even with the right program

Several lines of work describe one mechanism: a soft, probability-weighted version of a discrete step
carries a little uncertainty, and over many steps the uncertainty accumulates until the right answer
stops winning.

- [Kaszás, Roy and Murray 2026](https://doi.org/10.48550/arXiv.2612.16736) prove it for differentiable
  stacks. Such a stack stores the expected state of a randomized discrete stack, so the probability of
  retrieving a token pushed n steps earlier is at most 2C/sqrt(V_n), where V_n is the total variance of
  the stack actions over those steps and C is the Kolmogorov-Rogozin constant. With softmax actions
  and bounded logits this is O(n^-1/2) on every input, whether or not the most likely actions are
  correct. In trained StackRNNs, errors begin where the retrieval probability falls below 1/2.
- [Veličković et al. 2024](https://doi.org/10.48550/arXiv.2410.01104) (ICML 2025) prove that softmax
  attention over a finite vocabulary must disperse: for any threshold, long enough inputs make every
  attention coefficient smaller than it. Attention that is sharp on short inputs blurs on long ones.
- [Rodionov and Prokhorenkova 2024](https://doi.org/10.48550/arXiv.2402.11628) measure this in an
  ablation: with soft attention, the weight on the correct pointer falls from 0.97 on 16-node graphs
  to 0.76 at 160 nodes, 0.38 at 800 and 0.24 at 1,600, by which point the choice is wrong. Their
  hard-attention models do not show the decline.
- [Evans and Schulman 1999](https://doi.org/10.1109/18.796377) (not read in full) give the classical
  version for circuits of noisy gates: information about the input decays as it passes through noisy
  components, so reliable circuits must be deeper, and above a noise threshold reliable computation is
  impossible.

The deeper-expressions test of E7 (`shared/eddy/E7_replication/AMENDMENT_deeper.md`, H4 to H6)
measures this mechanism in soft operator tables as expressions get deeper: with the tables as trained,
accuracy stays perfect while the probability of the correct answer falls, until answers start to flip;
with the same tables made one-hot, the model is exact. This is a new instance of a known mechanism,
not a new mechanism.

## 5. The forward counterpart of vanishing gradients

The analogy with vanishing gradients has a formal counterpart in the theory of signal propagation in
deep random networks. [Schoenholz et al. 2016](https://doi.org/10.48550/arXiv.1611.01232) show that
the correlation between two inputs' signals relaxes to a fixed point over a depth scale xi_c, so deep
layers forget how the inputs differed. In the ordered phase, the same mean-field quantity chi_1 sets
the depth over which gradients vanish (1/xi_grad = -log chi_1), and the covariance between gradients
decays over the same xi_c as forward signals. Networks train roughly when their depth is not much
larger than xi_c (up to about 6 xi_c in their experiments). That theory is about random networks at
initialization; our model is trained and evaluated at test time, so the link is an analogy with a
formal precedent, not the same result.

## 6. Helen's experiment in this picture

Helen's STT adds structural recurrence to a Transformer of the same size. At length 255, eight times
the training length, it leads the standard Transformer by 40.9 token-accuracy points on the + and -
task and by 24.7 on the +, - and x task. In her runs, whole-value accuracy at lengths 127 to 255 is
18.1 to 21.3%, close to the 20% chance level. This matches the picture above: structure helps a soft
model a great deal, but without discrete steps it still degrades as expressions grow. Whether the
mechanism of section 4 explains her models' errors has not been tested.

## 7. How to describe the results

- The phenomenon needs no new name. Plain descriptions, such as error or uncertainty accumulating
  over soft steps, or signal decay with depth, match the literature's own terms; cite section 4.
- E1's routing bottleneck is consistent with Guilhot et al. 2026; the exact extrapolation of the
  discretized model with Ito et al. 2026; the hidden decay with Kaszás et al. 2026 and Veličković et
  al. 2024. These are confirmations in a different architecture and task, not new findings.
- What our runs add: preregistered tests reported whether they held or not; a direct comparison inside
  one trained model (its tables as trained against the same tables made one-hot); and, as Kaszás et
  al. found for stacks, evidence that accuracy alone hides the decay until it crosses a threshold, so
  an accuracy test to depth 30 or 64 cannot tell an exact program from one that is slowly failing.

## 8. Directions the literature leaves open

- Learn the structure instead of giving it. Ito et al. list given brackets as a limitation, and
  Guilhot et al. identify locating operands as the main obstacle.
- Test whether the probability of the correct answer predicts where errors begin across
  architectures, including Helen's STT, as Kaszás et al. show for stacks.

## References

- Cho, H., Cha, J., Awasthi, P., et al. (2024). Position Coupling: Improving Length Generalization of
  Arithmetic Transformers Using Task Structure. NeurIPS 2024. https://doi.org/10.48550/arXiv.2405.20671
  (not read in full)
- Delétang, G., Ruoss, A., Grau-Moya, J., et al. (2022). Neural Networks and the Chomsky Hierarchy.
  https://doi.org/10.48550/arXiv.2207.02098 (not read in full)
- Evans, W. S., and Schulman, L. J. (1999). Signal propagation and noisy circuits. IEEE Transactions on
  Information Theory 45(7), 2367-2373. https://doi.org/10.1109/18.796377 (not read in full)
- Guilhot, Q., Blayney, H., and Dong, X. (2026). Depth Is Not Enough: Compositional Generalization in
  Looped Transformers. https://doi.org/10.48550/arXiv.2612.12889
- Ito, T., Puri, R., Campbell, M., and Ram, P. (2026). Universal Transformers for Circuit
  Computations: Perfect Length Generalization in Tiny Transformers.
  https://doi.org/10.48550/arXiv.2608.31067
- Jelassi, S., d'Ascoli, S., Domingo-Enrich, C., et al. (2023). Length Generalization in Arithmetic
  Transformers. https://doi.org/10.48550/arXiv.2306.15400 (not read in full)
- Kaszás, B., Roy, S., and Murray, M. (2026). Length Generalisation Failure in Differentiable Stacks.
  https://doi.org/10.48550/arXiv.2612.16736
- McLeish, S., Bansal, A., Stein, A., et al. (2024). Transformers Can Do Arithmetic with the Right
  Embeddings. https://doi.org/10.48550/arXiv.2405.17399 (not read in full)
- Rodionov, G., and Prokhorenkova, L. (2024). Discrete Neural Algorithmic Reasoning. ICML 2025.
  https://doi.org/10.48550/arXiv.2402.11628
- Schoenholz, S. S., Gilmer, J., Ganguli, S., et al. (2016). Deep Information Propagation.
  https://doi.org/10.48550/arXiv.1611.01232
- Veličković, P., Perivolaropoulos, C., Barbero, F., et al. (2024). Softmax is not Enough (for Sharp
  Size Generalisation). ICML 2025. https://doi.org/10.48550/arXiv.2410.01104

Coverage: except Kaszás et al. 2026, read in excerpts of its CC BY full text, the papers above were
read through automatic summaries of their full text rather than the text itself, so check an exact
number against the paper before reusing it. Preprints from the last few weeks may be missing.
