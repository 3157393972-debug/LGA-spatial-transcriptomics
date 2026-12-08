# Protocol boundaries for the revised manuscript

The source-to-target direction is used throughout. The revised manuscript's experimental settings are listed in Supplementary Table S2. Numerical-SVD orthogonal Procrustes on centered sections, without covariance whitening, is the default alignment. Minimum-change orthogonal completion and whitening are sensitivity analyses where specified.

| Manuscript item | Representation and alignment | Evaluation population |
| --- | --- | --- |
| Figs. 2–4; Table 1 | Paired GraphSAGE, donor-first equal-width spatial groups (K=7) or Oracle layers; centered numerical-SVD Procrustes; matched ZCA and uncentered ablations | Fixed common-class target spots |
| Fig. 5; Table 2 | Matched representation-construction arms on frozen GraphSAGE fits; numerical-SVD Procrustes where LT is evaluated | Fixed common-class for LT; whole-section covariance for covariance distance |
| Fig. 6 | PCA, random projection, GCN-AE and VAE; source rotations; section-specific pooled-quantile groups; centered numerical-SVD Procrustes | Fixed common-class target spots |
| Table 3; Table S6 | Independently fitted GraphSAGE or PCA; no ZCA by default; numerical-SVD Procrustes; minimum-change and whitening controls | All annotated target spots; the common-class mask agrees in the archived comparisons |
| Table S3A | Group-count sensitivity (K=3,5,7,10,15) on frozen paired embeddings; donor-first equal-width groups | Fixed common-class target spots |
| Table S3B | Spatial-axis, binning, orientation and coverage sensitivities on frozen paired embeddings | Each condition's fixed target population |
| Table S4 | Six orthogonal completions on the same frozen paired embeddings | Fixed common-class target spots |
| Table S5 | Independent GraphSAGE graph-rule sensitivity | All annotated target spots |
| Table S7 | Spatial-depth 1-NN and spatial-group-majority comparisons with LGA-Auto | Matched fixed populations for each paired comparison |
| Table S8 | Paired mouse sagittal sections with ordered Louvain pseudo-groups | All post-QC target pseudo-group labels |

The original Protocol v2 source, frozen v3 tree and current numerical records are mapped in [Results index](RESULTS_INDEX.md). Older union-graph and donor-axis experiments in `results/` remain historical controls. Their scores, grouping, masks and completion settings must not be substituted for the revised manuscript's source records. Current Fig. 6 records are in `results/figure6/current/`; see [Release status](RELEASE_STATUS.md) for the remaining public-input verification boundary.

The public `harmonize()` entry point defaults to no whitening and numerical-SVD completion. Its `min_change` option and `conditional` whitening option are explicit comparison settings. The separate historical `posthoc_evaluation()` routine retains pooled-quantile grouping and several comparator arms; invoking it does not select the revised manuscript's main protocol automatically.
