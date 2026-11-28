# Evaluation protocols

The manuscript evaluates latent-coordinate compatibility under several settings. Each setting uses the correspondence and scoring rules specified for that experiment.

| Analysis | Representation and correspondence | Evaluation |
| --- | --- | --- |
| Controlled perturbation, Figures 2–4 | Paired training followed by orthogonal perturbations; numerical SVD Procrustes completion | Anatomical label transfer across DLPFC sections |
| Representation-construction mismatch, Figure 5 | Shared or section-specific feature selection and encoder parameters | Whole-section covariance distances and correspondence-informed LGA-Oracle |
| Independent-section analyses, Tables S8–S9 | Separately fitted GraphSAGE and PCA representations; minimum-change Procrustes completion | Pair-level and donor-level label transfer and balanced accuracy |
| Coordinate-selected mouse sagittal analysis, Table S6 | Ordered spatial pseudo-groups for fitting | Full-target transfer of those spatial pseudo-groups |

The union-kNN primary paired implementation in `analysis/union_primary/verified_stage/` computes a stage-specific class intersection from true target labels and transferred predictions; its evaluated target population can therefore change by stage. The Fig. S1B calculation uses a fixed common-class target set. The matched graph-rule sensitivity control reported in the response to the editor uses a fixed population for within-comparison scoring and has its own result records. Table S10 states the population for each experiment.

LGA-Auto forms correspondences from an ordered spatial axis and a tissue-informed group count. LGA-Oracle forms correspondences from anatomical labels. In the mouse analysis, each section retains spots above the section-specific 60th percentile of the second spatial coordinate. A 10-neighbor graph of spatial coordinates is partitioned by Louvain clustering (resolution 0.3); communities are ordered by mean projection onto the source-derived convex-hull axis and assigned to at most seven pseudo-groups. Those groups define both correspondence and scoring labels. The coordinate selection is not an anatomical boundary. Donors, section pairs, seeds and rotations have different replication roles and are identified with their results.

The paired pipeline filters spots without a layer annotation before training, using annotation availability to select its training population. The Donor 3 input objects similarly retain spots in the public annotation table. The encoder and LGA-Auto do not use the layer categories as training targets or correspondence labels; their target section is available transductively through expression and coordinates. The auxiliary LGA-Source variant uses the target class list to restrict source centroids. Oracle is correspondence-informed. A linear-probe holdout evaluates a classifier fitted to computed embeddings. Mouse pseudo-group scores measure transfer of the spatial groups used for alignment.

The public `harmonize()` API defaults to Procrustes-only, minimum-change completion for independently fitted embeddings. Conditional ZCA at tau 0.1 remains a reported comparator; the union-kNN Tables S8–S9 records use minimum-change completion. Paired controlled perturbations use full ZCA and numerical-SVD completion.

