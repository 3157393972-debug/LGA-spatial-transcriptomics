library(SingleCellExperiment)
library(Matrix)

load("/root/autodl-tmp/Human_DLPFC_Visium_sce.Rdata", verbose=FALSE)
cat("SCE dim:", dim(sce), "\n")

target_samples <- c("151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672")

for(sid in target_samples) {
  cat("Exporting", sid, "...\n")
  idx <- which(sce$sample_name == sid)
  cat(sprintf("  %d spots\n", length(idx)))
  
  counts <- as.matrix(assay(sce, "counts")[, idx, drop=FALSE])
  coords <- as.matrix(colData(sce)[idx, c("imagerow", "imagecol")])
  labels <- as.character(sce$layer_guess_reordered[idx])
  labels <- gsub("Layer", "Layer_", labels)
  
  out <- list(counts=counts, coords=coords, layer_labels=labels, sample_id=sid)
  saveRDS(out, sprintf("/root/autodl-tmp/j/dlpfc_%s_raw.rds", sid))
  cat(sprintf("  Saved: %d genes, %d spots, labels: %s\n", nrow(counts), ncol(counts), paste(sort(unique(labels)), collapse=", ")))
}
cat("Done!\n")
