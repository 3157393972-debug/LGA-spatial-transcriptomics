library(Matrix)

samples <- c("151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672")

for(sid in samples) {
  cat("Converting", sid, "...\n")
  obj <- readRDS(sprintf("/root/autodl-tmp/j/dlpfc_%s_raw.rds", sid))
  
  counts <- obj[["counts"]]
  counts_sparse <- as(counts, "dgCMatrix")
  writeMM(counts_sparse, sprintf("/root/autodl-tmp/j/dlpfc_%s_counts.mtx", sid))
  
  write.csv(obj[["coords"]], sprintf("/root/autodl-tmp/j/dlpfc_%s_coords.csv", sid), row.names=FALSE)
  write.csv(data.frame(layer=obj[["layer_labels"]]), sprintf("/root/autodl-tmp/j/dlpfc_%s_labels.csv", sid), row.names=FALSE)
  
  cat(sprintf("  Done: %d spots, %d genes\n", ncol(counts), nrow(counts)))
}
cat("All done!\n")
