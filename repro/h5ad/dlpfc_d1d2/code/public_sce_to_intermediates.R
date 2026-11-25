#!/usr/bin/env Rscript
# Reproduce the archived D1/D2 SCE -> RDS -> MTX/coords/labels operations.
# The source SCE can be the archived Rdata or spatialLIBD::fetch_data("sce").
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3 || !(args[[1]] %in% c("archive", "public"))) {
  stop("Usage: Rscript public_sce_to_intermediates.R archive <sce.Rdata> <out-dir>\n",
       "   or: Rscript public_sce_to_intermediates.R public - <out-dir>")
}
suppressPackageStartupMessages(library(SingleCellExperiment))
suppressPackageStartupMessages(library(Matrix))
mode <- args[[1]]
if (mode == "archive") {
  env <- new.env(parent = baseenv())
  load(args[[2]], envir = env)
  if (!exists("sce", envir = env, inherits = FALSE)) stop("Rdata must contain 'sce'")
  sce <- get("sce", envir = env, inherits = FALSE)
} else {
  suppressPackageStartupMessages(library(spatialLIBD))
  sce <- spatialLIBD::fetch_data(type = "sce")
}
out_dir <- args[[3]]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
stopifnot(identical(dim(sce), c(33538L, 47681L)))
stopifnot(length(rownames(sce)) == nrow(sce), length(colnames(sce)) == ncol(sce))
samples <- c("151507", "151508", "151509", "151510",
             "151669", "151670", "151671", "151672")
expected_n <- c(4226L, 4384L, 4789L, 4634L, 3661L, 3498L, 4110L, 4015L)
writeLines(rownames(sce), file.path(out_dir, "sce_gene_ids.txt"))
for (j in seq_along(samples)) {
  sid <- samples[[j]]
  idx <- which(as.character(sce$sample_name) == sid)
  stopifnot(length(idx) == expected_n[[j]])
  prefix <- file.path(out_dir, paste0("dlpfc_", sid))
  counts <- as.matrix(assay(sce, "counts")[, idx, drop = FALSE])
  coords <- as.matrix(colData(sce)[idx, c("imagerow", "imagecol")])
  labels <- gsub("Layer", "Layer_", as.character(sce$layer_guess_reordered[idx]))
  saveRDS(list(counts = counts, coords = coords, layer_labels = labels,
               sample_id = sid), paste0(prefix, "_raw.rds"))
  writeMM(as(counts, "dgCMatrix"), paste0(prefix, "_counts.mtx"))
  write.csv(coords, paste0(prefix, "_coords.csv"), row.names = FALSE)
  write.csv(data.frame(layer = labels), paste0(prefix, "_labels.csv"), row.names = FALSE)
  # Audit aid: this file was not present in the historical conversion.
  write.csv(data.frame(sce_column_1based = idx, barcode = colnames(sce)[idx]),
            paste0(prefix, "_sce_order.csv"), row.names = FALSE)
  cat(sid, length(idx), nrow(counts), sum(counts), "\n")
}
