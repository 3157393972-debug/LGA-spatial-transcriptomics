# Minimal Donor 3 row-order manifests

The four CSV files contain only `barcode`, one row per retained spot in the
archived H5AD row order. The original archive used `barcode-<section ID>` as
each AnnData `obs_name`; the public converter reconstructs that name. These
lists were derived from archived analysis inputs. The six tested orderings of
public files did not reproduce the archive order, so the lists are needed for
row-order-dependent historical graph construction and exact input rebuilding.

The files do not contain counts, layer labels, coordinates, or subject-level
metadata. Obtain the public 10x matrices, LIBD layer map, and spatial position
files from the source locations in `repro/d3_provenance/README.md`; those
full per-spot source tables are not mirrored here. The converter checks the
public labels and coordinates after joining by barcode.

These manifests do not reproduce the archived cell2location/scVI slots, which
the inspected LGA experiments did not read. See the reconstruction reports
for the exact fields compared against the archived H5AD inputs.
