"""Download TCGA-LGG expression for the survival analysis of the AA / Oligo DE genes (used by 07_survival_tcga.py).
cBioPortal (used for the GBM download) refused scripted access (Cloudflare error 1010, client signature blocked; not circumvented).
Source used instead: UCSC Xena TCGA hub, TCGA.LGG.sampleMap/HiSeqV2.gz (IlluminaHiSeq RNAseqV2, gene-level RSEM normalised, log2(x+1);
public static file, 28.4 MB).  Clinical data (OS, age, sex, grade, IDH / 1p19q subtype) come from the Ceccarelli 2016 table already stored
locally (tcga_gbm/cbioportal_20261005/clinical_lgggbm_tcga_pub_{patient,sample}.tsv).
Output: refs/external_datasets/tcga_lgg/xena_20261008/ (HiSeqV2.gz, expr_panel_genes.tsv with the 361 panel genes, download_manifest.json)."""
import json, hashlib, datetime, os, ssl, shutil, urllib.request
import certifi
import pandas as pd, anndata as ad
ROOT = os.environ["GBM_ROOT"]; OUT = f"{ROOT}/refs/external_datasets/tcga_lgg/xena_20261008"
URL = "https://tcga.xenahubs.net/download/TCGA.LGG.sampleMap/HiSeqV2.gz"
assert not os.path.exists(OUT); os.makedirs(OUT)
raw = f"{OUT}/HiSeqV2.gz"
with urllib.request.urlopen(URL, timeout=600, context=ssl.create_default_context(cafile=certifi.where())) as r, open(raw, "wb") as f: shutil.copyfileobj(r, f)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
X = pd.read_csv(raw, sep="\t", index_col=0); print("full matrix", X.shape)
panel = list(ad.read_h5ad(f"{ROOT}/gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").var_names)
P = X.reindex([g for g in panel if g in X.index]); P.to_csv(f"{OUT}/expr_panel_genes.tsv", sep="\t")
missing = sorted(set(panel) - set(P.index)); print("panel genes found", len(P), "missing", missing)
json.dump({"written": datetime.datetime.now().isoformat(timespec="seconds"), "url": URL, "bytes": os.path.getsize(raw), "sha256": sha(raw),
           "matrix_shape": list(X.shape), "panel_genes_found": len(P), "panel_genes_missing": missing,
           "script_sha256": sha(__file__), "panel_file_sha256": sha(f"{OUT}/expr_panel_genes.tsv")}, open(f"{OUT}/download_manifest.json", "w"), indent=1)
