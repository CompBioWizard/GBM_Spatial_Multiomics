"""Download TCGA-GBM expression (panel genes only), clinical, survival, IDH and purity data from the public cBioPortal API.
Only the 361 Xenium panel genes are fetched (the survival analysis tests Core vs Edge DE
genes, all of which are panel genes).
Sources (https://www.cbioportal.org/api, no login):
  gbm_tcga_pan_can_atlas_2018   RNA-seq (RSEM, batch-normalised EB++; 160 samples), clinical incl. TCGA-CDR OS/PFI, IDH1/IDH2 mutations
  gbm_tcga                      U133A microarray (Firehose legacy; the platform of the preprint's survival analysis)
  lgggbm_tcga_pub               Ceccarelli 2016 pan-glioma table: IDH_STATUS, ABSOLUTE purity, ESTIMATE scores, MGMT, subtypes
  gbm_tcga_pub2013              Brennan 2013: IDH1_MUTATION, G-CIMP
Output: refs/external_datasets/tcga_gbm/cbioportal_20261005/ (*.tsv + download_manifest.json with URLs, sizes, sha256).
Run (from GBM/): python3 gbm/pipeline/survival/00_download_tcga.py"""
import json, hashlib, datetime, os, ssl, urllib.request
import certifi
import pandas as pd, anndata as ad
ROOT = os.environ["GBM_ROOT"]; OUT = f"{ROOT}/refs/external_datasets/tcga_gbm/cbioportal_20261005"; API = "https://www.cbioportal.org/api"
os.makedirs(OUT, exist_ok=True); log = []
def call(path, body=None):
    url = API + path; req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                                   headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as r: raw = r.read()
    log.append({"url": url, "method": "POST" if body is not None else "GET", "bytes": len(raw)}); return json.loads(raw)
def save(df, name):
    p = f"{OUT}/{name}"; df.to_csv(p, sep="\t", index=False)
    return {"file": name, "rows": len(df), "bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
panel = list(ad.read_h5ad(f"{ROOT}/gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").var_names)
G = pd.DataFrame(call("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL&projection=SUMMARY", panel))[["hugoGeneSymbol", "entrezGeneId"]]
missing = sorted(set(panel) - set(G.hugoGeneSymbol)); files = [save(G, "panel_genes_entrez.tsv")]
print("panel genes", len(panel), "found", len(G), "missing", missing)
ids = [int(i) for i in G.entrezGeneId]; sym = dict(zip(G.entrezGeneId, G.hugoGeneSymbol))
for prof, slist, name in [("gbm_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "gbm_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "expr_pancan_rnaseq_rsem.tsv"),
                          ("gbm_tcga_mrna_U133", "gbm_tcga_mrna_U133", "expr_firehose_u133a.tsv")]:
    d = pd.DataFrame(call(f"/molecular-profiles/{prof}/molecular-data/fetch?projection=SUMMARY", {"entrezGeneIds": ids, "sampleListId": slist}))
    d["gene"] = d.entrezGeneId.map(sym); M = d.pivot_table(index="gene", columns="sampleId", values="value", aggfunc="first")
    files.append(save(M.reset_index(), name)); print(name, M.shape)
for study in ["gbm_tcga_pan_can_atlas_2018", "lgggbm_tcga_pub", "gbm_tcga_pub2013", "gbm_tcga"]:
    for typ in ["SAMPLE", "PATIENT"]:
        d = pd.DataFrame(call(f"/studies/{study}/clinical-data?clinicalDataType={typ}&projection=SUMMARY&pageSize=10000000"))
        if d.empty: continue
        key = ["patientId"] + (["sampleId"] if typ == "SAMPLE" else [])
        W = d.pivot_table(index=key, columns="clinicalAttributeId", values="value", aggfunc="first").reset_index()
        files.append(save(W, f"clinical_{study}_{typ.lower()}.tsv")); print(study, typ, W.shape)
idh = [3417, 3418]   # IDH1, IDH2
d = pd.DataFrame(call("/molecular-profiles/gbm_tcga_pan_can_atlas_2018_mutations/mutations/fetch?projection=SUMMARY",
                      {"entrezGeneIds": idh, "sampleListId": "gbm_tcga_pan_can_atlas_2018_sequenced"}))
cols = [c for c in ["sampleId", "patientId", "entrezGeneId", "proteinChange", "mutationType"] if c in d.columns]
d = d[cols] if len(d) else pd.DataFrame(columns=cols); d["gene"] = d.entrezGeneId.map({3417: "IDH1", 3418: "IDH2"})
files.append(save(d, "idh_mutations_pancan.tsv"))
seq = pd.DataFrame({"sampleId": call("/sample-lists/gbm_tcga_pan_can_atlas_2018_sequenced/sample-ids")}); files.append(save(seq, "pancan_sequenced_samples.tsv"))
print("IDH mutations", len(d), "sequenced samples", len(seq))
json.dump({"written": datetime.datetime.now().isoformat(timespec="seconds"), "api": API, "panel_genes": len(panel), "panel_genes_not_found": missing,
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "requests": log, "files": files},
          open(f"{OUT}/download_manifest.json", "w"), indent=1)
print(pd.DataFrame(files)[["file", "rows", "bytes"]].to_string(index=False))
