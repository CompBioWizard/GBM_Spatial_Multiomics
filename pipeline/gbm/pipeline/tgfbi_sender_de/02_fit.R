#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(edgeR);library(limma)})
args <- commandArgs(trailingOnly=FALSE)
base <- dirname(normalizePath(sub('^--file=','',args[grepl('^--file=',args)])))
inp <- file.path(base,'output/v1/prepared'); out <- file.path(base,'output/v1/fits')
stopifnot(file.exists(file.path(inp,'PREPARED.json')), !dir.exists(out));dir.create(out)
s <- read.delim(file.path(inp,'samples.tsv'),check.names=FALSE)
M <- as.matrix(read.csv(file.path(inp,'counts.csv'),row.names=1,check.names=FALSE))
stopifnot(identical(colnames(M),s$sample_id), all(M>=0),all(M==round(M)))
res <- pat <- roiresults <- norm <- filt <- list()
for(variant in unique(s$variant)) for(state in unique(s$state[s$variant==variant])) {
 meta <- s[s$variant==variant & s$state==state,]
 m <- M[,meta$sample_id,drop=FALSE]
 if(state=='macrophage-like') m <- m[rownames(m)!='TGFBI',,drop=FALSE]
 rois <- sort(unique(meta$roi)); patients <- sort(unique(meta$patient))
 stopifnot(all(table(meta$roi,meta$condition)==1),all(colSums(m)>0))
 keep <- rowSums(m>=10)>=ncol(m)/2
 filt[[length(filt)+1]] <- data.frame(variant,state,gene=rownames(m),pass_count=keep,
     n_samples_ge10=rowSums(m>=10),n_samples=ncol(m),n_patients=length(patients))
 y <- calcNormFactors(DGEList(m),method='TMM')
 Lall <- cpm(y,log=TRUE,prior.count=2); L<-Lall[keep,,drop=FALSE]
 R <- vapply(rois,function(r) L[,meta$sample_id[meta$roi==r & meta$condition=='high']]-
        L[,meta$sample_id[meta$roi==r & meta$condition=='low']],numeric(nrow(L)))
 rownames(R)<-rownames(L)
 rp<-meta$patient[match(rois,meta$roi)]
 D <- vapply(patients,function(p)rowMeans(R[,rp==p,drop=FALSE]),numeric(nrow(R)))
 rownames(D)<-rownames(L)
 z <- data.frame(gene=rownames(D),logFC=rowMeans(D),AveExpr=rowMeans(L),
                 P.Value=NA_real_,adj.P.Val=NA_real_,t=NA_real_,CI.L=NA_real_,CI.R=NA_real_)
 if(length(patients)>=3) {
   design<-matrix(1,nrow=length(patients),ncol=1,dimnames=list(patients,'high_minus_low'))
   fit<-lmFit(D,design);fit$Amean<-rowMeans(L);fit<-eBayes(fit,trend=TRUE)
   z<-topTable(fit,coef=1,number=Inf,sort.by='none',confint=TRUE);z$gene<-rownames(z)
 }
 z$variant<-variant;z$state<-state;z$n_patients<-length(patients);z$n_rois<-length(rois)
 z$n_positive<-rowSums(D>0);z$n_negative<-rowSums(D<0)
 z$median_effect<-apply(D,1,median)
 if(length(patients)>1) {loo<-(rowSums(D)-D)/(ncol(D)-1);z$loo_min<-apply(loo,1,min);z$loo_max<-apply(loo,1,max)}
 else {z$loo_min<-z$loo_max<-NA_real_}
 res[[length(res)+1]]<-z
 for(p in patients) pat[[length(pat)+1]]<-data.frame(variant,state,patient=p,gene=rownames(D),effect=D[,p],n_rois=sum(rp==p))
 for(r in rois) roiresults[[length(roiresults)+1]]<-data.frame(variant,state,roi=r,patient=rp[match(r,rois)],gene=rownames(R),effect=R[,r])
 norm[[length(norm)+1]]<-data.frame(variant,state,sample_id=meta$sample_id,library=y$samples$lib.size,TMM=y$samples$norm.factors)
 write.table(data.frame(gene=rownames(Lall),Lall,check.names=FALSE),file.path(out,paste0(variant,'__',state,'__logCPM.tsv')),sep='\t',row.names=FALSE,quote=FALSE)
 cat(variant,state,length(patients),'patients',length(rois),'ROIs',nrow(z),'genes\n')
}
A<-do.call(rbind,res); A$q_family<-NA_real_
A$family<-ifelse(A$state=='macrophage-like','receiver_auxiliary','sender_MES_and_AC')
for(k in unique(paste(A$variant,A$family))) {
 use<-paste(A$variant,A$family)==k;A$q_family[use]<-p.adjust(A$P.Value[use],'BH')
}
write.table(A,file.path(out,'gene_results.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
write.table(do.call(rbind,pat),file.path(out,'patient_effects.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
write.table(do.call(rbind,roiresults),file.path(out,'ROI_effects.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
write.table(do.call(rbind,norm),file.path(out,'normalisation.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
write.table(do.call(rbind,filt),file.path(out,'gene_eligibility.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
capture.output(sessionInfo(),file=file.path(out,'sessionInfo.txt'))
