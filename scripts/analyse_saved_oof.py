"""Rebuild MASOR's clinical results from the saved 2.2 ZIP, without model inference.
Usage: python scripts/analyse_saved_oof.py path/to/export.zip --out .
Requires numpy, pandas, matplotlib, scikit-learn.
"""
import argparse, zipfile, json, hashlib, io, pickletools, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

CLASSES=['background','normal_gland','low_grade','high_grade','adk_invasion']
LABELS=['Normal','Low-grade','High-grade','ADK']
COLORS=['#527AA3','#299686','#D58B36','#A65B8D']
SEED=20261201
def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=b!=0)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('.'))
    args=parser.parse_args()
    rd=args.out/'results'/'clinical_analysis'; rd.mkdir(parents=True,exist_ok=True)
    fd=args.out/'figures'/'clinical_analysis'; fd.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        def read(n): return pd.read_csv(z.open(n))
        d=read('OOF_per_image.csv'); m=read('master_manifest.csv')
        orig=read('OOF_bootstrap_ci.csv').set_index('metric')
        boot=read('OOF_group_bootstrap_distributions.csv')
        fold=read('fold_comparison.csv')
        stain=read('OOF_stain_summary.csv')
        prior=read('paired_comparisons.csv')
        checks=read('checkpoint_manifest.csv').set_index('fold')
        assert d.sample_id.is_unique and len(d)==len(m)==1694
        aligned=d.merge(m,on='sample_id',suffixes=('_oof','_m'),validate='one_to_one')
        assert len(aligned)==len(d) and (aligned.fold==aligned.outer_fold).all() and (aligned.group_key_oof==aligned.group_key_m).all() and (aligned.true_idx==aligned.grade_idx).all()
        assert m.groupby('group_key').outer_fold.nunique().max()==1
        assert m.groupby('source_image_sha256').outer_fold.nunique().max()==1
        y=d.true_idx.to_numpy(); pred=d.pred_idx.to_numpy()
        p=d[['p_0','p_1','p_2','p_3']].to_numpy()
        assert np.allclose(p.sum(1),1) and np.array_equal(p.argmax(1),pred)
        cm=confusion_matrix(y,pred,labels=np.arange(4))
        assert np.array_equal(cm,read('OOF_image_confusion.csv').iloc[:,1:].to_numpy())
        pc=sum(read(f'fold_{i}_confusion_counts.csv').iloc[:,1:].to_numpy() for i in range(5))
        assert np.array_equal(pc.diagonal(),[d['tp_'+c].sum() for c in CLASSES])
        assert np.array_equal(pc.sum(0)-pc.diagonal(),[d['fp_'+c].sum() for c in CLASSES])
        assert np.array_equal(pc.sum(1)-pc.diagonal(),[d['fn_'+c].sum() for c in CLASSES])
        assert pc.sum()==len(d)*224**2
        # The original bootstrap table contains the observed OOF estimates, not the bootstrap means.
        assert np.allclose(boot.quantile(.025).reindex(orig.index),orig.ci_lo)
        assert np.allclose(boot.quantile(.975).reindex(orig.index),orig.ci_hi)
        g,gi=np.unique(d.group_key,return_inverse=True)
        rng=np.random.default_rng(SEED)
        w=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=5000)
        def aggregate(x):
            x=np.asarray(x,float)
            if x.ndim==1: x=x[:,None]
            a=np.zeros((len(g),x.shape[1]))
            np.add.at(a,gi,x)
            return a.sum(0),w@a
        def add_ci(row,key,value,draws):
            row[key]=float(value)
            finite=np.asarray(draws)[np.isfinite(draws)]
            row[key+'_lo'],row[key+'_hi']=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
        seg=[]; image=[]
        for i,c in enumerate(CLASSES):
            sums,draws=aggregate(d[[f'tp_{c}',f'fp_{c}',f'fn_{c}']])
            t,f,n=sums; T,F,N=draws.T
            row={'class':c,'images':int((d.true_grade==c).sum()) if i else len(d),'reference_pixels':int(t+n),'tp':int(t),'fp':int(f),'fn':int(n)}
            for key,point,draw in [('dice',div(2*t,2*t+f+n),div(2*T,2*T+F+N)),('iou',div(t,t+f+n),div(T,T+F+N)),('precision',div(t,t+f),div(T,T+F)),('recall',div(t,t+n),div(T,T+N))]:
                add_ci(row,key,point,draw)
            assert np.isclose(row['dice'],orig.loc['dice_'+c,'estimate'])
            row['dice_lo']=orig.loc['dice_'+c,'ci_lo'];row['dice_hi']=orig.loc['dice_'+c,'ci_hi']
            if i:
                a=orig.loc['binary_dice_'+c];row.update(localisation_dice=a.estimate,localisation_lo=a.ci_lo,localisation_hi=a.ci_hi)
            seg.append(row)
        def counts(a,h):
            vals=np.stack([a&h,~a&h,a&~h,~a&~h],axis=1)
            sums,draws=aggregate(vals); t,f,n,u=sums;T,F,N,U=draws.T
            row={'tp':int(t),'fp':int(f),'fn':int(n),'tn':int(u),'support':int(t+n)}
            for key,point,draw in [('sensitivity',div(t,t+n),div(T,T+N)),('specificity',div(u,u+f),div(U,U+F)),('precision',div(t,t+f),div(T,T+F)),('npv',div(u,u+n),div(U,U+N)),('f1',div(2*t,2*t+f+n),div(2*T,2*T+F+N))]:
                add_ci(row,key,point,draw)
            return row
        for i,c in enumerate(CLASSES[1:]):
            image.append(dict(grade=c,**counts(y==i,pred==i)))
        endpoints=[]; curves=[]
        for k,name in [(1,'Neoplasia vs normal'),(2,'Advanced vs normal/LG'),(3,'ADK vs non-ADK')]:
            a=y>=k; score=p[:,k:].sum(1); row=dict(endpoint=name,**counts(a,pred>=k))
            auc=roc_auc_score(a,score)
            if k<3:
                original=orig.loc['img_auroc_normal_vs_neoplasia' if k==1 else 'img_auroc_advanced']
                assert np.isclose(auc,original.estimate)
                row.update(auroc=auc,auroc_lo=original.ci_lo,auroc_hi=original.ci_hi)
            else:
                # New endpoint: 2,000 case-cluster resamples of the fixed OOF scores.
                aucs=[]
                for weights in w[:2000]:
                    wi=weights[gi]
                    if wi[a].sum() and wi[~a].sum(): aucs.append(roc_auc_score(a,score,sample_weight=wi))
                add_ci(row,'auroc',auc,aucs)
            endpoints.append(row)
            xx,yy,_=roc_curve(a,score)
            curves.append((name,auc,xx,yy,row))
        seg=pd.DataFrame(seg); image=pd.DataFrame(image); endpoints=pd.DataFrame(endpoints)
        seg.to_csv(rd/'pixel_per_class.csv',index=False)
        image.to_csv(rd/'image_per_class.csv',index=False)
        endpoints.to_csv(rd/'clinical_endpoints.csv',index=False)
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(rd/'image_confusion_counts.csv')
        pd.DataFrame(pc,index=['Background']+LABELS,columns=['Background']+LABELS).to_csv(rd/'pixel_confusion_counts.csv')
        pd.DataFrame([{'true_grade':LABELS[i],'support':int((y==i).sum()),'exact':int(((y==i)&(pred==i)).sum()),'undergraded':int(((y==i)&(pred<i)).sum()),'overgraded':int(((y==i)&(pred>i)).sum()),'undergraded_2plus':int(((y==i)&(pred<=i-2)).sum()),'overgraded_2plus':int(((y==i)&(pred>=i+2)).sum())} for i in range(4)]).to_csv(rd/'ordinal_errors.csv',index=False)
        pd.concat([pd.DataFrame({'endpoint':name,'fpr':xx,'tpr':yy}) for name,_,xx,yy,_ in curves]).to_csv(rd/'roc_curves.csv',index=False)
        fold_cols=['fold','n_test_images','n_test_groups','binary_dice','macro_fg_dice']+['dice_'+c for c in CLASSES[1:]]+['img_qwk','img_balanced_accuracy','img_auroc_advanced']
        fold[fold_cols].to_csv(rd/'fold_metrics.csv',index=False)
        prior.to_csv(rd/'prior_comparison.csv',index=False)
        stain.to_csv(rd/'stain_robustness.csv',index=False)
        checkpoint_rows=[]
        for i,r in checks.iterrows():
            h=hashlib.sha256()
            with z.open(r.filename) as src:
                for chunk in iter(lambda:src.read(8*1024*1024),b''): h.update(chunk)
            actual=h.hexdigest()
            recorded=json.load(z.open(f'fold_{i}_result.json'))['checkpoint_sha256']
            # Inspect serialized metadata without unpickling or importing torch.
            with zipfile.ZipFile(io.BytesIO(z.read(r.filename))) as inner:
                metadata = inner.read(next(n for n in inner.namelist() if n.endswith('/data.pkl')))
            ops = list(pickletools.genops(metadata))
            idx = next(j for j, (_, a, _) in enumerate(ops) if a == 'original_checkpoint_sha256')
            original = next(a for _, a, _ in ops[idx+1:idx+5] if isinstance(a, str) and re.fullmatch('[0-9a-f]{64}', a))
            checkpoint_rows.append(dict(fold=i,filename=r.filename,actual_sha256=actual,export_manifest_sha256=r.sha256,fold_result_sha256=recorded,matches_export_manifest=actual==r.sha256,matches_fold_result=actual==recorded,embedded_original_checkpoint_sha256=original,embedded_original_matches_fold_result=original==recorded))
        pd.DataFrame(checkpoint_rows).to_csv(rd/'checkpoint_hash_audit.csv',index=False)
        audit={'n_images':len(d),'n_case_groups':len(g),'outer_folds':int(d.fold.nunique()),'unique_sample_ids':bool(d.sample_id.is_unique),'case_groups_crossing_outer_folds':int((m.groupby('group_key').outer_fold.nunique()>1).sum()),'exact_image_hashes_crossing_outer_folds':int((m.groupby('source_image_sha256').outer_fold.nunique()>1).sum()),'prediction_argmax_matches':bool(np.array_equal(p.argmax(1),pred)),'pixel_count':int(pc.sum()),'manifest_sha256':hashlib.sha256(z.read('master_manifest.csv')).hexdigest(),'bootstrap_seed_new_metrics':SEED,'new_confusion_metric_draws':5000,'new_adk_auc_draws':2000,'exact_image_grade':int((y==pred).sum()),'undergraded':int((pred<y).sum()),'overgraded':int((pred>y).sum()),'absolute_error_2plus':int((np.abs(y-pred)>=2).sum()),'undergraded_2plus':int((y-pred>=2).sum())}
        audit['source_oof_per_image_sha256']=hashlib.sha256(z.read('OOF_per_image.csv')).hexdigest()
        (rd/'audit.json').write_text(json.dumps(audit,indent=2))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','svg','pdf']: fig.savefig(fd/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    # 1. Pixel localisation versus semantic grade assignment.
    fig,ax=plt.subplots(figsize=(9,4.7))
    q=seg.iloc[1:]; pos=np.arange(4)
    for i,(_,r) in enumerate(q.iterrows()):
        ax.errorbar(r.dice,i+.14,xerr=[[r.dice-r.dice_lo],[r.dice_hi-r.dice]],fmt='o',color=COLORS[i],capsize=4,markersize=8)
        ax.errorbar(r.localisation_dice,i-.14,xerr=[[r.localisation_dice-r.localisation_lo],[r.localisation_hi-r.localisation_dice]],fmt='s',color='#657487',capsize=4,markersize=6)
        ax.text(r.dice-.02,i+.36,f'{r.dice:.3f}',ha='right',va='center',color=COLORS[i],fontsize=10)
    ax.scatter([],[],marker='o',color='#299686',label='Semantic grade Dice');ax.scatter([],[],marker='s',color='#657487',label='Binary localisation Dice')
    ax.set(yticks=pos,yticklabels=[f'{l}  (n={n})' for l,n in zip(LABELS,q.images)],xlim=(.35,1.015),ylim=(3.6,-.6),xlabel='Pooled Dice · 95% case-bootstrap interval',title='Localisation is robust; grade assignment is harder')
    ax.grid(axis='x',alpha=.2);ax.legend(loc='lower left',frameon=False)
    save(fig,'01_class_segmentation')
    # 2. Count + row-normalised grading errors.
    fig,ax=plt.subplots(figsize=(7,5.7))
    frac=cm/cm.sum(1,keepdims=True)
    im=ax.imshow(frac,vmin=0,vmax=1,cmap='Blues')
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f'{cm[i,j]}\n{frac[i,j]:.1%}',ha='center',va='center',color='white' if frac[i,j]>.55 else '#203146',fontsize=12)
    ax.set(xticks=range(4),yticks=range(4),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted image grade',ylabel='Reference image grade',title='Ordinal grading: high-grade is the bottleneck')
    fig.colorbar(im,ax=ax,label='Fraction of reference class',shrink=.8);save(fig,'02_ordinal_confusion')
    # 3. ROC and observed collapsed argmax operating points.
    fig,ax=plt.subplots(figsize=(7,5.5))
    for (name,auc,xx,yy,r),c in zip(curves,[COLORS[0],COLORS[1],COLORS[3]]):
        ax.plot(xx,yy,label=f'{name} (AUC {auc:.3f})',color=c,lw=2)
        ax.scatter(1-r['specificity'],r['sensitivity'],color=c,edgecolor='white',s=65,zorder=4)
    ax.plot([0,1],[0,1],ls='--',color='.65',lw=1)
    ax.set(xlabel='False-positive rate',ylabel='Sensitivity',xlim=(-.015,1),ylim=(0,1.025),title='Clinically motivated image-level discrimination')
    ax.legend(loc='lower right',frameon=False,fontsize=9);ax.grid(alpha=.15)
    ax.text(.43,.30,'Dots: collapsed four-class argmax\n(not threshold-optimised ROC points)',fontsize=9,color='#536273')
    save(fig,'03_clinical_roc')
    # 4. Per-class image classification with clustered CIs.
    fig,ax=plt.subplots(figsize=(8,4.8))
    for i,(_,r) in enumerate(image.iterrows()):
        for k,offset,marker,col in [('sensitivity',-.13,'o',COLORS[i]),('precision',.13,'s','#657487')]:
            ax.errorbar(r[k],i+offset,xerr=[[r[k]-r[k+'_lo']],[r[k+'_hi']-r[k]]],fmt=marker,color=col,capsize=3,markersize=7)
    ax.scatter([],[],color='#299686',label='Sensitivity');ax.scatter([],[],marker='s',color='#657487',label='Precision')
    ax.set(yticks=range(4),yticklabels=LABELS,xlim=(.25,1.02),ylim=(3.6,-.6),xlabel='Image-level metric · 95% case-bootstrap interval',title='Class-specific recognition')
    ax.grid(axis='x',alpha=.2);ax.legend(loc='lower left',frameon=False);save(fig,'04_image_per_class')
    # 5. Fold stability.
    fig,ax=plt.subplots(figsize=(8,4.8))
    for c,l,color in zip(CLASSES[1:],LABELS,COLORS):
        ax.plot(fold.fold,fold['dice_'+c],marker='o',label=l,color=color,lw=2)
    ax.plot(fold.fold,fold.binary_dice,'--',color='#657487',label='Binary localisation',marker='s')
    ax.set(xticks=range(5),ylim=(.4,1.02),xlabel='Outer case-grouped fold',ylabel='Dice',title='Between-fold variation is greatest for difficult grades')
    ax.legend(ncol=2,frameon=False,loc='lower right');ax.grid(alpha=.2);save(fig,'05_fold_stability')
    # 6. Paired no-prior comparison, not a component-training ablation.
    fig,ax=plt.subplots(figsize=(8,4.2))
    labels={'binary_dice':'Binary localisation','macro_fg_dice':'Macro foreground','dice_high_grade':'High-grade'}
    q=prior[prior.metric.isin(labels)].copy()
    for i,(_,r) in enumerate(q.iterrows()):
        ax.errorbar(r.delta,i,xerr=[[r.delta-r.ci_lo],[r.ci_hi-r.delta]],fmt='o',color='#299686' if i!=2 else '#D58B36',capsize=4,markersize=8)
        ax.text(r.ci_hi+.006,i,f'+{r.delta:.3f}',va='center',fontsize=10)
    ax.axvline(0,color='.55',ls='--')
    ax.set(yticks=range(len(q)),yticklabels=[labels[k] for k in q.metric],ylim=(len(q)-.5,-.5),xlim=(-.025,.29),xlabel='Full minus no-prior Dice · exported paired 95% CI',title='Image-grade prior mainly improves semantic assignment')
    ax.grid(axis='x',alpha=.2);save(fig,'06_prior_comparison')
    # 7. Stain perturbation (synthetic audit, not external-site validation).
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    ax.plot(stain.strength,stain.fgbg_stability,'o-',label='Foreground/background stability',color='#527AA3')
    ax.plot(stain.strength,stain.fg_class_stability,'s-',label='Foreground grade stability',color='#299686')
    ax.plot(stain.strength,stain.stain_fg_dice_vs_gt,'^-',label='Perturbed foreground Dice',color='#A65B8D')
    ax.axhline(stain.clean_fg_dice_vs_gt.iloc[0],ls='--',color='#A65B8D',alpha=.6,label='Clean foreground Dice')
    ax.set(xticks=stain.strength,ylim=(.85,1.005),xlabel='Synthetic H&E perturbation strength',ylabel='Exported score',title='Stain perturbation: graceful degradation')
    ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9);save(fig,'07_stain_robustness')
    print(f'Wrote clinical analysis to {args.out}')
if __name__=='__main__': main()
