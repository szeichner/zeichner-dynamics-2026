import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from PIL import Image
base=Path(__file__).resolve().parents[2]
work=base/'figures/supplementary'
w=base/'tables/Zeichner_et_al_supplementary_tables.xlsx'
df=pd.read_excel(w,sheet_name='S1_sample_metadata');df=df.sort_values(['treatment','timepoint_hours','replicate']); print(df.treatment.unique(),df.qc_pass_rate.describe(),df.pct_fully_stranded.describe(),flush=True)
x=np.arange(len(df)); missing=df.retained_in_analysis!='yes'
fig,axs=plt.subplots(2,3,figsize=(11,6.3),layout='constrained')
for ax,(col,label,scale,cut),letter in zip(axs.flat,[('raw_read_count','Raw reads (millions)',1e6,None),('qc_pass_rate','QC pass rate (%)',1,40),('pct_reads_assembled','Reads assembled (%)',1,70),('pct_fully_stranded','Fully stranded (%)',1,85),('contig_n50','Contig N50 (bp)',1,None),('retained_in_analysis','Included in KO analysis',1,None)],'ABCDEF'):
 y=(~missing).astype(int) if col=='retained_in_analysis' else pd.to_numeric(df[col],errors='coerce')/scale
 if col=='qc_pass_rate' and y.max()<=1:y=y*100
 ax.scatter(x[~missing],y[~missing],s=13,c='#425e68');ax.scatter(x[missing],y[missing],s=26,facecolors='none',edgecolors='#b33237')
 if cut:ax.axhline(cut,color='#666',ls='--',lw=0.8)
 if col=='retained_in_analysis':ax.set_yticks([0,1],['No','Yes']);ax.set_ylim(-.28,1.28)
 ax.set_title(letter+'   '+label,loc='left',fontsize=10);ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8);ax.set_xlabel('Library index',fontsize=8)
fig.suptitle('Sequencing quality across 79 libraries',fontsize=14);fig.supxlabel('Filled circles: included in KO analysis (74)     Open red circles: absent from KO analysis (5)     Missing measurements are omitted.',fontsize=9)
fig.savefig(work/'FigureS1.png',dpi=215);plt.close(fig)
d=pd.read_csv(base/'tables/program_metabolite_exact_spearman_full.csv'); assert len(d)==85 and not d.duplicated(['program','treatment','metabolite']).any()
fig,axes=plt.subplots(1,3,figsize=(10.8,6.4),sharey=True,layout='constrained'); order=['PYR','LAT','Cit','aKG','Suc','Fum','Mal','Asp','GLUM','NAA','TCA_agg'];names=['Pyruvate','Lactate','Citrate','α-Ketoglutarate','Succinate','Fumarate','Malate','Aspartate','Glutamate','N-Acetyl-alanine','TCA aggregate']
cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#e8e8e8')
for ax,t,title in zip(axes,['GLUCOSE','XYLOSE','CELLULOSE'],['Glucose','Xylose','Hemicellulose']):
 s=d[d.treatment==t];a=s.pivot(index='metabolite',columns='program',values='rho').reindex(order);b=s.pivot(index='metabolite',columns='program',values='exact_P').reindex(order)
 im=ax.imshow(a,vmin=-1,vmax=1,cmap=cmap,aspect='auto');ax.set_title(title);ax.set_xticks(range(3),a.columns);ax.set_yticks(range(11),names)
 for r,c in np.ndindex(a.shape):
  v=a.iloc[r,c]
  if np.isfinite(v):ax.text(c,r,f'{v:.2f}'+('*' if b.iloc[r,c]<.05 else ''),ha='center',va='center',fontsize=8,color='white' if abs(v)>.64 else 'black')
fig.colorbar(im,ax=axes,label='Spearman ρ',shrink=.72);fig.supxlabel('* Exact two-sided P < 0.05 before adjustment. Gray cells indicate an untested combination.',fontsize=9)
fig.savefig(work/'FigureS21.png',dpi=215);plt.close(fig)
