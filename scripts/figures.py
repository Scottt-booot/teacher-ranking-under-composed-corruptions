"""One column charts. Run after analyze.py."""
import csv, os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root = Path(__file__).resolve().parents[1]
work = root / "build"
work.mkdir(exist_ok=True)
os.chdir(work)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':0.65,'axes.edgecolor':'#505963',
    'axes.labelcolor':'#172B43','xtick.major.size':3,'ytick.major.size':3})
blue,orange,ink='#166699','#B04913','#20374A'
def read(n):
    with open('analysis/'+n+'.csv') as f: return [r for r in csv.DictReader(f) if r.get('variant','primary')=='primary']
def panel(h=2.65):
    return plt.subplots(figsize=(3.54,h),layout='constrained')
def finish(n,cols=2):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,ncol=cols,
              fontsize=7.5,columnspacing=1.1,handletextpad=.45,borderaxespad=0)
    fig.savefig('figures/'+n+'.pdf',metadata={'CreationDate':None})
    fig.savefig('figures/'+n+'.svg',metadata={'Date':None})
    fig.savefig('figures/'+n+'.png',dpi=600)
    plt.close(fig)
def zero():
    ax.axvline(0,color='#909BA5',lw=.65,zorder=0,ls='--')
def col(rs,k): return np.array([float(r[k]) for r in rs])
fig,ax=panel()
zero()
ax.axhline(0,color='#909BA5',lw=.65,zorder=0,ls='--')
for f,m,c,name in [('single','o',blue,'Single'),('chain','^',orange,'Ordered pair')]:
    rows=[r for r in read('conditions') if r['family']==f]
    ax.scatter(col(rows,'delta_t_pp'),col(rows,'delta_s_mean_pp'),marker=m,color=c,s=26,label=name,linewidth=.45,edgecolor='white')
ax.set(xlabel='Teacher gap  AR − A (pp)',ylabel='Student gap  AR − A (pp)',xlim=(-1.3,16.4),ylim=(-1.7,9.2))
finish('1_gaps')
fig,ax=panel(2.8)
zero()
rows=read('order_effects')
y=np.arange(len(rows))[::-1]
for field,k,off,m,c,name in [('teacher_order_effect','_pp',.12,'o',blue,'Teacher'),('delta_s_order','_mean_pp',-.12,'s',orange,'Student')]:
    x=col(rows,field+k)
    ax.errorbar(x,y+off,xerr=[x-col(rows,field+'_low'),col(rows,field+'_high')-x],fmt=m,
                markersize=4,lw=1,capsize=2,color=c,label=name)
ax.set(yticks=y,yticklabels=[('N / J' if r['pair']=='noise+jpeg' else 'B / P')+'   L'+r['level']+(' *' if r['common_eligible']=='False' else '') for r in rows],
       xlabel='Forward gap − reverse gap (pp)',ylim=(-.55,5.55),xticks=range(-8,7,2))
finish('2_order')
def sort(rs): return sorted(rs,key=lambda r: (['clean','single','chain'].index(r['family']),r.get('student',r.get('model'))))
events=sort([r for r in read('events') if r['seed']=='all' and r['stratum']=='all'])
fig,ax=panel(2.75)
y=np.array([7,6,4,3,1,0])
ax.barh(y,-col(events,'harm_pct'),color=orange,height=.67,label='Harm')
ax.barh(y,col(events,'benefit_pct'),color=blue,height=.67,label='Benefit')
ax.scatter(col(events,'net_pp'),y,s=24,marker='D',color=ink,edgecolors='white',linewidth=.6,zorder=3,label='Net')
ax.set(yticks=y,yticklabels=[r['family'].capitalize()+'   '+r['student'][2:] for r in events],
       xlabel='Contribution to accuracy vs. CE (pp)',xlim=(-15,10))
finish('3_events',3)
fig,ax=panel()
zero()
main=read('family')
for i,(key,lab,m,c) in enumerate([('g_a','A','o',blue),('g_ar','AR','s',orange)]):
    rs=[r for r in main if r['metric']==key]
    x=col(rs,'mean_pp')
    ax.errorbar(x,np.arange(3)[::-1]+.09-i*.18,xerr=[x-col(rs,'image_p025_pp'),col(rs,'image_p975_pp')-x],fmt=m,color=c,capsize=2,lw=1,label=lab)
ax.set(yticks=[2,1,0],yticklabels=['Clean','Single','Chain'],ylim=(-.4,2.4),xlabel='Student accuracy − CE accuracy (pp)')
finish('4_baseline')
fig,ax=panel()
ca=sort(read('calibration'))
for i,(model,c,m) in enumerate([('S0',ink,'D'),('S_A',blue,'o'),('S_AR',orange,'s')]):
    ax.plot(100*col([r for r in ca if r['model']==model],'ece'),np.arange(3)[::-1]+.12-i*.12,m,color=c,label=model.replace('S_','').replace('S0','CE'),ms=5)
ax.set(yticks=[2,1,0],yticklabels=['Clean','Single','Chain'],ylim=(-.4,2.4),xlabel='Mean calibration error (%)',xlim=(0,20))
finish('5_calibration',3)
def table(title,heads,rows):
    def line(x):return '| '+' | '.join(map(str,x))+' |'
    return '\n'.join(['## '+title,'',line(heads),line(['---']*len(heads)),*map(line,rows),'',''])
def interval(r,stem='',suffix='mean_pp',lo='image_p025_pp',hi='image_p975_pp'):
    return '%.2f [%.2f, %.2f]'%tuple(float(r[stem+k]) for k in (suffix,lo,hi))
t='# CIFAR-10.1 v6 · Three paired seeds\n\nGaps use AR minus A. Brackets give 95% paired image intervals at fixed weights. Each family weights conditions equally.\n\n'
t+=table('Accuracy differences (pp)',['Family','Teacher gap','Student gap','A vs CE','AR vs CE'],[[f]+[interval(r) for r in main if r['family']==f] for f in ['clean','single','chain']])
t+=table('Forward minus reverse (pp)',['Forward','Level','Common eligibility','Teacher gap change','Student gap change'],[[r['pair'].replace('+',' → '),r['level'],r['common_eligible'],interval(r,'teacher_order_effect','_pp','_low','_high'),interval(r,'delta_s_order','_mean_pp','_low','_high')] for r in rows])
t+=table('Changes relative to CE',['Family','Student','Observations','Benefit (%)','Harm (%)','Net (pp)'],[[r['family'],r['student'],r['n']]+['%.2f'%float(r[k]) for k in ['benefit_pct','harm_pct','net_pp']] for r in events])
t+=table('Calibration and confidence',['Family','Model','NLL','ECE','Mean confidence','Error and high (%)','Error given high (%)'],[[r['family'],r['model']]+['%.4f'%float(r[k]) for k in ['nll','ece','mean_confidence','joint_pct','conditional_pct']] for r in ca])
t+='High confidence requires probability ≥ 0.90. ECE averages 15-bin estimates across conditions and seeds. Conditional percentages use pooled counts. Observations reuse images.\n'
Path('tables/paper_tables.md').write_text(t,encoding='utf8')
